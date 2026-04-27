#!/usr/bin/env python3
"""
Teknofest Insansiz Kara Araci - 3D SLAM Dugumu
===============================================
Algoritma:
  - Giris   : sensor_msgs/PointCloud2  (3D LiDAR - Velodyne VLP-16 vb.)
  - Durum   : EKF  [x, y, theta]  (kara araci, z/roll/pitch sabit)
  - Eslestirme : 3D ICP (scipy Nelder-Mead ile)
  - Harita  : Seyrek 3D Voxel Grid  ->  2D izdusumu olarak /map (OccupancyGrid)
  - 3D gorsellestirme: /map_cloud  (sensor_msgs/PointCloud2)

Abone olunan topic'ler:
  /velodyne_points  | sensor_msgs/PointCloud2   (3D LiDAR)
  /odom             | nav_msgs/Odometry          (tekerlek odometrisi)
  /imu/data         | sensor_msgs/Imu            (opsiyonel)

Yayinlanan topic'ler:
  /map              | nav_msgs/OccupancyGrid     (2D iz dusumu harita)
  /map_cloud        | sensor_msgs/PointCloud2    (3D engel noktalari)
  /slam/pose        | geometry_msgs/PoseWithCovarianceStamped
  /slam/path        | nav_msgs/Path

TF: map -> odom
"""

import rospy
import numpy as np
import struct
import math
from threading import Lock

from scipy.optimize import minimize

import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, PointField, Imu
from nav_msgs.msg import OccupancyGrid, Odometry, Path, MapMetaData
from geometry_msgs.msg import (PoseStamped, PoseWithCovarianceStamped,
                                TransformStamped, Quaternion)
import tf2_ros
import tf.transformations as tft
from std_msgs.msg import Header


# ──────────────────────────────────────────────────────────────────────────────
#  Yardimci: aci normalizasyonu ve 2D donusum
# ──────────────────────────────────────────────────────────────────────────────

def normalize_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def transform_points_2d(pts_xy, dx, dy, dtheta):
    """Nx2 nokta dizisini 2D (dx,dy,dtheta) ile donustur."""
    c, s = math.cos(dtheta), math.sin(dtheta)
    R = np.array([[c, -s], [s, c]])
    return (R @ pts_xy.T).T + np.array([dx, dy])


def transform_points_3d(pts_xyz, dx, dy, dtheta):
    """Nx3 nokta dizisini yatay duzlemde (x,y,theta) ile donustur. Z degismez."""
    c, s = math.cos(dtheta), math.sin(dtheta)
    R = np.array([[c, -s, 0],
                  [s,  c, 0],
                  [0,  0, 1]])
    t = np.array([dx, dy, 0.0])
    return (R @ pts_xyz.T).T + t


# ──────────────────────────────────────────────────────────────────────────────
#  PointCloud2 okuma / yazma yardimcilari
# ──────────────────────────────────────────────────────────────────────────────

def pointcloud2_to_xyz(msg, max_range=50.0, min_range=0.3,
                       z_min=-0.3, z_max=3.0, voxel_size=0.1):
    """
    sensor_msgs/PointCloud2 -> Nx3 numpy float32 array.
    Gecersiz, cok uzak/yakin ve zemin noktalarini atar.
    Voxel grid ile alt ornekleme yapar (hiz icin).
    """
    try:
        gen = pc2.read_points(msg, field_names=("x", "y", "z"),
                              skip_nans=True)
        pts = np.array(list(gen), dtype=np.float32)
    except Exception:
        return None

    if pts.size == 0 or pts.ndim != 2 or pts.shape[1] < 3:
        return None

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.sqrt(x**2 + y**2)

    mask = (np.isfinite(r) &
            (r >= min_range) & (r <= max_range) &
            np.isfinite(z) &
            (z >= z_min) & (z <= z_max))
    pts = pts[mask]

    if len(pts) == 0:
        return None

    # Voxel grid alt ornekleme
    vkeys = np.floor(pts / voxel_size).astype(np.int32)
    _, unique_idx = np.unique(vkeys, axis=0, return_index=True)
    pts = pts[unique_idx]

    return pts


def xyz_to_pointcloud2(pts_xyz, frame_id, stamp):
    """Nx3 numpy -> sensor_msgs/PointCloud2."""
    header = Header(stamp=stamp, frame_id=frame_id)
    fields = [
        PointField('x', 0,  PointField.FLOAT32, 1),
        PointField('y', 4,  PointField.FLOAT32, 1),
        PointField('z', 8,  PointField.FLOAT32, 1),
    ]
    data = pts_xyz.astype(np.float32).tobytes()
    msg = PointCloud2(
        header=header,
        height=1,
        width=len(pts_xyz),
        is_dense=True,
        is_bigendian=False,
        fields=fields,
        point_step=12,
        row_step=12 * len(pts_xyz),
        data=data
    )
    return msg


# ──────────────────────────────────────────────────────────────────────────────
#  3D ICP Scan Matching
# ──────────────────────────────────────────────────────────────────────────────

class ICP3D:
    """
    3D nokta bulutlari icin yatay duzlem ICP.
    Durum [dx, dy, dtheta] — kara araci icin z rotasyonu yok.

    Maliyet: her kaynak noktasinin referans bulutundaki en yakin
             komsuya olan karesel XY mesafesinin ortalamasi.
    """

    def __init__(self, max_corr_dist=1.0):
        self.max_dist = max_corr_dist

    def match(self, ref_xyz, src_xyz,
              initial_guess=(0.0, 0.0, 0.0)):
        """
        ref_xyz, src_xyz : Nx3 numpy dizileri (robot cercevesinde)
        initial_guess    : (dx, dy, dtheta)
        Doner            : (dx, dy, dtheta), basari_bayragi
        """
        if ref_xyz is None or src_xyz is None:
            return initial_guess, False
        if len(ref_xyz) < 20 or len(src_xyz) < 20:
            return initial_guess, False

        ref_xy = ref_xyz[:, :2]  # sadece XY ile eslestir

        def cost(params):
            dx, dy, dth = params
            tr = transform_points_2d(src_xyz[:, :2], dx, dy, dth)
            # Vektorlestirilmis en yakin nokta
            diff = ref_xy[:, np.newaxis, :] - tr[np.newaxis, :, :]   # M x N x 2
            d2   = np.sum(diff**2, axis=2)                            # M x N
            min_d2 = np.min(d2, axis=0)                               # N
            # Robust: max dist ile cap
            capped = np.minimum(min_d2, self.max_dist**2)
            return float(np.mean(capped))

        result = minimize(
            cost,
            x0=np.array(initial_guess, dtype=float),
            method='Nelder-Mead',
            options={
                'maxiter':  300,
                'xatol':    1e-4,
                'fatol':    1e-5,
                'adaptive': True,
            }
        )

        # Basarili mi? Maliyet yeterince dusuk mu?
        threshold = (self.max_dist ** 2) * 0.4
        success   = result.fun < threshold
        return tuple(result.x), success


# ──────────────────────────────────────────────────────────────────────────────
#  3D Seyrek Voxel Haritasi
# ──────────────────────────────────────────────────────────────────────────────

class VoxelMap3D:
    """
    Seyrek (dictionary) 3D voxel haritasi.

    Her voxel log-odds degerini tutar.
    2D izdusumu (z ekseni boyunca max) /map icin kullanilir.
    3D nokta bulutu /map_cloud icin kullanilir.
    """

    def __init__(self, resolution=0.1,
                 x_range=(-25, 25), y_range=(-25, 25), z_range=(-0.5, 3.0)):
        self.res = resolution
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range

        # 2D harita parametreleri (izdusumu icin)
        self.map_w = int((x_range[1] - x_range[0]) / resolution)
        self.map_h = int((y_range[1] - y_range[0]) / resolution)

        # Seyrek log-odds haritasi: (ix, iy, iz) -> float
        self.voxels = {}

        # Log-odds sabitleri
        self.L_OCC  =  0.9
        self.L_FREE = -0.4
        self.L_MIN  = -10.0
        self.L_MAX  =  10.0

    # ── Koordinat donusumleri ─────────────────────────────────────────────

    def _world_to_voxel(self, x, y, z):
        ix = int((x - self.x_range[0]) / self.res)
        iy = int((y - self.y_range[0]) / self.res)
        iz = int((z - self.z_range[0]) / self.res)
        return ix, iy, iz

    def _in_2d_bounds(self, ix, iy):
        return 0 <= ix < self.map_w and 0 <= iy < self.map_h

    # ── Guncelleme ────────────────────────────────────────────────────────

    def update(self, robot_pose, pts_xyz_local):
        """
        robot_pose     : (x, y, theta) dunya cercevesinde
        pts_xyz_local  : Nx3 robot cercevesinde nokta bulutu
        """
        rx, ry, _ = robot_pose
        pts_global = transform_points_3d(pts_xyz_local, rx, ry, robot_pose[2])

        rob_ix, rob_iy, rob_iz = self._world_to_voxel(rx, ry, 0.0)

        for pt in pts_global:
            gx, gy, gz = float(pt[0]), float(pt[1]), float(pt[2])
            if (self.x_range[0] <= gx <= self.x_range[1] and
                self.y_range[0] <= gy <= self.y_range[1] and
                self.z_range[0] <= gz <= self.z_range[1]):

                occ_key = self._world_to_voxel(gx, gy, gz)

                # Engel
                v = self.voxels.get(occ_key, 0.0)
                self.voxels[occ_key] = max(self.L_MIN,
                                           min(self.L_MAX, v + self.L_OCC))

                # Serbest alan (robot -> engel arasi XY Bresenham, her Z katman)
                self._bresenham_free_2d(rob_ix, rob_iy, occ_key[0], occ_key[1],
                                        occ_key[2])

    def _bresenham_free_2d(self, x0, y0, x1, y1, iz_occ):
        """XY duzleminde Bresenham, sabit iz."""
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        x, y   = x0, y0
        sx     = 1 if x0 < x1 else -1
        sy     = 1 if y0 < y1 else -1
        err    = dx - dy
        steps  = max(dx, dy)

        for _ in range(steps - 1):
            key = (x, y, iz_occ)
            v = self.voxels.get(key, 0.0)
            self.voxels[key] = max(self.L_MIN,
                                   min(self.L_MAX, v + self.L_FREE))
            e2 = 2 * err
            if e2 > -dy:
                err -= dy;  x += sx
            if e2 <  dx:
                err += dx;  y += sy

    # ── 2D Occupancy Grid izdusumu ────────────────────────────────────────

    def to_occupancy_grid(self, stamp, frame_id='map'):
        """
        Z ekseni boyunca max log-odds alarak 2D OccupancyGrid olustur.
        """
        grid_lo = np.full((self.map_h, self.map_w), -20.0, dtype=np.float32)

        for (ix, iy, iz), val in self.voxels.items():
            if 0 <= ix < self.map_w and 0 <= iy < self.map_h:
                if val > grid_lo[iy, ix]:
                    grid_lo[iy, ix] = val

        occ = np.full((self.map_h, self.map_w), -1, dtype=np.int8)
        occ[grid_lo >   0.5] = 100   # engel
        occ[(grid_lo < -0.5) &
            (grid_lo > -15.0)] = 0   # serbest

        msg = OccupancyGrid()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id
        msg.info            = MapMetaData()
        msg.info.resolution = self.res
        msg.info.width      = self.map_w
        msg.info.height     = self.map_h
        msg.info.origin.position.x = self.x_range[0]
        msg.info.origin.position.y = self.y_range[0]
        msg.info.origin.orientation.w = 1.0
        msg.data = occ.flatten().tolist()
        return msg

    # ── 3D PointCloud2 ────────────────────────────────────────────────────

    def to_pointcloud2(self, stamp, frame_id='map'):
        """
        Engel olarak isaretlenmis voxellerin merkez koordinatlarini
        sensor_msgs/PointCloud2 olarak dondur.
        """
        pts = []
        for (ix, iy, iz), val in self.voxels.items():
            if val > 0.5:
                wx = self.x_range[0] + (ix + 0.5) * self.res
                wy = self.y_range[0] + (iy + 0.5) * self.res
                wz = self.z_range[0] + (iz + 0.5) * self.res
                pts.append((wx, wy, wz))

        if not pts:
            pts_arr = np.zeros((0, 3), dtype=np.float32)
        else:
            pts_arr = np.array(pts, dtype=np.float32)

        return xyz_to_pointcloud2(pts_arr, frame_id, stamp)


# ──────────────────────────────────────────────────────────────────────────────
#  EKF Pose Tahmincisi  [x, y, theta]
# ──────────────────────────────────────────────────────────────────────────────

class EKFPoseEstimator:

    def __init__(self):
        self.state = np.zeros(3, dtype=float)
        self.cov   = np.eye(3) * 0.1

        # Hareket modeli gurultuleri
        self.alpha = [0.05, 0.01, 0.01, 0.05]

        # 3D ICP olcum gurultusu
        self.R = np.diag([0.05**2, 0.05**2, np.deg2rad(2.0)**2])

    def predict(self, delta_x, delta_y, delta_theta):
        x, y, theta = self.state
        c, s = math.cos(theta), math.sin(theta)

        self.state[0] += c * delta_x - s * delta_y
        self.state[1] += s * delta_x + c * delta_y
        self.state[2]  = normalize_angle(theta + delta_theta)

        F = np.array([
            [1, 0, -s * delta_x - c * delta_y],
            [0, 1,  c * delta_x - s * delta_y],
            [0, 0,  1]
        ])

        trans = math.sqrt(delta_x**2 + delta_y**2)
        noise = max(trans, 1e-4)
        Q = np.diag([
            self.alpha[0] * noise**2 + self.alpha[1] * delta_theta**2 + 1e-6,
            self.alpha[0] * noise**2 + self.alpha[1] * delta_theta**2 + 1e-6,
            self.alpha[2] * noise**2 + self.alpha[3] * delta_theta**2 + 1e-6,
        ])
        self.cov = F @ self.cov @ F.T + Q

    def update(self, meas_x, meas_y, meas_theta):
        z    = np.array([meas_x, meas_y, meas_theta])
        H    = np.eye(3)
        S    = H @ self.cov @ H.T + self.R
        K    = self.cov @ H.T @ np.linalg.inv(S)
        innov = z - self.state
        innov[2] = normalize_angle(innov[2])
        self.state = self.state + K @ innov
        self.state[2] = normalize_angle(self.state[2])
        self.cov   = (np.eye(3) - K @ H) @ self.cov

    @property
    def x(self):     return float(self.state[0])
    @property
    def y(self):     return float(self.state[1])
    @property
    def theta(self): return float(self.state[2])
    @property
    def pose(self):  return (self.x, self.y, self.theta)


# ──────────────────────────────────────────────────────────────────────────────
#  Ana 3D SLAM Dugumu
# ──────────────────────────────────────────────────────────────────────────────

class TeknoFestSLAM3D:

    def __init__(self):
        rospy.init_node('teknofest_slam', anonymous=False)

        # ── Parametreler ────────────────────────────────────────────────────
        self.map_resolution   = rospy.get_param('~map_resolution',   0.10)
        self.map_size_m       = rospy.get_param('~map_size_m',       50.0)
        self.z_min            = rospy.get_param('~z_min',           -0.3)
        self.z_max            = rospy.get_param('~z_max',            3.0)
        self.pc_min_range     = rospy.get_param('~pc_min_range',     0.3)
        self.pc_max_range     = rospy.get_param('~pc_max_range',    50.0)
        self.icp_max_dist     = rospy.get_param('~icp_max_dist',     1.0)
        self.min_travel_dist  = rospy.get_param('~min_travel_dist',  0.15)
        self.min_travel_angle = rospy.get_param('~min_travel_angle', 0.10)
        self.map_pub_rate     = rospy.get_param('~map_pub_rate',     0.5)
        self.use_imu          = rospy.get_param('~use_imu',         False)
        self.cloud_topic      = rospy.get_param('~cloud_topic',
                                                '/velodyne_points')

        half = self.map_size_m / 2.0

        # ── Alt sistemler ──────────────────────────────────────────────────
        self.ekf     = EKFPoseEstimator()
        self.voxmap  = VoxelMap3D(
            resolution = self.map_resolution,
            x_range    = (-half, half),
            y_range    = (-half, half),
            z_range    = (self.z_min, self.z_max)
        )
        self.icp = ICP3D(max_corr_dist=self.icp_max_dist)

        # ── Durum ──────────────────────────────────────────────────────────
        self.lock              = Lock()
        self.last_odom_pose    = None
        self.accumulated_dx    = 0.0
        self.accumulated_dy    = 0.0
        self.accumulated_dth   = 0.0
        self.reference_cloud   = None   # son referans nokta bulutu (robot cercev.)
        self.imu_yaw           = None
        self.path_poses        = []

        # ── TF ────────────────────────────────────────────────────────────
        self.tf_br     = tf2_ros.TransformBroadcaster()
        self.tf_buf    = tf2_ros.Buffer()
        self.tf_listen = tf2_ros.TransformListener(self.tf_buf)

        # ── Publisher ─────────────────────────────────────────────────────
        self.map2d_pub  = rospy.Publisher('/map',       OccupancyGrid,
                                          queue_size=1, latch=True)
        self.map3d_pub  = rospy.Publisher('/map_cloud', PointCloud2,
                                          queue_size=1, latch=True)
        self.pose_pub   = rospy.Publisher('/slam/pose', PoseWithCovarianceStamped,
                                          queue_size=5)
        self.path_pub   = rospy.Publisher('/slam/path', Path, queue_size=5)

        # ── Subscriber ────────────────────────────────────────────────────
        rospy.Subscriber(self.cloud_topic, PointCloud2,
                         self._cloud_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber('/odom', Odometry, self._odom_cb, queue_size=20)
        if self.use_imu:
            rospy.Subscriber('/imu/data', Imu, self._imu_cb, queue_size=20)

        # ── Harita yayin zamanlayicisi ─────────────────────────────────────
        rospy.Timer(rospy.Duration(1.0 / self.map_pub_rate),
                    self._map_timer_cb)

        rospy.loginfo("[3D-SLAM] Dugum baslatildi.")
        rospy.loginfo("[3D-SLAM] Harita: %.0f x %.0f m @ %.2f m/voxel | z:[%.1f,%.1f]",
                      self.map_size_m, self.map_size_m,
                      self.map_resolution, self.z_min, self.z_max)
        rospy.loginfo("[3D-SLAM] PointCloud topic: %s", self.cloud_topic)

    # ══════════════════════════════════════════════════════════════════════════
    #  Callback'ler
    # ══════════════════════════════════════════════════════════════════════════

    def _odom_cb(self, msg):
        with self.lock:
            q = msg.pose.pose.orientation
            _, _, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
            curr = (msg.pose.pose.position.x,
                    msg.pose.pose.position.y,
                    yaw)

            if self.last_odom_pose is None:
                self.last_odom_pose = curr
                return

            prev = self.last_odom_pose
            c, s = math.cos(prev[2]), math.sin(prev[2])
            dx   =  c * (curr[0] - prev[0]) + s * (curr[1] - prev[1])
            dy   = -s * (curr[0] - prev[0]) + c * (curr[1] - prev[1])
            dth  = normalize_angle(curr[2] - prev[2])

            if self.use_imu and self.imu_yaw is not None:
                dth = normalize_angle(self.imu_yaw - prev[2]) * 0.8 + dth * 0.2

            self.ekf.predict(dx, dy, dth)
            self.accumulated_dx  += dx
            self.accumulated_dy  += dy
            self.accumulated_dth += abs(dth)
            self.last_odom_pose   = curr

    def _imu_cb(self, msg):
        q = msg.orientation
        _, _, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
        with self.lock:
            self.imu_yaw = yaw

    def _cloud_cb(self, msg):
        with self.lock:
            # ── PointCloud2 -> Nx3 numpy ──────────────────────────────────
            pts = pointcloud2_to_xyz(
                msg,
                max_range  = self.pc_max_range,
                min_range  = self.pc_min_range,
                z_min      = self.z_min,
                z_max      = self.z_max,
                voxel_size = self.map_resolution
            )
            if pts is None or len(pts) < 30:
                return

            # ── Yeterli hareket kontrolu ─────────────────────────────────
            travel = math.sqrt(self.accumulated_dx**2 + self.accumulated_dy**2)
            if (self.reference_cloud is not None and
                travel < self.min_travel_dist and
                self.accumulated_dth < self.min_travel_angle):
                return

            # ── 3D ICP Scan Matching ──────────────────────────────────────
            if self.reference_cloud is not None:
                guess = (self.accumulated_dx,
                         self.accumulated_dy,
                         self.accumulated_dth)

                delta, success = self.icp.match(
                    self.reference_cloud, pts, initial_guess=guess)

                if success:
                    # Onceki pose tahminine ICP deltasini uygula
                    prev_x     = self.ekf.x     - math.cos(self.ekf.theta) * self.accumulated_dx \
                                                 + math.sin(self.ekf.theta) * self.accumulated_dy
                    prev_y     = self.ekf.y     - math.sin(self.ekf.theta) * self.accumulated_dx \
                                                 - math.cos(self.ekf.theta) * self.accumulated_dy
                    prev_theta = normalize_angle(self.ekf.theta - self.accumulated_dth)

                    dx_w = math.cos(prev_theta) * delta[0] - math.sin(prev_theta) * delta[1]
                    dy_w = math.sin(prev_theta) * delta[0] + math.cos(prev_theta) * delta[1]
                    meas_x     = prev_x + dx_w
                    meas_y     = prev_y + dy_w
                    meas_theta = normalize_angle(prev_theta + delta[2])

                    self.ekf.update(meas_x, meas_y, meas_theta)
                    rospy.logdebug("[3D-SLAM] ICP OK  dx=%.3f dy=%.3f dth=%.3f",
                                   *delta)
                else:
                    rospy.logwarn_throttle(5.0, "[3D-SLAM] ICP basarisiz, odometri kullaniliyor.")

            # ── Harita guncelle ───────────────────────────────────────────
            self.voxmap.update(self.ekf.pose, pts)
            self.reference_cloud = pts.copy()

            # Birikim sifirla
            self.accumulated_dx  = 0.0
            self.accumulated_dy  = 0.0
            self.accumulated_dth = 0.0

            # ── Yayinlar ─────────────────────────────────────────────────
            t = msg.header.stamp
            self._publish_pose(t)
            self._publish_tf(t)
            self._update_path(t)

    # ══════════════════════════════════════════════════════════════════════════
    #  Yayinlama yardimcilari
    # ══════════════════════════════════════════════════════════════════════════

    def _publish_pose(self, stamp):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp    = stamp
        msg.header.frame_id = 'map'
        msg.pose.pose.position.x = self.ekf.x
        msg.pose.pose.position.y = self.ekf.y
        q = tft.quaternion_from_euler(0, 0, self.ekf.theta)
        msg.pose.pose.orientation = Quaternion(*q)

        cov6 = np.zeros(36)
        cov6[0]  = self.ekf.cov[0, 0]
        cov6[1]  = self.ekf.cov[0, 1]
        cov6[6]  = self.ekf.cov[1, 0]
        cov6[7]  = self.ekf.cov[1, 1]
        cov6[35] = self.ekf.cov[2, 2]
        msg.pose.covariance = cov6.tolist()
        self.pose_pub.publish(msg)

    def _publish_tf(self, stamp):
        t = TransformStamped()
        t.header.stamp    = stamp
        t.header.frame_id = 'map'
        t.child_frame_id  = 'odom'
        t.transform.translation.x = self.ekf.x
        t.transform.translation.y = self.ekf.y
        t.transform.translation.z = 0.0
        q = tft.quaternion_from_euler(0, 0, self.ekf.theta)
        t.transform.rotation = Quaternion(*q)
        self.tf_br.sendTransform(t)

    def _update_path(self, stamp):
        ps = PoseStamped()
        ps.header.stamp    = stamp
        ps.header.frame_id = 'map'
        ps.pose.position.x = self.ekf.x
        ps.pose.position.y = self.ekf.y
        q = tft.quaternion_from_euler(0, 0, self.ekf.theta)
        ps.pose.orientation = Quaternion(*q)
        self.path_poses.append(ps)
        if len(self.path_poses) > 5000:
            self.path_poses = self.path_poses[-5000:]

        path = Path()
        path.header.stamp    = stamp
        path.header.frame_id = 'map'
        path.poses           = self.path_poses
        self.path_pub.publish(path)

    def _map_timer_cb(self, _event):
        now = rospy.Time.now()
        with self.lock:
            map2d = self.voxmap.to_occupancy_grid(now)
            map3d = self.voxmap.to_pointcloud2(now)
        self.map2d_pub.publish(map2d)
        self.map3d_pub.publish(map3d)

    # ══════════════════════════════════════════════════════════════════════════

    def run(self):
        rospy.loginfo("[3D-SLAM] Calistirildi — Ctrl+C ile durdurun.")
        rospy.spin()


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    try:
        TeknoFestSLAM3D().run()
    except rospy.ROSInterruptException:
        pass
