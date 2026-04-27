#!/usr/bin/env python3
"""
Harita kayit dugumu.
Kullanim: rosrun teknofest_slam map_saver.py _filename:=harita
"""

import rospy
import os
import numpy as np
from nav_msgs.msg import OccupancyGrid


class MapSaver:

    def __init__(self):
        rospy.init_node('map_saver', anonymous=True)
        self.filename = rospy.get_param('~filename', 'teknofest_map')
        self.saved    = False
        rospy.Subscriber('/map', OccupancyGrid, self._map_cb, queue_size=1)
        rospy.loginfo("[MapSaver] '%s' olarak kaydedilecek.", self.filename)

    def _map_cb(self, msg):
        if self.saved:
            return

        w  = msg.info.width
        h  = msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y

        data = np.array(msg.data, dtype=np.int8).reshape((h, w))

        # PNG kaydet (pgm formati — ROS standardi)
        pgm_path = self.filename + '.pgm'
        yaml_path = self.filename + '.yaml'

        # PGM yaz (0=beyaz/serbest, 205=gri/bilinmiyor, 0=siyah/engel)
        img = np.full((h, w), 205, dtype=np.uint8)  # bilinmiyor
        img[data == 0]   = 254  # serbest -> beyaz
        img[data == 100] = 0    # engel   -> siyah

        # PGM P5 binary format
        with open(pgm_path, 'wb') as f:
            header = f'P5\n{w} {h}\n255\n'
            f.write(header.encode())
            f.write(np.flipud(img).tobytes())

        # YAML meta veri
        with open(yaml_path, 'w') as f:
            f.write(f"image: {os.path.basename(pgm_path)}\n")
            f.write(f"resolution: {res}\n")
            f.write(f"origin: [{ox}, {oy}, 0.0]\n")
            f.write("negate: 0\n")
            f.write("occupied_thresh: 0.65\n")
            f.write("free_thresh: 0.196\n")

        rospy.loginfo("[MapSaver] Harita kaydedildi: %s, %s", pgm_path, yaml_path)
        self.saved = True
        rospy.signal_shutdown("Harita kaydedildi.")

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        MapSaver().run()
    except rospy.ROSInterruptException:
        pass
