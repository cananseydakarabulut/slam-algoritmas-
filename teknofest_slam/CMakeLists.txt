cmake_minimum_required(VERSION 3.0.2)
project(teknofest_slam)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf
  visualization_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/slam_node.py
  scripts/map_saver.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config rviz urdf worlds
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
