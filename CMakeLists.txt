cmake_minimum_required(VERSION 3.19)
project(rcar_pose_estimation)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wno-error)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rcar_model REQUIRED)
find_package(rcar_yolox REQUIRED)
find_package(rcar_mediapipe_hand REQUIRED)
find_package(renesas_model_utils_ros2 REQUIRED)

set(SHARED_INCLUDES
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(yolox_mediapipe_pose_estimation src/yolox_mediapipe_node.cpp)
target_include_directories(yolox_mediapipe_pose_estimation PUBLIC ${SHARED_INCLUDES})
ament_target_dependencies(yolox_mediapipe_pose_estimation
  rclcpp sensor_msgs std_msgs geometry_msgs diagnostic_msgs
  OpenCV
  rcar_model rcar_yolox rcar_mediapipe_hand renesas_model_utils_ros2)

add_executable(mediapipe_detector_landmark_pose_estimation
  src/mediapipe_detector_landmark_node.cpp)
target_include_directories(mediapipe_detector_landmark_pose_estimation PUBLIC ${SHARED_INCLUDES})
ament_target_dependencies(mediapipe_detector_landmark_pose_estimation
  rclcpp sensor_msgs std_msgs geometry_msgs diagnostic_msgs
  OpenCV
  rcar_model rcar_mediapipe_hand renesas_model_utils_ros2)

install(TARGETS yolox_mediapipe_pose_estimation
                mediapipe_detector_landmark_pose_estimation
        RUNTIME DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY include/ DESTINATION include/)
install(DIRECTORY config   DESTINATION share/${PROJECT_NAME})
install(DIRECTORY launch   DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
