# *********************************************************************************************************************
# Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
#
# The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
# and/or its licensors ("Renesas") and subject to statutory and contractual protections.
#
# Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
# display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
# purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
# SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
# WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
# NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
# INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
# OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
# be subject to different terms.
# *********************************************************************************************************************
"""Live-camera launch — v4l2_camera → MediaPipe palm detector → MediaPipe landmark → foxglove.

Pipeline (single-process cascade):
    v4l2_camera_node                                 → /image_raw
    mediapipe_detector_landmark_pose_estimation      → /pose_estimation/bounding_box
                                                       /pose_estimation/palm_keypoints
                                                       /pose_estimation/hand_landmarks
                                                       /pose_estimation/inference_timing_detector
                                                       /pose_estimation/inference_timing_mediapipe
    foxglove_keypoint_publisher_node × 2  (bbox + 21-point hand skeleton)
    inference_timing_overlay × 2
    foxglove_bridge
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Limit TVM to one thread. On R-Car V4H, inference runs on the accelerator,
    # and each additional TVM worker thread busy-waits on a CPU core.
    set_tvm_threads = SetEnvironmentVariable('TVM_NUM_THREADS', '1')

    fkp_dir = get_package_share_directory('foxglove_keypoint_publisher')
    bbox_pose_config     = os.path.join(fkp_dir, 'config', 'poses', 'bounding_box.yaml')
    landmark_pose_config = os.path.join(fkp_dir, 'config', 'poses', 'hand_landmarks.yaml')

    video_device_arg = DeclareLaunchArgument(
        'video_device', default_value='/dev/video0',
        description='V4L2 device path for the camera.')

    camera = Node(
        package='v4l2_camera',
        executable='v4l2_camera_node',
        name='v4l2_camera',
        parameters=[{
            'video_device': LaunchConfiguration('video_device'),
            'pixel_format': 'YUYV',
            'output_encoding': 'rgb8',
        }],
        remappings=[('/image_raw', '/image_raw')],
    )

    detection = Node(
        package='rcar_pose_estimation',
        executable='mediapipe_detector_landmark_pose_estimation',
        name='pose_estimation',
        parameters=[{
            'cascade_model_type':      'mediapipe_hand_detector_landmark_cascade',
            'processing_queue_size':   1,
            'confidence_threshold':    0.5,
            'iou_threshold':           0.3,
            'presence_threshold':      0.5,
            'landmark_queue_depth':    8,
            'smoothing_enabled':       True,
            'smoothing_factor':        0.6,
        }],
        remappings=[
            ('/image_raw',                   '/image_raw'),
            ('/bounding_box',                '/pose_estimation/bounding_box'),
            ('/palm_keypoints',              '/pose_estimation/palm_keypoints'),
            ('/palm_roi',                    '/pose_estimation/palm_roi'),
            ('/hand_landmarks',              '/pose_estimation/hand_landmarks'),
            ('/inference_timing_detector',   '/pose_estimation/inference_timing_detector'),
            ('/inference_timing_mediapipe',  '/pose_estimation/inference_timing_mediapipe'),
        ],
        output='screen',
    )

    bbox_visualizer = Node(
        package='foxglove_keypoint_publisher',
        executable='foxglove_keypoint_publisher_node',
        name='bbox_visualizer',
        parameters=[{'config_file': bbox_pose_config}],
        remappings=[
            ('/keypoint_poses',         '/pose_estimation/bounding_box'),
            ('/keypoint_visualization', '/pose_estimation/bounding_box_visualization'),
        ],
        output='screen',
    )

    landmark_visualizer = Node(
        package='foxglove_keypoint_publisher',
        executable='foxglove_keypoint_publisher_node',
        name='landmark_visualizer',
        parameters=[{'config_file': landmark_pose_config}],
        remappings=[
            ('/keypoint_poses',         '/pose_estimation/hand_landmarks'),
            ('/keypoint_visualization', '/pose_estimation/hand_landmarks_visualization'),
        ],
        output='screen',
    )

    timing_overlay_detector = Node(
        package='foxglove_keypoint_publisher',
        executable='inference_timing_overlay_node',
        name='inference_timing_overlay_detector',
        parameters=[{'overlay_x': 8.0, 'overlay_y': 18.0}],
        remappings=[
            ('/inference_timing',                '/pose_estimation/inference_timing_detector'),
            ('/inference_timing_visualization',  '/pose_estimation/inference_timing_detector_visualization'),
        ],
        output='screen',
    )

    timing_overlay_mediapipe = Node(
        package='foxglove_keypoint_publisher',
        executable='inference_timing_overlay_node',
        name='inference_timing_overlay_mediapipe',
        parameters=[{'overlay_x': 8.0, 'overlay_y': 110.0}],
        remappings=[
            ('/inference_timing',                '/pose_estimation/inference_timing_mediapipe'),
            ('/inference_timing_visualization',  '/pose_estimation/inference_timing_mediapipe_visualization'),
        ],
        output='screen',
    )

    foxglove = Node(
        package='foxglove_bridge',
        executable='foxglove_bridge',
        name='foxglove_bridge',
        parameters=[{
            'port': 8765,
            'address': '0.0.0.0',
            'use_compression': False,
            'send_buffer_limit': 10000000,
        }],
        output='screen',
    )

    return LaunchDescription([
        set_tvm_threads,
        video_device_arg,
        camera, detection,
        bbox_visualizer, landmark_visualizer,
        timing_overlay_detector, timing_overlay_mediapipe,
        foxglove,
    ])
