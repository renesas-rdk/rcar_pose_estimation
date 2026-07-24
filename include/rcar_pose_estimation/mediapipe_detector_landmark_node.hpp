// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#pragma once

#include <array>
#include <cstddef>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <memory>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <vector>

#include "rcar_mediapipe_hand/mediapipe_hand_detector_model.hpp"
#include "rcar_model/frame_source.hpp"
#include "rcar_model/graph_runner.hpp"
#include "rcar_model/model_input.hpp"
#include "rcar_model/model_result.hpp"
#include "renesas_model_utils_ros2/model_utils.hpp"

namespace rcar_pose_estimation
{

// Detector lane: each input remembers the source frame so the result
// handler crops from the *exact* image the detector ran on.
struct DetectorTag
{
  cv::Mat source_image;
  std_msgs::msg::Header header;
};

// Landmark lane: each crop carries the inverse affine that maps the
// 224x224 oriented hand crop back to source-image coords. The affine
// captures the BlazePalm-style rotated ROI (rotation from wrist->middle
// MCP, 0.5w directional shift toward middle finger, 2.5x scale).
struct LandmarkTag
{
  cv::Matx23f affine_inv;  // 2x3, crop-space -> source-image-space
  std_msgs::msg::Header header;
};

// MediaPipe palm detector -> MediaPipe hand-landmark cascade in a single
// ROS 2 node. Same dual-lane / single-exec_config structure as
// YoloxMediapipeCascade - see that header for the rationale on why both
// stages must co-locate in one graph (V4H DSP single-process invariant,
// process-global GraphContext).
//
// `compute_roi_corners` is intentionally NOT computed here yet - the
// landmark stage feeds on the axis-aligned bbox crop (matching the
// yolox cascade). The 7 palm keypoints emitted by the detector are
// published on /palm_keypoints so a future rotated-ROI builder in this
// package can consume them.
class MediapipeDetectorLandmarkCascade : public rclcpp::Node
{
public:
  MediapipeDetectorLandmarkCascade();
  ~MediapipeDetectorLandmarkCascade() override;

private:
  void start_graph();
  void on_image(sensor_msgs::msg::Image::ConstSharedPtr msg);
  void on_detector_result(std::unique_ptr<rcar_model::ModelResult> r);
  void on_landmark_result(std::unique_ptr<rcar_model::ModelResult> r);

  geometry_msgs::msg::PoseArray to_bbox_pose_array(
    const std::vector<rcar_mediapipe_hand::MediapipeHandDetection> & dets,
    const std_msgs::msg::Header & header) const;

  geometry_msgs::msg::PoseArray to_palm_keypoint_pose_array(
    const std::vector<rcar_mediapipe_hand::MediapipeHandDetection> & dets,
    const std_msgs::msg::Header & header) const;

  geometry_msgs::msg::PoseArray to_roi_pose_array(
    const std::vector<std::array<cv::Point2f, 4>> & rois,
    const std_msgs::msg::Header & header) const;

  // params
  std::string cascade_model_type_;
  std::string detector_class_;
  float presence_threshold_{0.5f};
  std::size_t landmark_queue_depth_{8};

  // EMA smoothing across consecutive landmark frames (same pattern as
  // YoloxMediapipeCascade).
  bool smoothing_enabled_{true};
  double smoothing_factor_{0.7};
  std::vector<rcar_model::KeyPoint> prev_landmarks_;

  renesas_model_utils::V4HModelConfig cfg_;

  // ROS I/O
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr bbox_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr palm_keypoint_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr palm_roi_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr keypoint_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr timing_pub_detector_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr timing_pub_landmark_;

  std::shared_ptr<rcar_model::TaggedFrameSource<DetectorTag>> detector_frame_source_;
  std::shared_ptr<rcar_model::TaggedFrameSource<LandmarkTag>> landmark_frame_source_;
  std::unique_ptr<rcar_model::GraphHandle> graph_;
};

}  // namespace rcar_pose_estimation
