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
#include "rcar_pose_estimation/mediapipe_detector_landmark_node.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "rcar_mediapipe_hand/mediapipe_hand_landmark_model.hpp"
#include "rcar_model/model_result.hpp"

namespace rcar_pose_estimation
{

namespace
{

// Rotated ROI parameters - must match qai_hub_models.mediapipe_hand /
// run_pipeline.py / prepostproc.cc. The palm detector's bbox covers only
// the palm, so the landmark model needs an enlarged, oriented hand crop
// to see the fingers.
constexpr int kLandmarkCropSize =
  224;  // landmark backbone is 224x224; warping directly to this avoids a redundant letterbox
constexpr float kRoiDxy = 0.5f;    // directional shift toward middle finger (x box width)
constexpr float kRoiScale = 2.5f;  // enlarge palm box to cover the full hand
constexpr float kRoiOffsetRad = static_cast<float>(M_PI_2);
constexpr int kKpWrist = 0;
constexpr int kKpMiddleMcp = 2;

// 4 corners ordered TL, BL, TR, BR - matches qai_hub_models'
// compute_box_corners_with_rotation. Returns corners in source-image
// coords. `kps` must also be in source-image coords.
std::array<cv::Point2f, 4> compute_roi_corners(
  const cv::Rect & bbox, const std::array<cv::Point2f, 7> & kps)
{
  const float x1 = static_cast<float>(bbox.x);
  const float y1 = static_cast<float>(bbox.y);
  const float w0 = static_cast<float>(bbox.width);
  const float h0 = static_cast<float>(bbox.height);
  float xc = x1 + 0.5f * w0;
  float yc = y1 + 0.5f * h0;

  const cv::Point2f & wrist = kps[kKpWrist];
  const cv::Point2f & middle = kps[kKpMiddleMcp];
  const float theta = std::atan2(wrist.y - middle.y, wrist.x - middle.x) - kRoiOffsetRad;

  const float dx = middle.x - wrist.x;
  const float dy = middle.y - wrist.y;
  const float vec_len = std::hypot(dx, dy) + 1e-9f;
  xc += kRoiDxy * w0 * dx / vec_len;
  yc += kRoiDxy * w0 * dy / vec_len;

  const float hw = 0.5f * w0 * kRoiScale;
  const float hh = 0.5f * h0 * kRoiScale;

  // Unit-square corners (TL, BL, TR, BR).
  const float ux[4] = {-1.f, -1.f, 1.f, 1.f};
  const float uy[4] = {-1.f, 1.f, -1.f, 1.f};
  const float c = std::cos(theta);
  const float s = std::sin(theta);
  std::array<cv::Point2f, 4> out;
  for (int i = 0; i < 4; ++i) {
    const float px = ux[i] * hw;
    const float py = uy[i] * hh;
    out[i].x = c * px - s * py + xc;
    out[i].y = s * px + c * py + yc;
  }
  return out;
}

// Affine-warp the rotated ROI quad into a (crop_size x crop_size) BGR
// patch. Returns the crop and the inverse affine so callers can map
// crop-space points back to source-image space.
bool extract_rotated_crop(
  const cv::Mat & source_bgr, const std::array<cv::Point2f, 4> & corners, int crop_size,
  cv::Mat & out_crop, cv::Matx23f & out_affine_inv)
{
  // (TL, BL, TR) -> (0,0), (0,crop-1), (crop-1,0). Matches
  // run_pipeline.crop_roi exactly.
  const cv::Point2f src[3] = {corners[0], corners[1], corners[2]};
  const cv::Point2f dst[3] = {
    cv::Point2f(0.f, 0.f),
    cv::Point2f(0.f, static_cast<float>(crop_size - 1)),
    cv::Point2f(static_cast<float>(crop_size - 1), 0.f),
  };
  const cv::Mat affine_fwd = cv::getAffineTransform(src, dst);
  if (affine_fwd.empty()) return false;

  cv::warpAffine(
    source_bgr, out_crop, affine_fwd, cv::Size(crop_size, crop_size), cv::INTER_LINEAR,
    cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  if (out_crop.empty()) return false;

  cv::Mat affine_inv;
  cv::invertAffineTransform(affine_fwd, affine_inv);
  // affine_inv is CV_64F (cv::getAffineTransform default). Convert to
  // float for cheap per-keypoint application.
  affine_inv.convertTo(affine_inv, CV_32F);
  out_affine_inv = cv::Matx23f(reinterpret_cast<const float *>(affine_inv.ptr()));
  return true;
}

cv::Point2f apply_affine(const cv::Matx23f & a, float x, float y)
{
  return cv::Point2f(a(0, 0) * x + a(0, 1) * y + a(0, 2), a(1, 0) * x + a(1, 1) * y + a(1, 2));
}

}  // namespace

MediapipeDetectorLandmarkCascade::MediapipeDetectorLandmarkCascade()
: rclcpp::Node("mediapipe_detector_landmark_pose_estimation")
{
  cascade_model_type_ = declare_parameter<std::string>(
    "cascade_model_type", "mediapipe_hand_detector_landmark_cascade");

  const double confidence_param = declare_parameter<double>("confidence_threshold", 0.5);
  const double iou_param = declare_parameter<double>("iou_threshold", 0.3);
  const double presence_param = declare_parameter<double>("presence_threshold", 0.5);
  const int processing_queue_size =
    static_cast<int>(declare_parameter<int>("processing_queue_size", 1));
  const int landmark_queue_depth_param =
    static_cast<int>(declare_parameter<int>("landmark_queue_depth", 8));
  smoothing_enabled_ = declare_parameter<bool>("smoothing_enabled", true);
  smoothing_factor_ =
    declare_parameter<double>("smoothing_factor", 0.7);  // (0-1), higher = more smoothing

  cfg_ = renesas_model_utils::load_v4h_model_config("rcar_pose_estimation", cascade_model_type_);
  if (cfg_.exec_config.empty()) {
    RCLCPP_FATAL(
      get_logger(), "cascade_model_type='%s' has no exec_config in models_config.yaml",
      cascade_model_type_.c_str());
    throw std::runtime_error("missing cascade exec_config");
  }

  cfg_.confidence_threshold = static_cast<float>(confidence_param);
  cfg_.iou_threshold = static_cast<float>(iou_param);
  presence_threshold_ = static_cast<float>(presence_param);
  landmark_queue_depth_ =
    landmark_queue_depth_param > 0 ? static_cast<std::size_t>(landmark_queue_depth_param) : 8u;

  detector_class_ = cfg_.class_names.empty() ? "hand" : cfg_.class_names.front();

  detector_frame_source_ = std::make_shared<rcar_model::TaggedFrameSource<DetectorTag>>();
  const std::size_t detector_depth =
    processing_queue_size > 0 ? static_cast<std::size_t>(processing_queue_size) : 1u;
  detector_frame_source_->set_max_depth(detector_depth);

  landmark_frame_source_ = std::make_shared<rcar_model::TaggedFrameSource<LandmarkTag>>();
  landmark_frame_source_->set_max_depth(landmark_queue_depth_);

  rclcpp::QoS img_qos{rclcpp::KeepLast(detector_depth)};
  img_qos.reliable().durability_volatile();
  image_sub_ = create_subscription<sensor_msgs::msg::Image>(
    "image_raw", img_qos,
    std::bind(&MediapipeDetectorLandmarkCascade::on_image, this, std::placeholders::_1));

  bbox_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("bounding_box", 10);
  palm_keypoint_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("palm_keypoints", 10);
  palm_roi_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("palm_roi", 10);
  keypoint_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("hand_landmarks", 10);

  rclcpp::QoS timing_qos{rclcpp::KeepLast(1)};
  timing_qos.best_effort().durability_volatile();
  timing_pub_detector_ = create_publisher<diagnostic_msgs::msg::DiagnosticStatus>(
    "inference_timing_detector", timing_qos);
  timing_pub_landmark_ = create_publisher<diagnostic_msgs::msg::DiagnosticStatus>(
    "inference_timing_mediapipe", timing_qos);

  start_graph();
}

MediapipeDetectorLandmarkCascade::~MediapipeDetectorLandmarkCascade()
{
  if (detector_frame_source_) detector_frame_source_->stop();
  if (landmark_frame_source_) landmark_frame_source_->stop();
  graph_.reset();
}

void MediapipeDetectorLandmarkCascade::start_graph()
{
  rcar_model::GraphSession session;

  const float score_t = cfg_.confidence_threshold;
  const float iou_t = cfg_.iou_threshold;
  const float presence_t = presence_threshold_;
  const bool bgr_input = (cfg_.input_order == "bgr");

  session.make_model = [score_t, iou_t, presence_t, bgr_input](
                         const std::string & name) -> std::unique_ptr<rcar_model::BaseModel> {
    if (name == "mediapipe_det") {
      auto m = std::make_unique<rcar_mediapipe_hand::MediapipeHandDetectorDspModel>();
      m->set_score_threshold(score_t);
      m->set_iou_threshold(iou_t);
      // BlazePalm reference expects RGB; the source frame is BGR
      // (ros_image_to_bgr) so software_preprocess must swap.
      m->set_bgr_input(false);
      return m;
    }
    if (name == "mediapipe_landmark") {
      auto m = std::make_unique<rcar_mediapipe_hand::MediapipeDspModel>();
      m->set_bgr_input(bgr_input);
      m->set_presence_threshold(presence_t);
      return m;
    }
    return nullptr;
  };

  auto det_src = detector_frame_source_;
  auto lm_src = landmark_frame_source_;
  session.make_input =
    [det_src, lm_src](const std::string & input_name) -> std::shared_ptr<rcar_model::FrameSource> {
    if (input_name == "in0") return det_src;
    if (input_name == "in1") return lm_src;
    return nullptr;
  };

  session.on_result =
    [this](const std::string & model_name, std::unique_ptr<rcar_model::ModelResult> r) {
      if (model_name == "mediapipe_det") {
        on_detector_result(std::move(r));
      } else if (model_name == "mediapipe_landmark") {
        on_landmark_result(std::move(r));
      }
    };

  graph_ = rcar_model::start_graph(cfg_.exec_config, std::move(session));
}

void MediapipeDetectorLandmarkCascade::on_image(sensor_msgs::msg::Image::ConstSharedPtr msg)
{
  cv::Mat frame = renesas_model_utils::UtilsROS::ros_image_to_bgr(msg);
  if (frame.empty()) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000, "Unsupported encoding: %s", msg->encoding.c_str());
    return;
  }

  cv::Mat snapshot = frame.clone();

  rcar_model::ModelInput input;
  input.image = snapshot;
  input.roi = cv::Rect(0, 0, input.image.cols, input.image.rows);

  DetectorTag tag;
  tag.source_image = std::move(snapshot);
  tag.header = msg->header;

  detector_frame_source_->push(std::move(input), std::move(tag));
}

geometry_msgs::msg::PoseArray MediapipeDetectorLandmarkCascade::to_bbox_pose_array(
  const std::vector<rcar_mediapipe_hand::MediapipeHandDetection> & dets,
  const std_msgs::msg::Header & header) const
{
  geometry_msgs::msg::PoseArray out;
  out.header = header;
  out.poses.reserve(dets.size() * 8);
  for (const auto & d : dets) {
    renesas_model_utils::UtilsROS::encode_bounding_box_to_poses(
      out, d.bbox, detector_class_, /*class_id=*/0, d.confidence);
  }
  return out;
}

geometry_msgs::msg::PoseArray MediapipeDetectorLandmarkCascade::to_palm_keypoint_pose_array(
  const std::vector<rcar_mediapipe_hand::MediapipeHandDetection> & dets,
  const std_msgs::msg::Header & header) const
{
  geometry_msgs::msg::PoseArray out;
  out.header = header;
  out.poses.reserve(dets.size() * 7);
  for (const auto & d : dets) {
    for (const auto & kp : d.keypoints) {
      geometry_msgs::msg::Pose p;
      p.position.x = static_cast<double>(kp.x);
      p.position.y = static_cast<double>(kp.y);
      p.position.z = 0.0;
      p.orientation.w = 1.0;
      out.poses.push_back(p);
    }
  }
  return out;
}

geometry_msgs::msg::PoseArray MediapipeDetectorLandmarkCascade::to_roi_pose_array(
  const std::vector<std::array<cv::Point2f, 4>> & rois, const std_msgs::msg::Header & header) const
{
  geometry_msgs::msg::PoseArray out;
  out.header = header;
  out.poses.reserve(rois.size() * 4);
  // 4 corners per detection, order TL, BL, TR, BR (matches compute_roi_corners).
  for (const auto & corners : rois) {
    for (const auto & c : corners) {
      geometry_msgs::msg::Pose p;
      p.position.x = static_cast<double>(c.x);
      p.position.y = static_cast<double>(c.y);
      p.position.z = 0.0;
      p.orientation.w = 1.0;
      out.poses.push_back(p);
    }
  }
  return out;
}

void MediapipeDetectorLandmarkCascade::on_detector_result(
  std::unique_ptr<rcar_model::ModelResult> r)
{
  auto * det = dynamic_cast<rcar_mediapipe_hand::MediapipeHandDetectionResult *>(r.get());
  if (!det) return;

  DetectorTag tag;
  const bool have_tag = detector_frame_source_->consume_in_flight_tag(&tag);

  auto stat = renesas_model_utils::UtilsROS::encode_inference_timing_diagnostic(
    "rcar_mediapipe_det", det->preprocess_ms, det->inference_ms, det->postprocess_ms);
  if (stat) timing_pub_detector_->publish(*stat);

  if (!have_tag || tag.source_image.empty()) return;

  std_msgs::msg::Header header = tag.header;
  if (header.stamp.sec == 0 && header.stamp.nanosec == 0) {
    header.stamp = now();
  }

  std::vector<rcar_mediapipe_hand::MediapipeHandDetection> valid;
  valid.reserve(det->detections.size());
  for (const auto & d : det->detections)
    if (d.is_valid) valid.push_back(d);

  if (valid.empty()) {
    prev_landmarks_.clear();  // hand lost - drop smoothing anchor
    return;
  }

  bbox_pub_->publish(to_bbox_pose_array(valid, header));
  palm_keypoint_pub_->publish(to_palm_keypoint_pose_array(valid, header));

  // Build the rotated ROI for each detection, warp into an oriented
  // hand crop, and push that crop (not the axis-aligned bbox) into the
  // landmark lane. The bbox alone covers only the palm; the landmark
  // model was trained on a 2.5x-scaled, wrist->middle-MCP-aligned crop
  // that includes the fingers.
  const cv::Mat & frame_snap = tag.source_image;
  std::vector<std::array<cv::Point2f, 4>> rois;
  rois.reserve(valid.size());
  for (const auto & d : valid) {
    if (d.bbox.width < 8 || d.bbox.height < 8) continue;

    const auto corners = compute_roi_corners(d.bbox, d.keypoints);
    rois.push_back(corners);

    cv::Mat crop;
    cv::Matx23f affine_inv;
    if (!extract_rotated_crop(frame_snap, corners, kLandmarkCropSize, crop, affine_inv)) {
      continue;
    }

    rcar_model::ModelInput in;
    in.image = std::move(crop);
    in.roi = cv::Rect(0, 0, in.image.cols, in.image.rows);

    LandmarkTag lm_tag;
    lm_tag.affine_inv = affine_inv;
    lm_tag.header = header;
    landmark_frame_source_->push(std::move(in), std::move(lm_tag));
  }
  if (!rois.empty()) palm_roi_pub_->publish(to_roi_pose_array(rois, header));
}

void MediapipeDetectorLandmarkCascade::on_landmark_result(
  std::unique_ptr<rcar_model::ModelResult> r)
{
  auto * kp = dynamic_cast<rcar_model::KeyPointResult *>(r.get());
  if (!kp) return;

  LandmarkTag lm_tag;
  const bool have_tag = landmark_frame_source_->consume_in_flight_tag(&lm_tag);

  auto stat = renesas_model_utils::UtilsROS::encode_inference_timing_diagnostic(
    "rcar_mediapipe", kp->preprocess_ms, kp->inference_ms, kp->postprocess_ms);
  if (stat) timing_pub_landmark_->publish(*stat);

  if (!have_tag) return;

  if (kp->keypoints.empty()) {
    prev_landmarks_.clear();
    return;
  }

  // The landmark stage (single-TVM mediapipe_landmark; backbone + decoder in
  // one model) emits keypoints in crop-space - the 224x224 oriented hand
  // crop built in on_detector_result. Apply the inverse affine to lift
  // them into source-image coords.
  std::vector<rcar_model::KeyPoint> cur;
  cur.reserve(kp->keypoints.size());
  for (const auto & k : kp->keypoints) {
    const cv::Point2f p = apply_affine(lm_tag.affine_inv, k.x, k.y);
    rcar_model::KeyPoint sk = k;
    sk.x = p.x;
    sk.y = p.y;
    cur.push_back(sk);
  }

  if (smoothing_enabled_ && prev_landmarks_.size() == cur.size()) {
    const float a = static_cast<float>(smoothing_factor_);
    for (std::size_t i = 0; i < cur.size(); ++i) {
      cur[i].x = a * prev_landmarks_[i].x + (1.0f - a) * cur[i].x;
      cur[i].y = a * prev_landmarks_[i].y + (1.0f - a) * cur[i].y;
    }
  }
  prev_landmarks_ = cur;

  geometry_msgs::msg::PoseArray msg;
  msg.header = lm_tag.header;
  msg.poses.reserve(cur.size());
  for (const auto & k : cur) {
    geometry_msgs::msg::Pose p;
    p.position.x = static_cast<double>(k.x);
    p.position.y = static_cast<double>(k.y);
    p.position.z = 0.0;
    p.orientation.w = 1.0;
    msg.poses.push_back(p);
  }
  keypoint_pub_->publish(msg);
}

}  // namespace rcar_pose_estimation

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rcar_pose_estimation::MediapipeDetectorLandmarkCascade>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
