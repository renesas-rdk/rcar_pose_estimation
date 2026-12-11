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
#include "rcar_pose_estimation/yolox_mediapipe_node.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "rcar_mediapipe_hand/mediapipe_hand_landmark_model.hpp"
#include "rcar_model/model_result.hpp"

namespace rcar_pose_estimation
{

namespace
{
// Side of the square patch handed to the landmark model. It matches the model input so the patch
// is not resampled a second time.
constexpr int kLandmarkPatchSize = 224;
constexpr std::size_t kHandKeypointCount = 21;
// Square size relative to the palm landmarks, and its shift towards the fingers: the values the
// MediaPipe hand tracking graph uses to turn landmarks into the next frame's region of interest.
constexpr float kTrackedRoiScale = 2.0f;
constexpr float kTrackedRoiShift = 0.1f;
constexpr float kMinRoiSide = 16.0f;
// A tracked patch that produced no result within this time no longer blocks the next one.
constexpr std::chrono::milliseconds kTrackingInFlightTimeout{500};

// Image -> patch transform: the ROI centre goes to the patch centre and the hand's "up" direction
// to the top of the patch.
cv::Matx23f roi_to_patch_transform(const HandRoi & roi)
{
  const float scale = static_cast<float>(kLandmarkPatchSize) / roi.side;
  const cv::Point2f right(-roi.up.y, roi.up.x);
  const float half = kLandmarkPatchSize / 2.0f;
  return cv::Matx23f(
    scale * right.x, scale * right.y, half - scale * right.dot(roi.center), -scale * roi.up.x,
    -scale * roi.up.y, half + scale * roi.up.dot(roi.center));
}

// Region of interest for the next frame from this frame's landmarks: a square aligned with the
// wrist -> middle-knuckle direction that covers the whole hand whatever the fingers are doing,
// because it is sized from the palm landmarks only.
bool roi_from_landmarks(
  const std::vector<rcar_model::KeyPoint> & kp, const cv::Size & frame_size, HandRoi & roi)
{
  if (kp.size() < kHandKeypointCount) {
    return false;
  }
  cv::Point2f up(kp[9].x - kp[0].x, kp[9].y - kp[0].y);
  const float length = std::hypot(up.x, up.y);
  if (length < 1.0f) {
    return false;
  }
  up *= 1.0f / length;
  const cv::Point2f right(-up.y, up.x);

  const int palm_indices[] = {0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18};
  float min_r = 1e9f, max_r = -1e9f, min_u = 1e9f, max_u = -1e9f;
  for (const int index : palm_indices) {
    const cv::Point2f point(kp[index].x, kp[index].y);
    min_r = std::min(min_r, point.dot(right));
    max_r = std::max(max_r, point.dot(right));
    min_u = std::min(min_u, point.dot(up));
    max_u = std::max(max_u, point.dot(up));
  }
  roi.up = up;
  roi.side = kTrackedRoiScale * std::max(max_r - min_r, max_u - min_u);
  roi.center = right * ((min_r + max_r) / 2.0f) +
               up * ((min_u + max_u) / 2.0f + kTrackedRoiShift * roi.side);
  // Stop following once the hand has left the image.
  return roi.side >= kMinRoiSide && roi.center.x >= 0.0f && roi.center.y >= 0.0f &&
         roi.center.x < static_cast<float>(frame_size.width) &&
         roi.center.y < static_cast<float>(frame_size.height);
}
}  // namespace

YoloxMediapipeCascade::YoloxMediapipeCascade() : rclcpp::Node("yolox_mediapipe_pose_estimation")
{
  cascade_model_type_ =
    declare_parameter<std::string>("cascade_model_type", "yolox_mediapipe_cascade");

  const double confidence_param = declare_parameter<double>("confidence_threshold", 0.4);
  const double iou_param = declare_parameter<double>("iou_threshold", 0.45);
  const double presence_param = declare_parameter<double>("presence_threshold", 0.5);
  const int processing_queue_size =
    static_cast<int>(declare_parameter<int>("processing_queue_size", 1));
  const int mediapipe_queue_depth_param =
    static_cast<int>(declare_parameter<int>("mediapipe_queue_depth", 8));
  smoothing_enabled_ = declare_parameter<bool>("smoothing_enabled", true);
  smoothing_factor_ =
    declare_parameter<double>("smoothing_factor", 0.7);  // (0-1), higher = more smoothing

  roi_tracking_enabled_ = declare_parameter<bool>("roi_tracking_enabled", false);
  bbox_expansion_scale_ = declare_parameter<double>("bbox_expansion_scale", 1.0);
  RCLCPP_INFO(
    get_logger(), "ROI tracking: %s (bbox expansion scale %.2f)",
    roi_tracking_enabled_ ? "enabled" : "disabled", bbox_expansion_scale_);

  cfg_ = renesas_model_utils::load_v4h_model_config("rcar_pose_estimation", cascade_model_type_);
  if (cfg_.exec_config.empty()) {
    RCLCPP_FATAL(
      get_logger(), "cascade_model_type='%s' has no exec_config in models_config.yaml",
      cascade_model_type_.c_str());
    throw std::runtime_error("missing cascade exec_config");
  }

  // Override class+threshold in the loaded ModelConfig with node params so
  // the launch file can adjust without editing models_config.yaml.
  cfg_.confidence_threshold = static_cast<float>(confidence_param);
  cfg_.iou_threshold = static_cast<float>(iou_param);
  presence_threshold_ = static_cast<float>(presence_param);
  mediapipe_queue_depth_ =
    mediapipe_queue_depth_param > 0 ? static_cast<std::size_t>(mediapipe_queue_depth_param) : 8u;

  yolox_class_ = cfg_.class_names.empty() ? "hand" : cfg_.class_names.front();

  yolox_frame_source_ = std::make_shared<rcar_model::TaggedFrameSource<YoloxTag>>();
  const std::size_t yolox_depth =
    processing_queue_size > 0 ? static_cast<std::size_t>(processing_queue_size) : 1u;
  yolox_frame_source_->set_max_depth(yolox_depth);

  mediapipe_frame_source_ = std::make_shared<rcar_model::TaggedFrameSource<MediapipeTag>>();
  mediapipe_frame_source_->set_max_depth(mediapipe_queue_depth_);

  rclcpp::QoS img_qos{rclcpp::KeepLast(yolox_depth)};
  img_qos.reliable().durability_volatile();
  image_sub_ = create_subscription<sensor_msgs::msg::Image>(
    "image_raw", img_qos, std::bind(&YoloxMediapipeCascade::on_image, this, std::placeholders::_1));

  bbox_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("bounding_box", 10);
  keypoint_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("hand_landmarks", 10);

  rclcpp::QoS timing_qos{rclcpp::KeepLast(1)};
  timing_qos.best_effort().durability_volatile();
  timing_pub_yolox_ =
    create_publisher<diagnostic_msgs::msg::DiagnosticStatus>("inference_timing_yolox", timing_qos);
  timing_pub_mediapipe_ = create_publisher<diagnostic_msgs::msg::DiagnosticStatus>(
    "inference_timing_mediapipe", timing_qos);

  start_graph();
}

YoloxMediapipeCascade::~YoloxMediapipeCascade()
{
  if (yolox_frame_source_) yolox_frame_source_->stop();
  if (mediapipe_frame_source_) mediapipe_frame_source_->stop();
  graph_.reset();  // joins runner thread
}

void YoloxMediapipeCascade::start_graph()
{
  rcar_model::GraphSession session;

  const auto classes = cfg_.class_names;
  const float conf_t = cfg_.confidence_threshold;
  const float iou_t = cfg_.iou_threshold;
  const float presence_t = presence_threshold_;
  const bool bgr_input = (cfg_.input_order == "bgr");

  // Dispatch on the exact stage name declared in exec_config.json.
  // The cascade graph has one stage per role, so an exact match suffices
  // and the JSON owns the naming.
  session.make_model = [classes, conf_t, iou_t, presence_t, bgr_input](
                         const std::string & name) -> std::unique_ptr<rcar_model::BaseModel> {
    if (name == "yolox") {
      auto m = std::make_unique<rcar_yolox::YoloxModel>();
      m->set_class_names(classes);
      m->set_confidence_threshold(conf_t);
      m->set_iou_threshold(iou_t);
      m->set_bgr_input(bgr_input);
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

  // Each input port maps to its own FrameSource - no round-robin.
  auto yolox_src = yolox_frame_source_;
  auto mediapipe_src = mediapipe_frame_source_;
  session.make_input =
    [yolox_src,
     mediapipe_src](const std::string & input_name) -> std::shared_ptr<rcar_model::FrameSource> {
    if (input_name == "in0") return yolox_src;
    if (input_name == "in1") return mediapipe_src;
    return nullptr;
  };

  // Results emerge from the YOLOX stage and the mediapipe landmark stage -
  // the single TVM model now owns the full landmark pipeline
  // (backbone + decoder) and fans its outputs directly to out1.
  session.on_result =
    [this](const std::string & model_name, std::unique_ptr<rcar_model::ModelResult> r) {
      if (model_name == "yolox") {
        on_yolox_result(std::move(r));
      } else if (model_name == "mediapipe_landmark") {
        on_mediapipe_result(std::move(r));
      }
    };

  graph_ = rcar_model::start_graph(cfg_.exec_config, std::move(session));
}

void YoloxMediapipeCascade::on_image(sensor_msgs::msg::Image::ConstSharedPtr msg)
{
  cv::Mat frame = renesas_model_utils::UtilsROS::ros_image_to_bgr(msg);
  if (frame.empty()) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000, "Unsupported encoding: %s", msg->encoding.c_str());
    return;
  }

  // While the hand is being followed, feed the landmark lane directly from where its landmarks
  // were in the last result and leave YOLOX idle.
  if (roi_tracking_enabled_) {
    HandRoi roi;
    bool tracking = false;
    bool busy = false;
    {
      std::lock_guard<std::mutex> lock(tracking_mutex_);
      if (tracked_roi_valid_) {
        tracking = true;
        roi = tracked_roi_;
        const auto now_steady = std::chrono::steady_clock::now();
        if (tracking_in_flight_ && now_steady - tracking_pushed_at_ < kTrackingInFlightTimeout) {
          busy = true;
        } else {
          tracking_in_flight_ = true;
          tracking_pushed_at_ = now_steady;
        }
      }
    }
    if (tracking) {
      if (busy) {
        return;  // the previous patch is still being processed; drop this frame
      }
      std_msgs::msg::Header header = msg->header;
      if (header.stamp.sec == 0 && header.stamp.nanosec == 0) {
        header.stamp = now();
      }
      if (push_roi_patch(frame, roi, header, true)) {
        return;
      }
      std::lock_guard<std::mutex> lock(tracking_mutex_);
      tracked_roi_valid_ = false;
      tracking_in_flight_ = false;
    }
  }

  // Clone - the underlying ROS message buffer is freed once on_image
  // returns, but on_yolox_result will need to crop from this frame later.
  cv::Mat snapshot = frame.clone();

  rcar_model::ModelInput input;
  input.image = snapshot;  // shallow ref shared with the tag below
  input.roi = cv::Rect(0, 0, input.image.cols, input.image.rows);

  YoloxTag tag;
  tag.source_image = std::move(snapshot);
  tag.header = msg->header;

  yolox_frame_source_->push(std::move(input), std::move(tag));
}

bool YoloxMediapipeCascade::push_roi_patch(
  const cv::Mat & frame, const HandRoi & roi, const std_msgs::msg::Header & header, bool tracked)
{
  if (roi.side < kMinRoiSide || frame.empty()) {
    return false;
  }
  const cv::Matx23f image_to_patch = roi_to_patch_transform(roi);

  rcar_model::ModelInput in;
  cv::warpAffine(
    frame, in.image, image_to_patch, cv::Size(kLandmarkPatchSize, kLandmarkPatchSize),
    cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  if (in.image.empty()) {
    return false;
  }
  in.roi = cv::Rect(0, 0, in.image.cols, in.image.rows);

  MediapipeTag tag;
  tag.header = header;
  tag.rotated = true;
  tag.tracked = tracked;
  tag.frame_size = frame.size();
  cv::invertAffineTransform(image_to_patch, tag.patch_to_image);
  mediapipe_frame_source_->push(std::move(in), std::move(tag));
  return true;
}

geometry_msgs::msg::PoseArray YoloxMediapipeCascade::to_bbox_pose_array(
  const std::vector<rcar_yolox::YOLOXDetection> & dets, const std_msgs::msg::Header & header) const
{
  geometry_msgs::msg::PoseArray out;
  out.header = header;
  out.poses.reserve(dets.size() * 8);
  for (const auto & d : dets) {
    renesas_model_utils::UtilsROS::encode_bounding_box_to_poses(
      out, d.bbox, d.class_name, d.class_id, d.confidence);
  }
  return out;
}

void YoloxMediapipeCascade::on_yolox_result(std::unique_ptr<rcar_model::ModelResult> r)
{
  auto * yolox = dynamic_cast<rcar_yolox::YOLOXDetectionResult *>(r.get());
  if (!yolox) return;

  // Recover the *exact* image YOLOX consumed via next(). Falls through
  // to false on warmup paths that bypass the FrameSource; in that case
  // we emit timing only and skip bbox/crop publishing because the
  // detections are not anchored to a real ROS-frame.
  YoloxTag tag;
  const bool have_tag = yolox_frame_source_->consume_in_flight_tag(&tag);

  auto stat = renesas_model_utils::UtilsROS::encode_inference_timing_diagnostic(
    "rcar_yolox", yolox->preprocess_ms, yolox->inference_ms, yolox->postprocess_ms);
  if (stat) timing_pub_yolox_->publish(*stat);

  if (!have_tag || tag.source_image.empty()) return;

  std_msgs::msg::Header header = tag.header;
  if (header.stamp.sec == 0 && header.stamp.nanosec == 0) {
    header.stamp = now();
  }

  // A detection that was still in flight when tracking took over is out of date.
  if (roi_tracking_enabled_) {
    std::lock_guard<std::mutex> lock(tracking_mutex_);
    if (tracked_roi_valid_) {
      return;
    }
  }

  std::vector<rcar_yolox::YOLOXDetection> valid;
  valid.reserve(yolox->detections.size());
  for (const auto & d : yolox->detections)
    if (d.is_valid) valid.push_back(d);
  if (!valid.empty())
    bbox_pub_->publish(to_bbox_pose_array(valid, header));
  else
    prev_landmarks_.clear();  // hand lost - drop the smoothing anchor

  // Crop bboxes from the *same* frame YOLOX inferred on so the MediaPipe
  // lane sees pixels that are spatially consistent with the YOLOX bbox.
  const cv::Mat & frame_snap = tag.source_image;
  const cv::Rect frame_rect{0, 0, frame_snap.cols, frame_snap.rows};

  if (roi_tracking_enabled_) {
    // Follow a single hand: the largest detection. YOLOX does not say which way the hand
    // points, so one crop orientation is tried per detection until the landmark model
    // recognises the hand; tracking then keeps the crop aligned.
    const auto largest = std::max_element(
      valid.begin(), valid.end(),
      [](const rcar_yolox::YOLOXDetection & a, const rcar_yolox::YOLOXDetection & b) {
        return a.bbox.area() < b.bbox.area();
      });
    if (largest == valid.end()) {
      return;
    }
    const cv::Rect bbox = largest->bbox & frame_rect;
    if (bbox.width < 8 || bbox.height < 8) {
      return;
    }
    const cv::Point2f acquisition_up[] = {
      {0.0f, -1.0f}, {1.0f, 0.0f}, {-1.0f, 0.0f}, {0.0f, 1.0f}};
    HandRoi roi;
    roi.center = cv::Point2f(
      static_cast<float>(bbox.x) + static_cast<float>(bbox.width) / 2.0f,
      static_cast<float>(bbox.y) + static_cast<float>(bbox.height) / 2.0f);
    // A box of a hand close to the camera is already loose, so the square is capped at the
    // image's shorter side.
    roi.side = std::min(
      static_cast<float>(std::max(bbox.width, bbox.height) * bbox_expansion_scale_),
      static_cast<float>(std::min(frame_snap.cols, frame_snap.rows)));
    {
      std::lock_guard<std::mutex> lock(tracking_mutex_);
      roi.up = acquisition_up[acquisition_attempt_ % 4];
    }
    push_roi_patch(frame_snap, roi, header, false);
    return;
  }

  // Only the largest hand goes to the landmark lane. The landmarks are smoothed and published
  // as a single stream, so feeding every detection blended the hands into each other.
  const auto largest = std::max_element(
    valid.begin(), valid.end(),
    [](const rcar_yolox::YOLOXDetection & a, const rcar_yolox::YOLOXDetection & b) {
      return a.bbox.area() < b.bbox.area();
    });
  if (largest == valid.end()) return;

  const cv::Rect bbox = largest->bbox & frame_rect;  // clamp to image bounds
  if (bbox.width < 8 || bbox.height < 8) return;

  rcar_model::ModelInput in;
  in.image = frame_snap(bbox).clone();  // own across queue boundary
  in.roi = cv::Rect(0, 0, in.image.cols, in.image.rows);

  // Tag travels with the crop through the lane queue, so a drop-oldest
  // discard cannot leave bbox/header behind to mispair with a later crop.
  MediapipeTag mp_tag;
  mp_tag.source_bbox = bbox;
  mp_tag.header = header;
  mediapipe_frame_source_->push(std::move(in), std::move(mp_tag));
}

void YoloxMediapipeCascade::on_mediapipe_result(std::unique_ptr<rcar_model::ModelResult> r)
{
  auto * kp = dynamic_cast<rcar_model::KeyPointResult *>(r.get());
  if (!kp) return;

  // Recover the bbox/header for the *same* crop the worker just consumed
  // via next(). Tag-in-source guarantees pairing across drop-oldest.
  MediapipeTag mp_tag;
  const bool have_tag = mediapipe_frame_source_->consume_in_flight_tag(&mp_tag);

  auto stat = renesas_model_utils::UtilsROS::encode_inference_timing_diagnostic(
    "rcar_mediapipe", kp->preprocess_ms, kp->inference_ms, kp->postprocess_ms);
  if (stat) timing_pub_mediapipe_->publish(*stat);

  // Warmup pass (configured `warmup: true` in exec_config) fires once at
  // startup with no in-flight tag. Skip silently - the lane catches up
  // with subsequent real bboxes.
  if (!have_tag) return;

  if (kp->keypoints.empty()) {
    prev_landmarks_.clear();  // presence below threshold - reset smoothing
    if (roi_tracking_enabled_) {
      std::lock_guard<std::mutex> lock(tracking_mutex_);
      if (mp_tag.tracked) {
        // Lost the hand: YOLOX takes over again from the next frame.
        tracked_roi_valid_ = false;
        tracking_in_flight_ = false;
      } else if (mp_tag.rotated) {
        ++acquisition_attempt_;  // not recognised in this orientation; try the next one
      }
    }
    return;
  }

  // Lift keypoints into source-frame space first, then EMA-blend with the
  // previous frame's smoothed values. Smoothing post-offset filters both
  // keypoint jitter and bbox jitter together, which is what a viewer sees.
  std::vector<rcar_model::KeyPoint> cur;
  cur.reserve(kp->keypoints.size());
  for (const auto & k : kp->keypoints) {
    rcar_model::KeyPoint sk = k;
    if (mp_tag.rotated) {
      const auto & m = mp_tag.patch_to_image;
      sk.x = m(0, 0) * k.x + m(0, 1) * k.y + m(0, 2);
      sk.y = m(1, 0) * k.x + m(1, 1) * k.y + m(1, 2);
    } else {
      sk.x = k.x + static_cast<float>(mp_tag.source_bbox.x);
      sk.y = k.y + static_cast<float>(mp_tag.source_bbox.y);
    }
    cur.push_back(sk);
  }

  if (roi_tracking_enabled_) {
    // Follow the hand into the next frame from its raw (unsmoothed) landmarks.
    {
      std::lock_guard<std::mutex> lock(tracking_mutex_);
      tracked_roi_valid_ = roi_from_landmarks(cur, mp_tag.frame_size, tracked_roi_);
      if (mp_tag.tracked) {
        tracking_in_flight_ = false;
      }
      if (tracked_roi_valid_) {
        acquisition_attempt_ = 0;
      }
    }
    // YOLOX is idle while tracking, so the published box comes from the landmarks instead.
    if (mp_tag.tracked) {
      std::vector<cv::Point2f> points;
      points.reserve(cur.size());
      for (const auto & k : cur) {
        points.emplace_back(k.x, k.y);
      }
      geometry_msgs::msg::PoseArray bbox_msg;
      bbox_msg.header = mp_tag.header;
      renesas_model_utils::UtilsROS::encode_bounding_box_to_poses(
        bbox_msg, cv::boundingRect(points) & cv::Rect(cv::Point(0, 0), mp_tag.frame_size),
        yolox_class_, 0, cur.front().confidence);
      bbox_pub_->publish(bbox_msg);
    }
  }

  // The largest hand can change from one frame to the next. When the wrist lands further away
  // than the size of its own box, it is another hand: start over instead of blending the two.
  if (!mp_tag.rotated && prev_landmarks_.size() == cur.size() && !cur.empty()) {
    const float dx = cur.front().x - prev_landmarks_.front().x;
    const float dy = cur.front().y - prev_landmarks_.front().y;
    const float limit = static_cast<float>(
      std::max(mp_tag.source_bbox.width, mp_tag.source_bbox.height));
    if (dx * dx + dy * dy > limit * limit) {
      prev_landmarks_.clear();
    }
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
  msg.header = mp_tag.header;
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
  auto node = std::make_shared<rcar_pose_estimation::YoloxMediapipeCascade>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
