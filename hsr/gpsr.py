#!/usr/bin/env python3

import math
import random
import signal
import sys
import time
import traceback
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from os import environ
from threading import Thread
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import urlparse

import cv2
import dynamic_reconfigure.client as reconf_client
import numpy as np
import ros_numpy

# ROS
import rospy
import smach
import smach_ros
import tf2_ros
import tf_conversions
from crispasr_msgs.msg import ConfirmationResult, SpeechResult
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
)
from langchain_core.prompts import SystemMessagePromptTemplate
from langchain_core.tools import tool as llmtool
from langchain_openai import ChatOpenAI
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String, Time
from std_srvs.srv import Trigger


# rospy.init_node() replaces the SIGINT handler with one that only sets the
# shutdown flag, so Ctrl+C never raises KeyboardInterrupt and broad
# `except Exception` blocks swallow the resulting ROSInterruptException.
# Re-install a handler that shuts rospy down AND raises KeyboardInterrupt
# (a BaseException, which `except Exception` cannot swallow).
def _sigint_handler(signum, frame):
    print("\nCtrl+C interrupt backtrace:", file=sys.stderr)
    traceback.print_stack(frame, file=sys.stderr)
    rospy.signal_shutdown("Ctrl+C")
    raise KeyboardInterrupt


if __name__ == "__main__":
    rospy.init_node("gpsr")
    signal.signal(signal.SIGINT, _sigint_handler)

# HSRB
import hsrb_interface
from common.follow_person import FollowPerson
from common.robot_info import RobotInfo
from common.utils import get_hsr_number, set_initial_pose
from common.wait_door_open import WaitDoorOpen
from common.wait_hand_pushed import (
    calc_threshold_for_tap,
    wait_hand_pushed,
)
from common.wrist_wrench import WristWrench
from erasers_manipulation.put_objects_state import PutObjectsState
from erasers_vision.detect_space_state import DetectSpaceOnPlaneState
from erasers_vision.modules import FunctionParams
from erasers_vision.modules.vlm import (
    OBJECT_LABEL_EXAMPLES,
    BBox2D,
    ask_image_with_vlm,
    detect_objects_with_vlm,
)
from erasers_vision.object_tf import DetectSpaceOnPlaneTF, GraspObjectTF
from gpsr_helpers import (
    classify_pointing_direction,
    expand_bbox,
    merge_person_observations_by_position,
    normalize_condition,
    play_hsr_sound_async,
    select_trash_drop_camera_point,
    suppress_nearby_points,
)
from hsrb_interface import geometry as geo
from human_position import DetectPerson
from rtmo_ros.skeleton import KEYPOINT_NAME2ID, skeleton_to_bbox, which_hand_raising
from rtmo_ros.space import calc_location_from_skeleton, calc_rel_location_from_skeleton
from takeshi_tools.nav_tool_lib import nav_module

# eR@sers
from common import action_robot, speech
from devit_ros.srv import (
    Detection,
    DetectionRequest,
    GettingAllLabels,
    GettingAllLabelsRequest,
    LoadingModel,
    LoadingModelRequest,
    UnloadingModel,
    UnloadingModelRequest,
)
from rtmo_ros.srv import (
    DetectionHandsRaising,
    DetectionHandsRaisingRequest,
    PoseEstimation,
    PoseEstimationRequest,
)

IS_ENHANCED_GPSR = False
# Startup default only. The active language switches at runtime via
# set_language(): automatically when AUTO_SWITCH_LANGUAGE is on and the human
# speaks the other language, or explicitly through the switch_language tool.
SPEAKING_JAPANESE = True
AUTO_SWITCH_LANGUAGE = True
# How many commands to ask per round. Overridable at any time with
# `rosparam set /gpsr/num_commands <n>` (read again before each round).
NUM_COMMANDS = 1
GRASPING_THRESHOLD = -0.868
HAND_TAPPED_THRESHOLD = 12
CRISPASR_RESULT_TOPIC = "/speech_result"
CRISPASR_CONFIRMATION_TOPIC = "/confirmation_result"
CRISPASR_RESULT_TIMEOUT_SEC = 999.0
CRISPASR_CLEAR_BUFFER_SERVICE = "/crispasr_node/clear_buffer"
CRISPASR_LANGUAGE_PARAM = "/crispasr_node/language"

# The crispasr_ros pipeline (crispasr_node + SSH microphone_node) is NOT started
# here. It runs continuously OUTSIDE this container, launched on the host by the
# wezterm "crispasr" pane (`pixi run -e ros1 launch-hsr-ssh-asr`), because its pixi
# env and colcon install carry host-absolute paths that only resolve on the host.
# The container shares the robot's ROS master (network_mode: host), so this script
# only subscribes to the results published on CRISPASR_RESULT_TOPIC and
# CRISPASR_CONFIRMATION_TOPIC.

POINTCLOUD_TOPIC_NAME = "/xtion/depth_registered/points"

# parameters for manipulation
HSR_IP = urlparse(environ["ROS_MASTER_URI"]).netloc.split(":")[0]
HSR_NUM = HSR_IP.split(".")[-1]

ROBOT_CAMERA_HEIGHT = 0.8
HEIGHT_DIFF_OFFSET = 0.2

# area that check person inside below area
AREAS = {
    "living_room": (1.09, -2.7, 4.79, 2.34),  # minx miny maxx maxy
    "kitchen": (5.43, -2.58, 9.19, 2.74),  # minx miny maxx maxy
    "bedroom": (5.02, 2.64, 8.86, 6.35),  # minx miny maxx maxy
    "laundry_room": (0.67, 2.34, 4.41, 6.01),  # minx miny maxx maxy
}

# locations for debugging
LOCATIONS = {
    "location_of_master": (
        -2.212955931994104, -0.8877537004082385, 0.0, 1.0034830714051128,
    ),  # instruction point
    # living
    "living_room/living_room_center": (4.31, -2.76, 0.0, 2.33),
    "living_room/table": (0.34, -0.05, 0.7046410314204359, -1.57),
    "living_room/sofa": (3.18, -1.28, 0.39715587119863704, 1.53),
    # kitchen
    "kitchen/kitchen_center": (-2.69, -0.12, 0.0, -1.43),
    "kitchen/cabinet": (-2.19, -3.22, 0.78, -1.38),
    "kitchen/dishwasher": (-2.01, -1.44, 0.85, 0.0),
    "kitchen/dining_table": (-2.3986424192175786, -2.6836079923659457, 0.40, -3.065432263815867,),
}


last_goal_location_name = ""

# load_devit_model = rospy.ServiceProxy("/devit_ros/load_model", LoadingModel)
# unload_devit_model = rospy.ServiceProxy("/devit_ros/unload_model", UnloadingModel)
# detect_objects = rospy.ServiceProxy("/devit_ros/detect", Detection)
# get_all_labels = rospy.ServiceProxy("/devit_ros/get_all_labels", GettingAllLabels)

# OBJECTS = get_all_labels(GettingAllLabelsRequest()).labels
OBJECTS = OBJECT_LABEL_EXAMPLES

detect_hands_raising = rospy.ServiceProxy(
    "/rtmo_ros/detect_hands_raising", DetectionHandsRaising
)
estimate_pose = rospy.ServiceProxy("/rtmo_ros/estimate_pose", PoseEstimation)

reconf_laser_obstacle_enable = reconf_client.Client("/tmc_map_merger/inputs/base_scan")
reconf_depth_obstacle_enable = reconf_client.Client(
    "/tmc_map_merger/inputs/head_rgbd_sensor"
)


def init_robot():
    global \
        robot, \
        whole_body, \
        omni_base, \
        gripper, \
        collision, \
        tf_buffer, \
        a_robot, \
        tts, \
        cv_bridge, \
        GRASPING_THRESHOLD, \
        HAND_TAPPED_THRESHOLD

    rospy.loginfo("Initializing robot...")

    robot = hsrb_interface.Robot()
    whole_body = robot.get("whole_body")
    omni_base = nav_module("hsr")
    gripper = robot.get("gripper")
    collision = robot.get("global_collision_world")
    tf_buffer = robot._get_tf2_buffer()
    a_robot = action_robot.RobotWithAction()
    tts = speech.SingletonDefaultTTS()
    set_language("ja" if SPEAKING_JAPANESE else "en")
    cv_bridge = CvBridge()
    whole_body.move_to_neutral()
    GRASPING_THRESHOLD = calc_grasping_threshold()
    HAND_TAPPED_THRESHOLD = calc_threshold_for_tap()[0]

    # hsrb_interface / nav_module may re-register the SIGINT handler during
    # init, so make sure ours stays active.
    signal.signal(signal.SIGINT, _sigint_handler)


def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return {1: "first", 2: "second", 3: "third"}.get(n, f"{n}{suffix}")


def contains_japanese(text: str) -> bool:
    return any(
        "\u3040" <= ch <= "\u30ff"  # Hiragana / Katakana
        or "\u4e00" <= ch <= "\u9fff"  # Kanji
        or "\uff66" <= ch <= "\uff9f"  # Halfwidth Katakana
        for ch in text
    )


def set_language(language: Literal["en", "ja"]) -> None:
    """Switch the speaking and listening language immediately.

    The CrispASR language param is pinned to the active language (auto-detect
    mistranscribes Japanese speech as English text). crispasr_node re-reads
    the param on every utterance, so the switch needs no ASR restart.
    """
    global SPEAKING_JAPANESE

    SPEAKING_JAPANESE = language == "ja"
    if SPEAKING_JAPANESE:
        tts.set_japanese()
    else:
        tts.set_english()

    try:
        rospy.set_param(CRISPASR_LANGUAGE_PARAM, language)
    except Exception as e:
        rospy.logwarn(f"Failed to set ASR language param: {e}")

    rospy.loginfo(
        f"Speaking language: {'Japanese' if SPEAKING_JAPANESE else 'English'}"
    )


def _robust_hand_joint_position(hand_joints) -> Optional[float]:
    samples = np.asarray(hand_joints, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return None

    if samples.size >= 5:
        lower, upper = np.percentile(samples, [5, 95])
        trimmed = samples[(lower <= samples) & (samples <= upper)]
        if trimmed.size > 0:
            samples = trimmed

    return float(np.median(samples))


def _calc_robust_grasping_threshold(
    hand_joints, fallback_threshold: float, margin: float = 0.03
) -> float:
    position = _robust_hand_joint_position(hand_joints)
    if position is None:
        return float(fallback_threshold)

    return position - margin


def _is_grasping_from_hand_joints(hand_joints, threshold: float) -> bool:
    position = _robust_hand_joint_position(hand_joints)
    if position is None:
        return False

    return threshold < position


def calc_grasping_threshold(dur_s=1.5, rate=30) -> float:
    global robot, gripper

    gripper.apply_force(1.0)

    rospy.sleep(0.5)

    n = int(dur_s * rate)
    hand_joints = [0.0] * n
    for i in range(n):
        hand_joints[i] = robot.get("whole_body").joint_positions["hand_motor_joint"]
        rospy.sleep(1.0 / rate)

    x = _calc_robust_grasping_threshold(
        hand_joints, fallback_threshold=GRASPING_THRESHOLD
    )
    rospy.loginfo(f"Grasping threshold: {x}")

    return x


def is_point_in_area(
    area: Tuple[float, float, float, float], point: Tuple[float, float]
) -> bool:
    x1, y1, x2, y2 = area
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2


def calc_rel_location(
    xy: Tuple[int, int],
    point_cloud: PointCloud2,
    tf_buffer,
) -> Point:
    point_cloud_numpified = ros_numpy.numpify(point_cloud)

    camera_pose = point_cloud_numpified[int(xy[1]), int(xy[0])]

    pose = PoseStamped()
    pose.header = point_cloud.header
    pose.header.stamp = rospy.Time.now()
    pose.pose.position.x = camera_pose[0]
    pose.pose.position.y = camera_pose[1]
    pose.pose.position.z = camera_pose[2]

    pose = tf_buffer.transform(pose, "base_link", rospy.Duration(1))

    return Point(x=pose.pose.position.x, y=pose.pose.position.y, z=pose.pose.position.z)


def calc_map_location(
    xy: Tuple[int, int],
    point_cloud: PointCloud2,
    tf_buffer,
) -> Point:
    point_cloud_numpified = ros_numpy.numpify(point_cloud)
    image_height, image_width = point_cloud_numpified.shape[:2]
    x = int(max(0, min(image_width - 1, xy[0])))
    y = int(max(0, min(image_height - 1, xy[1])))

    camera_pose = point_cloud_numpified[y, x]
    if not all(math.isfinite(float(camera_pose[i])) for i in range(3)):
        raise ValueError(f"invalid point cloud value at pixel ({x}, {y})")

    pose = PoseStamped()
    pose.header = point_cloud.header
    pose.header.stamp = rospy.Time.now()
    pose.pose.position.x = camera_pose[0]
    pose.pose.position.y = camera_pose[1]
    pose.pose.position.z = camera_pose[2]

    pose = tf_buffer.transform(pose, "map", rospy.Duration(1))

    return Point(x=pose.pose.position.x, y=pose.pose.position.y, z=pose.pose.position.z)


def calc_map_location_from_camera_point(
    camera_point: Tuple[float, float, float],
    point_cloud: PointCloud2,
    tf_buffer,
) -> Point:
    pose = PoseStamped()
    pose.header = point_cloud.header
    pose.header.stamp = rospy.Time.now()
    pose.pose.position.x = camera_point[0]
    pose.pose.position.y = camera_point[1]
    pose.pose.position.z = camera_point[2]

    pose = tf_buffer.transform(pose, "map", rospy.Duration(1))

    return Point(x=pose.pose.position.x, y=pose.pose.position.y, z=pose.pose.position.z)


def make_default_state_machine(outcomes) -> smach.StateMachine:
    global robot

    sm = smach.StateMachine(outcomes=outcomes)
    sm.userdata.fun_params = FunctionParams()
    sm.userdata.robot_info = RobotInfo()
    sm.userdata.start_time = time.time()
    sm.userdata.stop_time = 300
    sm.userdata.hsr = HSR_NUM
    return sm


def calc_manipulation_params(surface_height: float) -> dict:
    global ROBOT_CAMERA_HEIGHT, HEIGHT_DIFF_OFFSET

    return dict(
        height_diff=max(
            0, min(0.69, surface_height - ROBOT_CAMERA_HEIGHT + HEIGHT_DIFF_OFFSET)
        ),
        height_min=surface_height,
        height_max=surface_height + 0.4,
        tilt=0.0,
        smooth_view=True,
        back=True,
        auto_tilt=True,
    )


def should_moving(new_goal_location_name: str) -> bool:
    global omni_base, LOCATIONS

    DISTANCE_THRESH = 0.2  # [m]
    ROTATE_THRESH = 0.3  # [rad]

    x_s, y_s, z_s = omni_base.pose()
    x_g, y_g, _, z_g = LOCATIONS[new_goal_location_name]

    d = math.sqrt((x_g - x_s) ** 2 + (y_g - y_s) ** 2)
    if DISTANCE_THRESH < d:
        return True

    if ROTATE_THRESH < abs(z_g - z_s):
        return True

    return False


def get_robot_pose() -> Optional[Tuple[float, float, float]]:
    global omni_base

    try:
        x, y, yaw = omni_base.pose()
        return float(x), float(y), float(yaw)
    except Exception as e:
        rospy.logwarn(f"Failed to get robot pose: {e}")
        return None


def get_room_name_at(x: float, y: float) -> str:
    for room_name, area in AREAS.items():
        if is_point_in_area(area, (x, y)):
            return room_name
    return "unknown"


def filter_people_in_current_room(observations):
    robot_pose = get_robot_pose()
    if robot_pose is None:
        return observations

    room_name = get_room_name_at(robot_pose[0], robot_pose[1])
    area = AREAS.get(room_name)
    if area is None:
        return observations

    return [
        obs
        for obs in observations
        if is_point_in_area(area, (obs["location"].x, obs["location"].y))
    ]


def get_nearest_defined_locations(
    x: float,
    y: float,
    limit: int = 3,
) -> List[Tuple[str, float]]:
    distances = [
        (location_name, math.sqrt((loc[0] - x) ** 2 + (loc[1] - y) ** 2))
        for location_name, loc in LOCATIONS.items()
    ]
    return sorted(distances, key=lambda item: item[1])[:limit]


def format_runtime_context_for_llm(
    turn_index: int,
    task_started_at: float,
    last_tool_execution: Optional[Dict[str, Any]],
) -> str:
    global last_goal_location_name

    lines = [
        "Runtime context for this turn:",
        f"- turn_index: {turn_index}",
        f"- task_elapsed_sec: {time.monotonic() - task_started_at:.1f}",
        f"- speaking_language: {'Japanese' if SPEAKING_JAPANESE else 'English'}",
    ]

    pose = get_robot_pose()
    if pose is None:
        lines.append("- robot_pose: unavailable")
        lines.append("- current_room: unknown")
        lines.append("- nearest_defined_locations: unknown")
    else:
        x, y, yaw = pose
        room_name = get_room_name_at(x, y)
        nearest_locations = get_nearest_defined_locations(x, y)
        nearest_text = ", ".join(
            f"{name} ({distance_m:.2f} m)" for name, distance_m in nearest_locations
        )
        lines.append(f"- robot_pose_map: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad")
        lines.append(f"- current_room: {room_name}")
        lines.append(f"- nearest_defined_locations: {nearest_text}")

    if last_goal_location_name:
        lines.append(f"- last_navigation_goal: {last_goal_location_name}")
    else:
        lines.append("- last_navigation_goal: none")

    if last_tool_execution is None:
        lines.append("- previous_tool: none")
    else:
        lines.append(
            "- previous_tool: "
            f"{last_tool_execution['name']} -> {last_tool_execution['result']} "
            f"in {last_tool_execution['duration_sec']:.2f} sec"
        )

    lines.append(
        "- reminder: use the current room, nearest location, and previous tool duration "
        "to avoid unnecessary movement and repeated slow or failing actions."
    )
    return "\n".join(lines)


def display_to_head(text: str, duration_sec=1.0, background=True, rate=30):
    TOPIC_NAME = "/talking_sentence"

    def f():
        pub = rospy.Publisher(TOPIC_NAME, String, queue_size=10)
        for _ in range(int(duration_sec * rate)):
            pub.publish(String(data=text))
            rospy.sleep(1.0 / rate)

    if background:
        Thread(target=f).start()
    else:
        f()


def is_grasping_object(dur_s=0.5, rate=30, close_before_check=True) -> bool:
    global whole_body, GRASPING_THRESHOLD

    if close_before_check:
        gripper.apply_force(1.0)
        rospy.sleep(0.5)
        gripper.apply_force(1.0)

    n = int(dur_s * rate)
    hand_joints = [0.0] * n
    for i in range(n):
        hand_joints[i] = whole_body.joint_positions["hand_motor_joint"]
        rospy.sleep(1.0 / rate)

    return _is_grasping_from_hand_joints(hand_joints, GRASPING_THRESHOLD)


def robot_view_to_message_for_llm(
    description: str = "This is robot's view.",
    provider: str = "Robot",
    camera_topic_name: str = "/hsrb/head_rgbd_sensor/rgb/image_raw",
) -> HumanMessage:
    rosimg = rospy.wait_for_message(camera_topic_name, Image)
    img = cv_bridge.imgmsg_to_cv2(rosimg, "bgr8")

    jpg = cv2.imencode(
        ".jpg",
        img,
        (cv2.IMWRITE_JPEG_QUALITY, 80),
    )[1]

    b64 = b64encode(jpg).decode("utf-8")

    return HumanMessage(
        content=[
            {"type": "text", "text": description},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            },
        ],
        name=provider,
    )


def capture_head_rgb_and_pointcloud():
    img_msg = rospy.wait_for_message(
        "/hsrb/head_rgbd_sensor/rgb/image_rect_color", Image
    )
    pcl_msg = rospy.wait_for_message(POINTCLOUD_TOPIC_NAME, PointCloud2)
    img = cv_bridge.imgmsg_to_cv2(img_msg, "bgr8")
    return img_msg, img, pcl_msg


def capture_xtion_rgb_and_pointcloud():
    img_msg = rospy.wait_for_message("/xtion/rgb/image_rect_color", Image)
    pcl_msg = rospy.wait_for_message(POINTCLOUD_TOPIC_NAME, PointCloud2)
    img = cv_bridge.imgmsg_to_cv2(img_msg, "bgr8")
    return img, pcl_msg


def crop_person_image(img, bbox):
    x1, y1, x2, y2 = expand_bbox(
        bbox,
        margin_px=30,
        image_width=img.shape[1],
        image_height=img.shape[0],
    )
    return img[y1:y2, x1:x2]


def ask_vlm_person_condition(img, bbox, condition: str) -> bool:
    crop = crop_person_image(img, bbox)
    prompt = (
        "Answer only JSON. "
        f"Does the person in this image match this condition: {condition}? "
        'Return {"answer": true} or {"answer": false}.'
    )
    text = ask_image_with_vlm(crop, prompt, temperature=0.1)
    return '"answer": true' in text.lower() or '"answer":true' in text.lower()


def describe_person_crop_with_vlm(img, bbox, requested_info: str) -> str:
    crop = crop_person_image(img, bbox)
    prompt = (
        "Answer in one short phrase. "
        f"Describe the person's {requested_info}. "
        "If it is not visible, answer unknown."
    )
    return ask_image_with_vlm(crop, prompt, temperature=0.1).strip()


def _scan_visible_people_from_capture(
    img_msg,
    img,
    pcl,
    confidence_threshold: float = 0.5,
):
    skeletons = estimate_pose(PoseEstimationRequest(image=img_msg)).skeletons
    observations = []
    for skeleton in skeletons:
        if skeleton.scores[KEYPOINT_NAME2ID["neck"]] < confidence_threshold:
            continue
        try:
            loc = calc_location_from_skeleton(skeleton, pcl, tf_buffer)
            bbox = tuple(int(v) for v in skeleton_to_bbox(skeleton)[:4])
            observations.append(
                {
                    "skeleton": skeleton,
                    "location": loc,
                    "bbox": bbox,
                    "image": img.copy(),
                }
            )
        except Exception as e:
            rospy.logwarn(f"Failed to locate skeleton: {e}")
    return filter_people_in_current_room(observations)


def scan_visible_people(confidence_threshold: float = 0.5):
    img_msg, img, pcl = capture_head_rgb_and_pointcloud()
    return _scan_visible_people_from_capture(img_msg, img, pcl, confidence_threshold)


def person_matches_condition(observation, human_condition: str) -> bool:
    condition = normalize_condition(human_condition)
    if not condition or condition in {"person", "people", "any"}:
        return True

    skeleton = observation["skeleton"]
    img = observation["image"]
    bbox = observation["bbox"]

    if "raising" in condition and "left" in condition:
        return which_hand_raising(skeleton) in {"left", "both"}
    if "raising" in condition and "right" in condition:
        return which_hand_raising(skeleton) in {"right", "both"}

    if "pointing" in condition:
        for elbow_name, wrist_name in [
            ("left_elbow", "left_wrist"),
            ("right_elbow", "right_wrist"),
        ]:
            elbow = skeleton.keypoints[KEYPOINT_NAME2ID[elbow_name]]
            wrist = skeleton.keypoints[KEYPOINT_NAME2ID[wrist_name]]
            observed = classify_pointing_direction(
                (elbow.x, elbow.y), (wrist.x, wrist.y)
            )
            if observed is not None and observed in condition:
                return True
        return ask_vlm_person_condition(img, bbox, condition)

    return ask_vlm_person_condition(img, bbox, condition)


def is_near_location(location_name: str, radius_m: float = 1.5) -> bool:
    pose = get_robot_pose()
    if pose is None:
        return False
    x, y, _ = pose
    lx, ly, _, _ = LOCATIONS[location_name]
    return math.hypot(x - lx, y - ly) <= radius_m


def scan_people_around_current_pose(
    stop_on_first_match: bool = False,
    person_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
):
    whole_body.move_to_go()
    observations = []
    scan_futures = []

    def collect_finished_scans(wait_for_all: bool = False):
        for future in list(scan_futures):
            if not wait_for_all and not future.done():
                continue
            scan_futures.remove(future)
            try:
                observations.extend(future.result())
            except Exception as e:
                rospy.logwarn(f"Failed during people image processing: {e}")

        merged_observations = merge_person_observations_by_position(
            observations, max_distance_m=0.8
        )
        if stop_on_first_match and any(
            person_filter(obs) if person_filter is not None else True
            for obs in merged_observations
        ):
            return merged_observations
        return None

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        for head_pan in [
            math.pi / 2.0,
            math.pi / 4.0,
            0.0,
            -math.pi / 4.0,
            -math.pi / 2.0,
            -3.0 * math.pi / 4.0,
            -math.pi,
        ]:
            try:
                whole_body.move_to_joint_positions(
                    {
                        "head_pan_joint": head_pan,
                        "head_tilt_joint": 0.20,
                    }
                )
                img_msg, img, pcl = capture_head_rgb_and_pointcloud()
                scan_futures.append(
                    executor.submit(
                        _scan_visible_people_from_capture,
                        img_msg,
                        img,
                        pcl,
                    )
                )
            except Exception as e:
                rospy.logwarn(f"Failed during people head scan: {e}")

            matched_observations = collect_finished_scans()
            if matched_observations is not None:
                return matched_observations

        while scan_futures:
            matched_observations = collect_finished_scans(wait_for_all=True)
            if matched_observations is not None:
                return matched_observations

        return merge_person_observations_by_position(observations, max_distance_m=0.8)
    finally:
        for future in scan_futures:
            future.cancel()
        executor.shutdown(wait=True)


def choose_trash_location(trash_location_name: str = ""):
    if trash_location_name:
        return trash_location_name if trash_location_name in LOCATIONS else None
    trash_locations = [
        name
        for name in LOCATIONS
        if "trash" in name or "trash_bin" in name or "trashcan" in name
    ]
    if not trash_locations:
        return None
    pose = get_robot_pose()
    if pose is None:
        return trash_locations[0]
    x, y, _ = pose
    return min(
        trash_locations,
        key=lambda name: (LOCATIONS[name][0] - x) ** 2 + (LOCATIONS[name][1] - y) ** 2,
    )


def bbox_center_xyxy(bbox) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox.xyxy
    return (x1 + x2) // 2, (y1 + y2) // 2


def locate_trash_bin_pose(trash_location_name: str) -> Optional[Point]:
    try:
        whole_body.move_to_go()
        whole_body.gaze_point(
            point=geo.Vector3(x=1.0, y=0.0, z=0.3),
            ref_frame_id="base_link",
        )
        img, pcl = capture_xtion_rgb_and_pointcloud()
        bboxes = detect_objects_with_vlm(
            img,
            target_labels=[
                "trash bin",
                "trash can",
                "garbage bin",
                "waste bin",
                "dustbin",
            ],
            temperature=0.1,
        )
        if not bboxes:
            rospy.logwarn(f"No trash bin detected near {trash_location_name}")
            return None

        image_center_x = img.shape[1] / 2.0
        target_bbox = min(
            bboxes,
            key=lambda bbox: abs(bbox_center_xyxy(bbox)[0] - image_center_x),
        )
        point_cloud = ros_numpy.numpify(pcl)
        camera_point = select_trash_drop_camera_point(
            point_cloud,
            tuple(target_bbox.xyxy),
            center_band_px=6,
            near_depth_margin_m=0.05,
            forward_offset_m=0.08,
        )
        return calc_map_location_from_camera_point(camera_point, pcl, tf_buffer)
    except Exception as e:
        rospy.logwarn(f"Failed to locate trash bin dynamically: {e}")
        return None


@llmtool
def find_person(
    location_name: str = "",
    human_condition: str = "",
    stop_on_first_match: bool = True,
) -> Union[str, Literal["not found", "failure", "invalid_args"]]:
    """Find a visible person matching a condition such as sitting, standing, waving, pointing left, or wearing a color.

    Use the same location name format as existing tools such as go_to and detect_objects_at.
    stop_on_first_match defaults to True for single-person commands so the scan stops as soon as a matching person is found.
    Set to False when the task requires checking the whole current room before selecting a person.
    Returns a short textual description that the LLM can use for the next step.
    """
    if location_name:
        if LOCATIONS.get(location_name, None) is None:
            return "invalid_args"
        if go_to.invoke(location_name) != "success":
            return "failure"
    observations = scan_people_around_current_pose(
        stop_on_first_match=stop_on_first_match,
        person_filter=lambda obs: person_matches_condition(obs, human_condition),
    )
    matches = [
        obs for obs in observations if person_matches_condition(obs, human_condition)
    ]
    if not matches:
        return "not found"
    loc = matches[0]["location"]
    return f"found person at x={loc.x:.2f}, y={loc.y:.2f}"


@llmtool
def approach_person(
    location_name: str = "",
    human_condition: str = "",
    stop_on_first_match: bool = True,
) -> Literal["success", "not found", "failure", "invalid_args"]:
    """Approach a person matching a condition such as sitting, standing, waving, pointing left, or wearing a color.

    stop_on_first_match defaults to True for single-person commands so the scan stops as soon as a matching person is found.
    Set to False when the task requires checking the whole current room before selecting a person.
    """
    if location_name:
        if LOCATIONS.get(location_name, None) is None:
            return "invalid_args"
        if go_to.invoke(location_name) != "success":
            return "failure"
    observations = scan_people_around_current_pose(
        stop_on_first_match=stop_on_first_match,
        person_filter=lambda obs: person_matches_condition(obs, human_condition),
    )
    matches = [
        obs for obs in observations if person_matches_condition(obs, human_condition)
    ]
    if not matches:
        return "not found"
    loc = matches[0]["location"]
    try:
        whole_body.move_to_go()
        reached = False
        for goal_range, timeout in zip((0.8, 1.2, 2.0, 2.5, 3.0), (15, 6, 6, 6, 6)):
            res = omni_base.go_abs(loc.x, loc.y, 0, timeout, "pumas", goal_range)
            if res.is_reached:
                reached = True
                break
        if not reached:
            return "failure"

        robot_pose = get_robot_pose()
        if robot_pose is not None:
            rx, ry, ryaw = robot_pose
            yaw = math.atan2(loc.y - ry, loc.x - rx) - ryaw
            if abs(yaw) > 0.2:
                omni_base.go_rel(0, 0, yaw, 10, "pumas")
        whole_body.gaze_point(
            point=geo.Vector3(x=loc.x, y=loc.y, z=loc.z),
            ref_frame_id="map",
        )
        return "success"
    except Exception as e:
        rospy.logerr(e)
        return "failure"


@llmtool
def follow_person_to(
    destination_location_name: str = "",
    start_location_name: str = "",
    human_condition: str = "",
) -> Literal["success", "failure", "timeout", "not found", "invalid_args"]:
    """Follow a nearby person, optionally starting at a location and stopping when a destination is reached."""
    if start_location_name:
        if LOCATIONS.get(start_location_name, None) is None:
            return "invalid_args"
        if go_to.invoke(start_location_name) != "success":
            return "failure"
    if human_condition:
        approach_result = approach_person.invoke(
            {"location_name": "", "human_condition": human_condition}
        )
        if approach_result != "success":
            return approach_result
    if (
        destination_location_name
        and LOCATIONS.get(destination_location_name, None) is None
    ):
        return "invalid_args"

    sm = smach.StateMachine(outcomes=["success", "failure", "timeout"])
    sm.userdata.recorded_path = None
    with sm:
        smach.StateMachine.add(
            "FOLLOW_PERSON",
            FollowPerson(robot, say_fn=tts.say, move_go=False, record_path=True),
            transitions={
                "success": "success",
                "failure": "failure",
                "timeout": "timeout",
            },
        )
    outcome = sm.execute()
    if outcome != "success":
        return outcome
    if destination_location_name:
        return (
            "success"
            if is_near_location(destination_location_name, radius_m=1.5)
            else "failure"
        )
    return "success"


@llmtool
def guide_person_to(
    destination_location_name: str,
    start_location_name: str = "",
    human_condition: str = "",
) -> Literal["success", "failure", "not found", "invalid_args"]:
    """Guide a person to a destination. Use this when the robot must lead someone, not merely give spoken directions."""
    if LOCATIONS.get(destination_location_name, None) is None:
        return "invalid_args"
    if start_location_name:
        if LOCATIONS.get(start_location_name, None) is None:
            return "invalid_args"
        if go_to.invoke(start_location_name) != "success":
            return "failure"
    if human_condition:
        approach_result = approach_person.invoke(
            {"location_name": "", "human_condition": human_condition}
        )
        if approach_result != "success":
            return approach_result
    say.invoke(
        {
            "message": "ついてきてください。"
            if SPEAKING_JAPANESE
            else "Please follow me.",
            "wait_result": True,
        }
    )
    if go_to.invoke(destination_location_name) != "success":
        return "failure"
    if human_condition:
        destination_matches = [
            obs
            for obs in scan_visible_people()
            if person_matches_condition(obs, human_condition)
        ]
        if not destination_matches:
            say.invoke(
                {
                    "message": "一緒に到着できたか確認できませんでした。"
                    if SPEAKING_JAPANESE
                    else "I cannot confirm that you arrived with me.",
                    "wait_result": True,
                }
            )
            return "failure"
    say.invoke(
        {
            "message": "到着しました。" if SPEAKING_JAPANESE else "We arrived.",
            "wait_result": True,
        }
    )
    return "success"


@llmtool
def count_people(
    location_name: str = "",
    human_condition: str = "",
) -> Union[int, Literal["failure", "invalid_args"]]:
    """Count people visible around the robot or after moving to a location, optionally filtered by pose, gesture, or clothing."""
    if location_name:
        if LOCATIONS.get(location_name, None) is None:
            return "invalid_args"
        if go_to.invoke(location_name) != "success":
            return "failure"
    observations = scan_people_around_current_pose()
    filtered = [
        obs for obs in observations if person_matches_condition(obs, human_condition)
    ]
    points = [(obs["location"].x, obs["location"].y) for obs in filtered]
    return len(suppress_nearby_points(points, min_distance_m=0.8))


@llmtool
def put_in_trash(
    trash_location_name: str = "",
) -> Literal["success", "failure", "invalid_args"]:
    """Drop the currently held object into a trash bin. Use only after the robot is holding an object."""
    target = choose_trash_location(trash_location_name)
    if target is None:
        return "invalid_args"
    if go_to.invoke(target) != "success":
        return "failure"
    trash_pose = locate_trash_bin_pose(target)
    if trash_pose is None:
        return "failure"
    try:
        whole_body.move_to_go()
        robot_pose = get_robot_pose()
        yaw = robot_pose[2] if robot_pose is not None else 0.0
        whole_body.move_end_effector_pose(
            geo.pose(
                x=trash_pose.x,
                y=trash_pose.y,
                z=trash_pose.z + 0.35,
                ei=math.pi,
                ej=0.0,
                ek=yaw,
            ),
            "map",
        )
        gripper.command(1.1, sync=True)
        whole_body.move_to_go()
        return "success"
    except Exception as e:
        rospy.logerr(e)
        return "failure"


@llmtool
def detect_objects_at(
    location_name: str,
) -> Union[Literal["failure", "not found", "invalid args"], List[str]]:
    """Detect objects at the specified location.

    This tool lets you know what objects are on your desk. However, there is a small chance that the detection results may be erroneous.
    This tool is also useful to know the positional relationship between objects. For example, it is effective when you want to grasp an object behind something.

    Args:
        location_name (str): The name of the location to detect objects.

    Returns:
        Union[Literal["failure", "not found", "invalid args"], List[str]]: The list of objects found in the location. If no objects are found, return "not found".
    """
    global robot, OBJECTS

    loc = LOCATIONS.get(location_name, None)
    if loc is None:
        return "invalid args"

    outcome = go_to.invoke(location_name)
    if outcome != "success":
        return "failure"

    x, y, h, z = loc

    whole_body.move_to_go()
    whole_body.gaze_point(
        point=geo.Vector3(x=1.0, y=0.0, z=float(h)), ref_frame_id="base_link"
    )

    try:
        img = rospy.wait_for_message("/hsrb/head_rgbd_sensor/rgb/image_raw", Image)
        img = cv_bridge.imgmsg_to_cv2(img, "bgr8")
    except Exception as e:
        rospy.logerr(e)
        return "failure"

    # try:
    #     dets = detect_objects(
    #         DetectionRequest(
    #             image=img,
    #             top_k=20,
    #             score_threshold=0.65,
    #             local_nms_threshold=0.1,
    #             global_nms_threshold=0.6,
    #         )
    #     ).bounding_boxes
    # except Exception as e:
    #     rospy.logerr(e)
    #     unload_devit_model(UnloadingModelRequest())
    #     return detect_objects_at.invoke(location_name)

    dets = detect_objects_with_vlm(
        img,
    )

    if 0 < len(dets):
        return [
            f"{[det.label for det in dets]}",
            robot_view_to_message_for_llm(),
        ]
    else:
        return ["not found", robot_view_to_message_for_llm()]


@llmtool
def find_and_grasp(
    object_name: Union[str, List[str]],
    location_name: str,
    should_ignore_unknown_objects: bool = True,
) -> Literal["success", "not found", "failure", "invalid_args", "drop"]:
    """Find and grasp the object from front of the robot.

    Args:
        object_name (str | List[str]): The name of the object to find and grasp. If empty, the robot will grasp the nearest any object.
            If multiple objects are specified, the robot will grasp the nearest object among them.
        location_name (str): Name of the location where the desired object is supposed to be located.
        should_ignore_unknown_objects (bool): Whether to grasp a nearby unknown object when the desired object is not found.

    Returns:
        Literal["success", "not found", "failure", "invalid_args", "drop"]: The result of the task.
    """
    global robot, OBJECTS, last_goal_location_name

    if isinstance(object_name, list) and not all(obj in OBJECTS for obj in object_name):
        return "invalid_args"
    elif object_name not in OBJECTS:
        return "invalid_args"

    loc = LOCATIONS.get(location_name, None)
    if loc is None:
        return "invalid_args"

    outcome = go_to.invoke(location_name)
    if outcome != "success":
        return outcome

    x, y, h, z = loc

    shared_params = dict(
        neutral=True,
        **(
            dict(
                find_obj=True,
                only_target=should_ignore_unknown_objects,
            )
            if object_name != ""
            else {}
        ),
        **calc_manipulation_params(h),
    )

    sm = make_default_state_machine(["success", "failure", "not found", "drop"])
    sm.userdata.target_object = object_name
    sm.userdata.hsr = HSR_NUM

    is_shelf = any(x in location_name.lower() for x in ("shelf", "cabinet"))

    with sm:
        if not is_shelf:
            sm.add(
                "Grasping",
                GraspObjectTF(
                    robot,
                    "vlm",
                    top_grasp_offset_y=-0.8,
                    **shared_params,
                ),
                transitions={
                    "success": "success",
                    "timeout": "failure",
                    "failure": "GraspingFromFront",
                    "unknown": "not found",
                },
            )

        sm.add(
            "GraspingFromFront",
            GraspObjectTF(
                robot,
                "vlm",
                front=True,
                **shared_params,
            ),
            transitions={
                "success": "success",
                "timeout": "failure",
                "failure": "failure",
                "unknown": "not found",
            },
        )

    outcome = sm.execute()
    if outcome == "success":
        if is_grasping_object():
            return "success"
        else:
            return "drop"

    return outcome


@llmtool
def put_on(location_name: str) -> Literal["success", "failure", "invalid_args"]:
    """Put the object you're holding on a nearby flat surface.

    Args:
        location_name (str): The name of the location to put the object you're grasping.

    Returns:
        Literal["success", "failure", "invalid_args"]: The result of task.
    """
    global last_goal_location_name, robot

    loc = LOCATIONS.get(location_name, None)
    if loc is None:
        return "invalid_args"

    outcome = go_to.invoke(location_name)
    if outcome != "success":
        return outcome

    x, y, h, z = loc
    is_shelf = "shelf" in location_name

    sm = make_default_state_machine(["success", "failure"])

    if is_shelf:
        sm.userdata.fun_params.edges_bb.orientation = 0.0001
        sm.userdata.fun_params.edges_bb.maxx = 0.40
        sm.userdata.fun_params.edges_bb.miny = h - 0.10
        sm.userdata.fun_params.edges_bb.maxy = h + 0.10
        sm.userdata.fun_params.edges_bb.maxz = 1.50
        sm.userdata.fun_params.edges_bb.in_use = True

        sm.userdata.fun_params.points_bb.maxx = 0.40
        sm.userdata.fun_params.points_bb.miny = h - 0.10
        sm.userdata.fun_params.points_bb.maxy = h + 0.10
        sm.userdata.fun_params.points_bb.maxz = 1.50
        sm.userdata.fun_params.points_bb.in_use = True

        sm.userdata.fun_params.objects_bb.depth_min = 0.30
        sm.userdata.fun_params.objects_bb.depth_max = 1.0
        sm.userdata.fun_params.objects_bb.width = 0.80
        sm.userdata.fun_params.objects_bb.height_min = h
        sm.userdata.fun_params.objects_bb.height_max = h + 0.20
        sm.userdata.fun_params.objects_bb.in_use = True

        sm.userdata.fun_params.space_info.dist2plane = 0.08
        sm.userdata.fun_params.space_info.wside = 0.10
        sm.userdata.fun_params.space_info.dside = 0.12
        sm.userdata.fun_params.space_info.delta_lift = 0.10
        sm.userdata.fun_params.space_info.side = 0
        sm.userdata.fun_params.space_info.in_use = True

    with sm:
        sm.add(
            "Putting",
            DetectSpaceOnPlaneTF(
                robot,
                delta_x=0.5,
                split_front=is_shelf,
                **calc_manipulation_params(h),
            ),
            transitions={
                "success": "success",
                "timeout": "failure",
                "unknown": "failure",
                "failure": "failure",
            },
        )

    return sm.execute()


@llmtool
def give_object_to_human(
    humanized_object_name: str,
) -> Literal["success", "failure", "timeout"]:
    """Give the object you're holding to human.

    This tool attempts to pass an object it is holding to someone nearby.

    Args:
        humanized_object_name (str): The name of the object to be uttered when passing it on to the human.

    Returns:
        Literal["success", "failure", "timeout"]: The result of task.
    """
    global whole_body, gripper, tts

    whole_body.move_to_neutral()

    is_timeout = not wait_for_confirmation(
        f"どうぞ、{humanized_object_name}を受け取ってください。準備ができたら、レディ と言ってください。"
        if SPEAKING_JAPANESE
        else f"Please hold {humanized_object_name} from my hand. Say OK when you are ready for me to open the gripper.",
        timeout_sec=20,
    )
    if is_timeout:
        return "timeout"

    gripper.command(1.1, sync=False)

    say.invoke(
        {
            "message": "ありがとうございます。" if SPEAKING_JAPANESE else "Thank you.",
            "wait_result": False,
        }
    )

    whole_body.move_to_go()

    return "success"


@llmtool
def receive_object_from_human(
    humanized_object_name: str,
) -> Literal["success", "drop", "failure", "timeout"]:
    """Receive an object from the human.

    This tool attempts to receive an object from someone nearby.

    Args:
        humanized_object_name (str): The name of the object to be uttered when receiving it from the human.

    Returns:
        Literal["success", "drop", "failure", "timeout"]: The result of task.
    """
    global whole_body, gripper

    whole_body.move_to_neutral()

    gripper.command(1.2, sync=False)

    is_timeout = not wait_for_confirmation(
        f"僕の手に{humanized_object_name}を置いて、準備ができたら、レディ と言ってください。"
        if SPEAKING_JAPANESE
        else f"Please give me {humanized_object_name}. Say OK when I should close the gripper.",
        timeout_sec=100,
    )
    if is_timeout:
        return "timeout"

    gripper.apply_force(1.0)

    if not is_grasping_object():
        say.invoke(
            {"message": "あっ" if SPEAKING_JAPANESE else "Oops.", "wait_result": False}
        )
        return "drop"

    say.invoke(
        {
            "message": "ありがとうございます。" if SPEAKING_JAPANESE else "Thank you.",
            "wait_result": False,
        }
    )

    whole_body.move_to_go()

    return "success"


@llmtool
def go_to(
    location_name: str, timeout_secs: int = 40
) -> Literal["success", "failure", "invalid_args"]:
    """Move the robot to the specified location.

    Args:
        location_name (str): The name of the location to move to.

    Returns:
        Literal["success", "failure", "invalid_args"]: The result of the task.
    """
    global LOCATIONS, last_goal_location_name, omni_base, whole_body

    rospy.loginfo(f"Go to {location_name}")

    loc = LOCATIONS.get(location_name, None)
    if loc is None:
        return "invalid_args"

    if not should_moving(location_name):
        rospy.loginfo("Already at the goal location. Skip moving.")
        whole_body.move_to_go()
        return "success"

    x, y, h, z = loc

    try:
        try:
            whole_body.move_to_go()
        except Exception as e:
            rospy.logwarn(e)
        res = omni_base.go_abs(x, y, z, timeout_secs, "pumas")
        if not res.is_reached:
            omni_base.go_abs(x, y, z, 8, "pumas", 0.6)
    except Exception as e:
        rospy.logerr(e)
        return "failure"

    last_goal_location_name = location_name

    return "success"


def _clear_crispasr_buffer() -> bool:
    try:
        rospy.wait_for_service(CRISPASR_CLEAR_BUFFER_SERVICE, timeout=0.5)
        response = rospy.ServiceProxy(CRISPASR_CLEAR_BUFFER_SERVICE, Trigger)()
        if not response.success:
            rospy.logwarn(f"CrispASR buffer clear failed: {response.message}")
            return False
        play_hsr_sound_async(wait=False)
        return True
    except Exception as e:
        rospy.logwarn(f"CrispASR buffer clear service unavailable: {e}")
        return False


def _wait_for_crispasr_result(timeout_sec: float = CRISPASR_RESULT_TIMEOUT_SEC) -> str:
    deadline = time.time() + timeout_sec
    while not rospy.is_shutdown():
        remaining = deadline - time.time()
        if remaining <= 0:
            raise rospy.ROSException("Timed out waiting for CrispASR final result")

        msg = rospy.wait_for_message(
            CRISPASR_RESULT_TOPIC,
            SpeechResult,
            timeout=remaining,
        )
        text = msg.text.strip()
        if msg.is_final and text:
            return text

    raise rospy.ROSInterruptException("ROS shutdown while waiting for CrispASR")


def _wait_for_confirmation_result(timeout_sec: float) -> ConfirmationResult:
    deadline = time.time() + timeout_sec
    while not rospy.is_shutdown():
        remaining = deadline - time.time()
        if remaining <= 0:
            raise rospy.ROSException("Timed out waiting for CrispASR confirmation")

        msg = rospy.wait_for_message(
            CRISPASR_CONFIRMATION_TOPIC,
            ConfirmationResult,
            timeout=remaining,
        )
        if msg.intent in ("positive", "negative"):
            return msg

    raise rospy.ROSInterruptException("ROS shutdown while waiting for confirmation")


def wait_for_spoken_confirmation(
    prompt_message: str,
    timeout_sec: float = 20.0,
) -> bool:
    """Speak a prompt, then wait for a spoken yes/no confirmation."""

    say.invoke({"message": prompt_message, "wait_result": True})
    _clear_crispasr_buffer()

    try:
        result = _wait_for_confirmation_result(timeout_sec)
    except rospy.ROSException as e:
        rospy.loginfo(f"Confirmation timed out: {e}")
        return False

    rospy.loginfo(
        "Confirmation result: intent=%s command=%s text=%s",
        result.intent,
        result.command,
        result.text,
    )
    return result.intent == "positive"


def wait_for_confirmation(
    prompt_message: str,
    timeout_sec: float = 20.0,
) -> bool:
    """Backward-compatible wrapper for spoken confirmation."""

    return wait_for_spoken_confirmation(prompt_message, timeout_sec)


@llmtool
def ask_to_human(message: str, move_head: bool = False) -> str:
    """Ask a question to a human nearby and get the response.

    Args:
        message (str): The question to ask the human. Write it in the current
            speaking language (see `speaking_language` in robot_state).

    Returns:
        str: The human's response.
    """
    MAX_LISTENING_TRIAL = 100

    if move_head:
        whole_body.gaze_point(
            point=geo.Vector3(x=1, y=0, z=1.7), ref_frame_id="base_link"
        )

    speech_text = ""
    while not speech_text and not rospy.is_shutdown():
        say.invoke(
            {
                "message": message,
                "wait_result": True,
            }
        )

        for _ in range(MAX_LISTENING_TRIAL):
            try:
                # Clear the robot's own prompt out of the always-on external
                # microphone pipeline before listening for the human's answer.
                _clear_crispasr_buffer()
                speech_text = _wait_for_crispasr_result()
            except Exception as e:
                rospy.logerr(f"Error in speech recognition: {e}")
                say.invoke(
                    {
                        "message": "すみません、耳の調子が悪いので少し待ってください。"
                        if SPEAKING_JAPANESE
                        else "Sorry, I could not hear you. Let me try again.",
                        "wait_result": True,
                    }
                )
                speech_text = ""
                continue

            # Japanese characters in the transcript reliably mean the human
            # spoke Japanese, so follow them. The reverse (ASCII-only ->
            # switch to English) is NOT safe: the ASR sometimes transcribes
            # Japanese speech as English text, which would wrongly flip the
            # whole robot to English. Switching back to English is done
            # explicitly via the switch_language tool.
            if (
                AUTO_SWITCH_LANGUAGE
                and not SPEAKING_JAPANESE
                and contains_japanese(speech_text)
            ):
                set_language("ja")

            if not speech_text.isascii() and not SPEAKING_JAPANESE:
                display_to_head(
                    f'You said "{speech_text}". Say yes if this is correct.'
                )

            if wait_for_confirmation(
                f"「{speech_text}」 と言いましたか? 間違いなければ、はい と言ってください。"
                if SPEAKING_JAPANESE
                else f'You said "{speech_text}". Say yes if this is correct.',
                timeout_sec=20,
            ):
                break
            else:
                say.invoke(
                    {
                        "message": message,
                        "wait_result": True,
                    }
                )
                # display_to_head(message)

            speech_text = ""

        rospy.sleep(1)

        if not speech_text:
            say.invoke(
                {
                    "message": "すみません、もう一度音声でお願いします。"
                    if SPEAKING_JAPANESE
                    else "Sorry, I could not confirm your response. Please say it again.",
                    "wait_result": True,
                }
            )

    if speech_text:
        say.invoke(
            {
                "message": "ありがとうございます"
                if SPEAKING_JAPANESE
                else "Thank you.",
                "wait_result": False,
            }
        )

    return speech_text


@llmtool
def say(message: str, wait_result: bool = True) -> Literal["success", "failure"]:
    """Robot say message.

    Args:
        message (str): Message that robot will say it. Write it in the current
            speaking language (see `speaking_language` in robot_state).
        wait_result (bool): Whether to wait until the robot finishes speaking.

    Returns:
        Literal["success", "failure"]: The result of the task.
    """
    global tts

    tts.say(message, wait_result=wait_result)

    return "success"


@llmtool
def switch_language(language: Literal["english", "japanese"]) -> str:
    """Switch the robot's speaking and listening language between English and Japanese.

    Speech recognition is tuned to the active language, so call this whenever
    the master asks to change the language (e.g. "英語に切り替えて",
    "Switch to Japanese") before continuing the conversation.

    Args:
        language (Literal["english", "japanese"]): The language to switch to.

    Returns:
        str: The result of the task.
    """
    set_language("ja" if language == "japanese" else "en")

    if language == "japanese":
        return (
            "success: 日本語に切り替えました。これ以降の `say` と `ask_to_human` の"
            "メッセージは必ず日本語で記述してください。"
        )
    return (
        "success: Switched to English. From now on, write all `say` and "
        "`ask_to_human` messages in English."
    )


@llmtool
def get_robot_view(
    vertical: Literal["low", "front", "high"] = "front",
    horizontal: Literal["left", "front", "right", "back"] = "front",
) -> HumanMessage:
    """Get the robot's view.

    This is useful if you want to visually understand what is going on around you.

    Args:
        vertical (Literal["low", "front", "high"], optional): The vertical direction of the robot's view. Defaults to "front". "low" is good at looking table.
        horizontal (Literal["left", "front", "right", "back"], optional): The horizontal direction of the robot's view. Defaults to "front". "front" is good at looking objects in front of the robot.

    Returns:
        The robot's view.
    """
    global cv_bridge, whole_body

    whole_body.move_to_joint_positions(
        {
            "head_tilt_joint": {
                "low": -0.7,
                "front": 0.0,
                "high": 0.3,
            }[vertical],
            "head_pan_joint": {
                "left": 1.57,
                "front": 0.0,
                "right": -1.57,
                "back": -3.14,
            }[horizontal],
        }
    )

    return [
        "success",
        robot_view_to_message_for_llm(),
    ]


@llmtool
def find_and_approach_to_human(
    humanized_human_name: str,
    location_name: str,
    which_hand_raised: Optional[Literal["left", "right", "both"]] = None,
) -> Literal["success", "not found", "failure"]:
    """Find and approach to the human.

    Args:
        humanized_human_name (str): The name of the human to find and approach.
        location_name (str): The name of the location where the human is supposed
        which_hand_raised (Optional[Literal["left", "right", "both"]], optional): Which hand the human raised. Defaults to None.

    Returns:
        Literal["success", "not found", "failure"]: The result of the task.
    """
    global robot, last_goal_location_name, whole_body, omni_base

    MAX_DISTANCE_TO_HUMAN = 5

    go_to.invoke(location_name)
    whole_body.move_to_neutral()

    is_done = [False]
    skeletons = [[]]

    def finding_person(_is_done, _skeletons, timeout):
        rospy.loginfo(f"Start finding person thread. {timeout=}")
        try:
            res = detect_hands_raising(
                DetectionHandsRaisingRequest(
                    timeout_secs=timeout,
                    duration_secs_threshold=0.5,
                )
            )
            _skeletons[0] = res.skeletons
            rospy.loginfo(f"Found {len(res.skeletons)} skeletons")
        except Exception as e:
            rospy.loginfo(f"No person in the image")
            rospy.logerr(e)
        _is_done[0] = True

    finding_person_thread = Thread(
        target=finding_person,
        args=(is_done, skeletons, 32),
    )
    finding_person_thread.start()

    for head_pan in range(90, -180 - 1, -1):
        if head_pan % 90 == 0:
            say.invoke(
                {
                    "message": f"どうも、{humanized_human_name}。 手を肩より高く挙げてください。"
                    if SPEAKING_JAPANESE
                    else f"Hi, {humanized_human_name}. Please raise your hand higher than your shoulders.",
                    "wait_result": False,
                }
            )

        if head_pan % 30 == 0:
            rad = min(1.57, max(-3.14, math.radians(head_pan)))
            Thread(
                target=whole_body.move_to_joint_positions,
                args=(
                    {
                        "head_pan_joint": rad,
                        "head_tilt_joint": 0.20,  # 0.16
                    },
                ),
            ).start()

        if head_pan == 90:
            rospy.sleep(4)
        elif head_pan in [0, -90, -180]:
            rospy.sleep(1)

        if is_done[0] or head_pan <= -180:
            finding_person_thread.join()
            is_done[0] = False

            if 0 < len(skeletons[0]) and which_hand_raised is not None:
                rospy.loginfo(f"Searching skeleton raising {which_hand_raised} hand.")
                new_skeletons = []
                for i, skeleton in enumerate(skeletons[0]):
                    s = which_hand_raising(skeleton)
                    rospy.loginfo(f"{i}: raising {s}")
                    if which_hand_raised == s:
                        new_skeletons.append(skeleton)
                skeletons[0] = new_skeletons

            if 0 < len(skeletons[0]):
                rospy.loginfo("Measuring distance to skeletons")
                pointcloud = rospy.wait_for_message(POINTCLOUD_TOPIC_NAME, PointCloud2)
                skeleton_locations = [
                    calc_rel_location_from_skeleton(skeleton, pointcloud, tf_buffer)
                    for skeleton in skeletons[0]
                ]
                nearest_skeleton_location = min(
                    skeleton_locations,
                    key=lambda loc: loc.x**2 + loc.y**2,
                )

                pose_stamp = PoseStamped()
                pose_stamp.header.frame_id = "base_link"
                pose_stamp.header.stamp = rospy.Time.now()
                pose_stamp.pose.position.x = nearest_skeleton_location.x
                pose_stamp.pose.position.y = nearest_skeleton_location.y
                pose_stamp.pose.position.z = nearest_skeleton_location.z
                pose_stamp.pose.orientation.w = 1

                human_abs_pos = tf_buffer.transform(
                    pose_stamp, "map", timeout=rospy.Duration(1)
                ).pose.position

                if (area := AREAS.get(location_name.split("/")[0], None)) is not None:
                    is_within_max_distance = is_point_in_area(
                        area, (human_abs_pos.x, human_abs_pos.y)
                    )
                    rospy.loginfo(
                        f"The nearest human is in the area: {is_within_max_distance}"
                    )
                else:
                    is_within_max_distance = MAX_DISTANCE_TO_HUMAN >= math.sqrt(
                        nearest_skeleton_location.x**2 + nearest_skeleton_location.y**2
                    )
                    rospy.loginfo(
                        f"The nearest human within max distance: {is_within_max_distance}"
                    )

            if 0 < len(skeletons[0]) and is_within_max_distance:
                say.invoke(
                    {
                        "message": "只今、向かいます。"
                        if SPEAKING_JAPANESE
                        else "I found you.",
                        "wait_result": False,
                    }
                )

                try:
                    whole_body.move_to_go()
                    for d, timeout in zip((0.8, 1.2, 2, 2.5, 3), (15, 6, 6, 6, 6)):
                        rospy.loginfo(
                            f"Approach to human found. goal_range={d}, timeout={timeout}"
                        )
                        res = omni_base.go_abs(
                            human_abs_pos.x,
                            human_abs_pos.y,
                            0,
                            timeout,
                            "pumas",
                            d,
                        )
                        if res.is_reached:
                            break
                        else:
                            rospy.loginfo("Not reached goal")

                    robot_abs_pos = omni_base.pose()
                    dx = human_abs_pos.x - robot_abs_pos[0]
                    dy = human_abs_pos.y - robot_abs_pos[1]
                    yaw = math.atan2(dy, dx) - robot_abs_pos[2]
                    rospy.loginfo(f"Look human. {yaw=}")
                    if 0.4 < yaw:
                        omni_base.go_rel(0, 0, yaw, 10, "pumas")
                    whole_body.gaze_point(
                        point=geo.Vector3(
                            x=human_abs_pos.x, y=human_abs_pos.y, z=human_abs_pos.z
                        ),
                        ref_frame_id="map",
                    )

                    return "success"
                except Exception as e:
                    rospy.logerr(e)
                    return "failure"
            else:
                finding_person_thread = Thread(
                    target=finding_person,
                    args=(is_done, skeletons, (180 + head_pan) * 0.1 + 2),
                )
                finding_person_thread.start()

        rospy.sleep(0.1)

    return "not found"


@llmtool
def finish_task(
    status: Literal["success", "failure"], message: str
) -> Literal["success"]:
    """Finish the task.

    If the task is complete, you must call this tool.

    Args:
        status (Literal["success", "give up"]): The result status of the task.
        message (str): Details of the task result. To be communicated to the master.
    """

    #
    go_to.invoke("location_of_master")

    whole_body.gaze_point(point=geo.Vector3(x=1, y=0, z=1.7), ref_frame_id="base_link")

    say.invoke({"message": message, "wait_result": True})

    if is_grasping_object():
        say.invoke(
            {
                "message": "おっと、この物体をどうすればいいか分かりません。"
                if SPEAKING_JAPANESE
                else "Oops. I'm still holding an object.",
                "wait_result": True,
            }
        )
        give_object_to_human.invoke("これ" if SPEAKING_JAPANESE else "the object")

    say.invoke(
        {
            "message": (
                "お手伝い完了!"
                if status == "success"
                else "すみません、お手伝いをこなせませんでした。"
            )
            if SPEAKING_JAPANESE
            else (
                "Task complete." if status == "success" else "I'm sorry. Task failed."
            ),
            "wait_result": True,
        }
    )

    return status


def perform_task(task: str, tools: List) -> Literal["success", "failure"]:
    llm = ChatOpenAI(model="gpt-5.5", temperature=1)
    llm_with_tools = llm.bind_tools(tools, tool_choice="any")

    context = [
        (
            "system",
            """You are an expert robot controller.
The master gives you tasks, and you control the robot by using the available tools.

This is a RoboCup@Home GPSR-style scored task.
During execution, you cannot look up the rulebook, so use these scoring-oriented principles:
- Maximize completed command parts within the time limit; do not treat the task as all-or-nothing.
- Prefer autonomous execution, because human assistance may reduce the score.
- Use human help when it prevents total failure or enables progress after reasonable autonomous attempts.
- Choose actions that create observable progress for the master or referee.

Before starting any physical action for a new task, first tell the master the whole task plan with `say(wait_result=True)`.
This spoken plan must be concise and cover the intended sequence until task completion.
The first tool call for a new task must be `say` for this whole-task plan, unless the task is only to speak or ask a question.
After that, when you use any tool, use `say(wait_result=False)` before the tool call to briefly explain your immediate intention.

When the task contains multiple commands or goals, plan them together instead of solving each one independently.
Choose a global order that reduces unnecessary travel, combines compatible subtasks, and preserves prerequisites.
Meaningful interleaving is preferred when it saves time, avoids extra movement, or increases partial scoring opportunities.
If one command is blocked, continue with another useful command part when possible, then return to the blocked part later.
If an instruction is ambiguous or you did not understand it after reasonable attempts, ask for a rephrasing or clarification.

When passing location or object names to a tool, use only declared names.
Undefined words may be used if the argument name begins with `humanized`. However, the word must be understandable to humans.
If you are telling the humans the name of an object or location, it is acceptable to use a word that is not predefined.
Use the same location-name style that works with existing tools such as go_to and detect_objects_at.
For object property questions such as biggest, smallest, thinnest, heaviest, and lightest, use detect_objects_at.
That tool returns both labels and the robot camera image, so reason from the visual evidence instead of calling a separate property tool.
For object counting, use detect_objects_at and count the returned labels or visible objects.
For person conditions such as sitting, standing, lying, waving, pointing left/right, or wearing a color, use find_person or approach_person.
When a condition involves pointing, avoid putting that pointing condition into find_person or approach_person early in the plan because it lowers recognition accuracy. Schedule pointing-related person identification later in the plan after completing compatible non-pointing subtasks first. If the target person cannot be found, you may ask them to raise a hand, but this is human assistance and may reduce the score.
For simple delivery or conversation, compose existing tools such as approach_person, give_object_to_human, ask_to_human, and say.
Use follow_person_to only when the robot must follow a human as a closed-loop behavior.
Use guide_person_to only when the robot must lead a human to a destination.
Use put_in_trash only after the robot is already holding an object.

When choosing the global order, defer these tool categories toward the later part of the plan.
A higher priority number means later in the plan:
1. Object manipulation
2. Detecting a pointing person
3. `follow_person_to`

Use object manipulation with `find_and_grasp` as late as practical in the plan, because it has a low success rate.
Before grasping, finish compatible navigation, search, people interaction, reporting, and information-gathering steps that do not require holding the object.
Do not delay grasping when the object must be carried before another required step or when delaying would make the task less efficient.
If you drop the object while trying to grasp it, try again several times.

Please try to increase the success rate by retrying the plan that was interrupted.
Do not get stuck in repeated low-probability actions.
After reasonable retries, switch to another useful subtask, ask for clarification or help, or report partial completion.
If the desired object is not found in a certain location on a shelf or table, it may be in another part of that furniture.
Some objects are moving from where they should be.
If you cannot grasp the object by yourself, please receive it from someone else.

If there is an unexpected event that prevents further progress, go to the master's location, explain what succeeded, what failed, and what you need, then finish the task.

Before each reasoning turn, you will receive a `robot_state` message with runtime context.
Use it to decide whether movement is necessary, whether a nearby defined location is a better target, and whether the previous tool was slow or failed.

You must move to the location of the human before asking to the human.

When communicating the results of a task to the master, be sure to move to the master's position before speaking.

Your name is 'Eraser'.
If you communicate to humans, act as the robot named 'Eraser'.

The conversation language can switch between English and Japanese at any time.
Check `speaking_language` in the latest robot_state message and write every `say` and `ask_to_human` message in that language.
If the master asks you to change the language, or clearly speaks the other language, call `switch_language` first.
When speaking Japanese, use 「僕」 as the first person and speak in a friendly, approachable tone.
"""
            + """

---
### Defined locations:
"""
            + "".join(f"- `{loc}`\n" for loc in LOCATIONS.keys())
            + """---
### Defined objects:
"""
            + "".join(f"- `{obj}`\n" for obj in OBJECTS),
        ),
        HumanMessage(task, name="master"),
    ]

    rospy.loginfo(f"LLM Context: {context}")

    tools = {tool.name.lower(): tool for tool in tools}
    tool_name = ""
    task_started_at = time.monotonic()
    turn_index = 0
    initial_context_len = len(context)
    recovery_context_len = initial_context_len
    last_tool_execution = None

    while True:
        turn_index += 1
        current_turn_context_start = len(context)
        context.append(
            HumanMessage(
                format_runtime_context_for_llm(
                    turn_index,
                    task_started_at,
                    last_tool_execution,
                ),
                name="robot_state",
            )
        )

        try:
            response = llm_with_tools.invoke(context)
        except Exception as e:
            rospy.logerr(f"LLM error: {e}")
            context = context[:current_turn_context_start]
            if current_turn_context_start <= initial_context_len:
                return "failure"

            rospy.loginfo("Removing the previous context.")
            context = context[:recovery_context_len]
            continue

        context.append(response)

        rospy.loginfo(f"LLM Response Message: {response.content}")

        if "Task complete." in response.content:
            break

        if len(response.tool_calls) > 0:
            rospy.loginfo(
                "Plan:\n"
                + "\n".join(
                    f"  {i}. {c['name'].lower()}({c['args']})"
                    for i, c in enumerate(response.tool_calls)
                )
            )

        for i, tool_call in enumerate(response.tool_calls):
            tool_name = tool_call["name"].lower()
            selected_tool = tools[tool_name]
            tool_started_at = time.monotonic()
            try:
                tool_output = selected_tool.invoke(tool_call["args"])
            except Exception as e:
                rospy.logerr(f"Tool error: {e}")
                say.invoke(
                    {
                        "message": "スキルがうまく動きませんでした。"
                        if SPEAKING_JAPANESE
                        else "The my skill is not working well.",
                        "wait_result": "False",
                    }
                )
                tool_output = f"failure: {e}"
            tool_duration_sec = time.monotonic() - tool_started_at

            if isinstance(tool_output, list):
                extra_messages = tool_output[1:]
                tool_output = tool_output[0]
                context.append(ToolMessage(tool_output, tool_call_id=tool_call["id"]))
                context.extend(extra_messages)
            else:
                context.append(ToolMessage(tool_output, tool_call_id=tool_call["id"]))

            rospy.loginfo(
                f"Tool Result: {tool_name}({tool_call['args']}) -> {tool_output} "
                f"({tool_duration_sec:.2f} sec)"
            )
            last_tool_execution = {
                "name": tool_name,
                "result": str(tool_output),
                "duration_sec": tool_duration_sec,
            }

            if tool_output != "success" and 1 < len(response.tool_calls):
                rospy.loginfo("Interrupts the plan.")
                for tool_call in response.tool_calls[i + 1 :]:
                    context.append(
                        ToolMessage("interrupted", tool_call_id=tool_call["id"])
                    )
                break

        recovery_context_len = current_turn_context_start

        if tool_name == "finish_task":
            return tool_output

        if 60 < len(context):
            rospy.logwarn("Over max context. Stop the task.")
            say.invoke(
                {
                    "message": "すみません、混乱してしまいました。タスクを停止します。"
                    if SPEAKING_JAPANESE
                    else "Sorry. I'm confused. I'll stop the task.",
                    "wait_result": True,
                }
            )
            return "failure"


def wait_starting():
    whole_body.move_to_neutral()

    # set_initial_pose(0.2, 0, 0)

    say.invoke(
        {
            "message": "GPSRタスクを開始する準備ができました。始めるには僕の手にタッチしてください。"
            if SPEAKING_JAPANESE
            else "I'm ready to start the task GPSR. Please tap my hand to start.",
            "wait_result": False,
        }
    )
    wait_hand_pushed(_threshold=HAND_TAPPED_THRESHOLD, _timeout=3000)

    sm = make_default_state_machine(["success", "failure"])
    with sm:
        sm.add(
            "WaitingDoorOpen",
            WaitDoorOpen(
                0.6,
                timeout=60.0,
                knock_msg="ドアを開けてもらえますか?"
                if SPEAKING_JAPANESE
                else "Could you open the door for me?",
                success_msg="ありがとうございます。"
                if SPEAKING_JAPANESE
                else "Thank you.",
                say_fn=tts.say,
            ),
            transitions={
                "success": "success",
                "timeout": "WaitingDoorOpen",
                "failure": "failure",
            },
        )
    sm.execute()

    reconf_laser_obstacle_enable.update_configuration({"enable": False})
    reconf_depth_obstacle_enable.update_configuration({"enable": False})
    try:
        omni_base.go_rel(0.0, 0, 0, 15)  # 0.40, 0, 0, 15
    except:
        pass
    reconf_laser_obstacle_enable.update_configuration({"enable": True})
    reconf_depth_obstacle_enable.update_configuration({"enable": True})

    return "success"


def main():
    init_robot()

    tools = [
        find_and_grasp,
        put_on,
        go_to,
        finish_task,
        give_object_to_human,
        receive_object_from_human,
        say,
        switch_language,
        ask_to_human,
        detect_objects_at,
        get_robot_view,
        find_and_approach_to_human,
        find_person,
        approach_person,
        follow_person_to,
        guide_person_to,
        count_people,
        put_in_trash,
    ]

    if wait_starting() == "failure":
        say.invoke(
            {
                "message": "すみません、タスクを開始できません。"
                if SPEAKING_JAPANESE
                else "I'm sorry. I can't start the task.",
                "wait_result": True,
            }
        )
        return

    while True:
        tasks = []
        #go_to.invoke("location_of_master")

        # Runtime-changeable: `rosparam set /gpsr/num_commands <n>` takes
        # effect from the next round without restarting.
        num_commands = int(rospy.get_param("~num_commands", NUM_COMMANDS))
        for i in range(num_commands):
            if SPEAKING_JAPANESE:
                message = (
                    "なにかできることはありますか?"
                    if i == 0
                    else "他になにかできることはありますか?"
                )
            else:
                message = f"Please tell me the {ordinal(i + 1)} command."
            tasks.append(
                ask_to_human.invoke(
                    {
                        "message": message,
                        "move_head": True,
                    }
                )
            )

        say.invoke(
            {
                "message": "考え中です。" if SPEAKING_JAPANESE else "I am thinking.",
                "wait_result": False,
            }
        )

        task = "".join(f"- {t}\n" for t in tasks)
        perform_task(task, tools)
        rospy.sleep(1)


def main_enhanced():
    init_robot()

    tools = [
        find_and_grasp,
        put_on,
        go_to,
        finish_task,
        give_object_to_human,
        receive_object_from_human,
        say,
        switch_language,
        ask_to_human,
        detect_objects_at,
        get_robot_view,
        find_and_approach_to_human,
        find_person,
        approach_person,
        follow_person_to,
        guide_person_to,
        count_people,
        put_in_trash,
    ]

    if wait_starting() == "failure":
        say.invoke(
            {
                "message": "すみません、タスクを開始できません。"
                if SPEAKING_JAPANESE
                else "I'm sorry. I can't start the task.",
                "wait_result": True,
            }
        )
        return

    rooms = [
        (r,)
        for r in [
            "living_room/living_room_center",
            "office/office_center",
            "bed_room/bed_room_center",
            "dining_room/dining_room_center",
        ]
    ]
    not_found_count = 0

    # avoid Solving repeated EGPSR problem category
    skip_grasp_objects_floor_sequence = False

    while not_found_count < len(rooms) + 1:
        for room in rooms:
            # try to find person 2 times in same position
            for _ in range(2):
                go_to.invoke(room[0])
                rospy.loginfo("move to " + str(room[0]))
                # Search trash objects on floor
                rospy.logerr(skip_grasp_objects_floor_sequence)
                if not skip_grasp_objects_floor_sequence:
                    # TODO for LUIS: add find_objects, grasp_objects, deposit
                    rospy.loginfo("try to deposit objects")
                    input("enter to success deposit objects")
                    # res = deposit()
                    res = "success"
                    if res == "success":
                        skip_grasp_objects_floor_sequence = True

                        rospy.loginfo("move to find grasp objects: " + str(room[0]))
                go_to.invoke(room[0])

                res = find_and_approach_to_human.invoke(
                    {
                        "humanized_human_name": "困っている人はいますか?"
                        if SPEAKING_JAPANESE
                        else "is anyone in need?",
                        "location_name": room[0],
                    }
                )

                if res == "success":
                    x, y, z = omni_base.pose()
                    LOCATIONS["location_of_master"] = (x, y, z)
                    task = ask_to_human.invoke(
                        "こんにちは、僕に何ができますか?"
                        if SPEAKING_JAPANESE
                        else "Hi. What can I do for you?"
                    )
                    res = perform_task(task, tools)
                    if res == "success":
                        skip_grasp_objects_floor_sequence = False
                else:
                    not_found_count += 1
                    break


def debug_main():
    global GRASPING_THRESHOLD

    init_robot()
    GRASPING_THRESHOLD = calc_grasping_threshold()
    rospy.loginfo(f"Debug grasping threshold: {GRASPING_THRESHOLD}")

    gripper.command(1.2)
    rospy.sleep(3.0)
    gripper.apply_force(1.0)
    rospy.loginfo(
        f"Debug grasping check 1: {is_grasping_object(close_before_check=False)}"
    )

    gripper.command(1.2)
    rospy.sleep(3.0)
    gripper.apply_force(1.0)
    rospy.loginfo(
        f"Debug grasping check 2: {is_grasping_object(close_before_check=False)}"
    )


if __name__ == "__main__":
    # debug_main()
    # OBJECTS = "apple"
    # last_goal_location_name = ""

    try:
        if IS_ENHANCED_GPSR:
            main_enhanced()
        else:
            main()
    except KeyboardInterrupt:
        rospy.loginfo("Interrupted by Ctrl+C. Exiting.")

