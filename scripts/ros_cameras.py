"""Two independent V4L2 capture loops. ROS Humble Python, not the uv environment."""
import argparse
from array import array
import fcntl
import os
import struct
import threading
import time

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from capture_gripper import GRIPPER_GOAL, GripperGoal


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def check_capture_device(device):
    """Reject V4L2 metadata helper nodes with a useful diagnostic."""
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        info = bytearray(104)  # struct v4l2_capability
        fcntl.ioctl(fd, 0x80685600, info)  # VIDIOC_QUERYCAP
        capabilities, device_caps = struct.unpack_from("II", info, 84)
        caps = device_caps if capabilities & 0x80000000 else capabilities
        if not caps & (0x1 | 0x1000):  # VIDEO_CAPTURE or VIDEO_CAPTURE_MPLANE
            raise RuntimeError(f"{device} is not a video capture node (caps={caps:#x}); "
                               "metadata nodes cannot provide RGB. Check config/cameras.env")
    finally:
        os.close(fd)


def capture(node, name, device, args, stopping, failed):
    cap = None
    try:
        check_capture_device(device)
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {device}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        pub = node.create_publisher(Image, f"/cameras/{name}/image_raw", qos_profile_sensor_data)
        failures = count = 0
        start = time.monotonic()
        while not stopping.is_set() and rclpy.ok():
            ok, bgr = cap.read()
            # Host ROS time immediately after read; this is NOT an exposure timestamp.
            stamp = node.get_clock().now().to_msg()
            if not ok or bgr is None:
                failures += 1
                if failures >= 30:
                    raise RuntimeError("30 consecutive failed camera reads")
                stopping.wait(.02)
                continue
            failures = 0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            if (width, height) != (args.width, args.height):
                raise RuntimeError(f"Requested {args.width}x{args.height}, got {width}x{height}")
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = f"{name}_optical_frame"
            msg.height, msg.width = height, width
            msg.encoding, msg.step = "rgb8", width * 3
            # Generated ROS setters accept array('B') directly; passing bytes
            # triggers Python validation of every pixel and holds the GIL.
            msg.data = array("B", rgb.tobytes())
            pub.publish(msg)
            count += 1
            elapsed = time.monotonic() - start
            if elapsed >= 5:
                node.get_logger().info(f"{name}: {width}x{height}, published {count / elapsed:.1f} FPS")
                start, count = time.monotonic(), 0
    except Exception as exc:
        if rclpy.ok() and not stopping.is_set():
            node.get_logger().error(f"{name}: {exc}")
            failed.set()
        stopping.set()
    finally:
        if cap is not None:
            cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrist", default="/dev/video1")
    parser.add_argument("--external", default="/dev/video3")
    parser.add_argument("--width", type=positive, default=640)
    parser.add_argument("--height", type=positive, default=480)
    parser.add_argument("--fps", type=positive, default=30)
    parser.add_argument("--gripper-topic", default="/teleop/gripper_command",
                        help="Selected executed goal; legacy speedl uses /team_1/gripper_command")
    args = parser.parse_args()
    rclpy.init()
    node = Node("demonstration_cameras")
    # This passive cache lives across recordings, so unchanged Grip does not
    # become unknown at the beginning of every bag. It never commands hardware.
    goal = GripperGoal(args.gripper_topic)
    goal_pub = node.create_publisher(String, GRIPPER_GOAL,
                                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def publish_goal():
        goal_pub.publish(String(data=goal.payload(node.get_clock().now().nanoseconds)))
    def on_gripper(msg):
        try:
            goal.update(msg.data, node.get_clock().now().nanoseconds)
            publish_goal()
        except ValueError as exc:
            node.get_logger().warning("Ignoring invalid gripper command: " + str(exc))
    goal_sub = node.create_subscription(String, args.gripper_topic, on_gripper, qos_profile_sensor_data)
    goal_timer = node.create_timer(1/30, publish_goal)
    node.get_logger().info("Gripper observer started: waiting for first Grip update; then retained across bags")
    stopping, failed = threading.Event(), threading.Event()
    threads = [threading.Thread(target=capture, args=(node, name, device, args, stopping, failed), daemon=True)
               for name, device in (("wrist", args.wrist), ("external", args.external))]
    for thread in threads:
        thread.start()
    try:
        while not stopping.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stopping.set()
        for thread in threads:
            thread.join(timeout=2)
        node.destroy_node()
        rclpy.try_shutdown()
    return int(failed.is_set())


if __name__ == "__main__":
    raise SystemExit(main())
