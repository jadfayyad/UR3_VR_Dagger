# /// script
# requires-python = ">=3.12"
# dependencies = ["opencv-python>=4.10,<4.14"]
# ///
"""Preview USB/V4L2 cameras without changing the LeRobot environment.

Run: uv run --no-project --script scripts/camera_preview.py --devices 0 2
"""

import argparse
import glob
import sys
import time


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["0"],
                        help="camera indices or /dev/video* paths (default: 0)")
    parser.add_argument("--list", action="store_true", help="list Linux camera paths and exit")
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=480)
    parser.add_argument("--fps", type=positive_int, default=30, help="requested capture FPS")
    args = parser.parse_args()

    if args.list:
        paths = sorted(glob.glob("/dev/video*") + glob.glob("/dev/v4l/by-id/*"))
        print("\n".join(paths) if paths else "No /dev/video* devices found. Check camera connection and permissions.")
        print("A single camera may expose several nodes; not all provide RGB video.")
        return 0

    import cv2

    cameras = []
    captures = []
    try:
        for device in dict.fromkeys(args.devices):
            source = int(device) if device.isdecimal() else device
            cap = cv2.VideoCapture(source)
            captures.append(cap)
            if not cap.isOpened():
                print(f"Cannot open camera {device}", file=sys.stderr)
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)
            window = f"Camera {device}"
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cameras.append({"cap": cap, "device": device, "window": window,
                            "failures": 0, "previous": None, "fps": 0.0,
                            "reported": False})

        if not cameras:
            print("No cameras opened. Use --list, then --devices /dev/video0.", file=sys.stderr)
            return 1
        print("Press Q or Escape in a camera window to exit. Ctrl+C also works.")
        while cameras:
            for camera in cameras[:]:
                ok, frame = camera["cap"].read()
                if not ok or frame is None:
                    camera["failures"] += 1
                    if camera["failures"] >= 30:
                        print(f"No frames from {camera['device']}; closing camera.", file=sys.stderr)
                        camera["cap"].release()
                        cv2.destroyWindow(camera["window"])
                        cameras.remove(camera)
                    continue
                camera["failures"] = 0
                now = time.monotonic()
                if camera["previous"] is not None:
                    elapsed = now - camera["previous"]
                    measured = 1.0 / max(elapsed, 1e-6)
                    camera["fps"] = measured if not camera["fps"] else 0.9 * camera["fps"] + 0.1 * measured
                camera["previous"] = now
                height, width = frame.shape[:2]
                if not camera["reported"]:
                    print(f"Camera {camera['device']}: {width}x{height}; "
                          f"driver FPS={camera['cap'].get(cv2.CAP_PROP_FPS):g}")
                    camera["reported"] = True
                label = f"{camera['device']} | {width}x{height} | preview {camera['fps']:.1f} FPS"
                cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                cv2.imshow(camera["window"], frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 0
            for camera in cameras:
                if cv2.getWindowProperty(camera["window"], cv2.WND_PROP_VISIBLE) < 1:
                    return 0
            if cameras and all(camera["failures"] for camera in cameras):
                time.sleep(0.02)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for cap in captures:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
