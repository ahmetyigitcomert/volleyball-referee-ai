"""Entry point.

  python main.py                      webcam (index 0)
  python main.py --source video.mp4   video file
  python main.py --fps-test           resolution / FPS test -> logs/
"""
import argparse

from camera import camera_app, fps_test


def main():
    ap = argparse.ArgumentParser(description="Volleyball referee AI - week 1 camera app")
    ap.add_argument("--source", default="0", help="camera index or video file path")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--fps-test", action="store_true")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    if args.fps_test:
        fps_test.run(source)
    else:
        camera_app.run(source, args.width, args.height, args.gamma)


if __name__ == "__main__":
    main()
