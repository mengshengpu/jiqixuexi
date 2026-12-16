from __future__ import annotations

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from seat_monitor import SeatMonitor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="自习室座位状态识别命令行入口")
    parser.add_argument("--config", default="config/seats.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--source", choices=["image", "video", "camera"], default="image")
    parser.add_argument("--path", default="", help="图片或视频路径")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", default="", help="输出图片/视频路径")
    parser.add_argument("--show", action="store_true", help="显示实时窗口")
    args = parser.parse_args()

    monitor = SeatMonitor(args.config, args.weights, args.conf)

    if args.source == "image":
        if not args.path:
            parser.error("图片模式需要 --path")
        frame = cv2.imread(args.path)
        if frame is None:
            raise SystemExit(f"无法读取图片: {args.path}")
        annotated, states, counts = monitor.process(frame)
        if args.output:
            cv2.imwrite(args.output, annotated)
            print(f"已保存: {args.output}")
        if args.show:
            cv2.imshow("Seat Monitor", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print(counts)
        return

    source = args.camera if args.source == "camera" else args.path
    if source == "":
        parser.error("视频模式需要 --path，摄像头模式可设置 --camera")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频源: {source}")
    writer = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, states, counts = monitor.process(frame)
            if args.output:
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        args.output,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        20.0,
                        (width, height),
                    )
                writer.write(annotated)
            if args.show:
                cv2.imshow("Seat Monitor", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print("处理完成")


if __name__ == "__main__":
    main()
