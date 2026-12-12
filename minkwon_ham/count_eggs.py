import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
OUT = Path("results")
WINDOW = "Egg Counter"


def detect(model, frame, conf):
    """계란을 찾아 박스와 개수를 그린 화면, 개수를 돌려준다."""
    result = model(frame, conf=conf, verbose=False)[0]
    count = len(result.boxes)
    view = result.plot()
    cv2.putText(view, f"Eggs: {count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    return view, count


def save(view, count):
    """결과 이미지를 저장하고 개수를 CSV에 기록한다."""
    OUT.mkdir(exist_ok=True)
    now = datetime.now()
    name = now.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
    cv2.imwrite(str(OUT / name), view)

    log = OUT / "count_log.csv"
    is_new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "image", "count"])
        writer.writerow([now.isoformat(timespec="seconds"), name, count])
    print(f"저장: {OUT / name} (계란 {count}개)")


def main():
    parser = argparse.ArgumentParser(description="계란 카운터")
    parser.add_argument("--source", default="0", help="웹캠 번호, 이미지 또는 영상 파일")
    parser.add_argument("--model", default="best.pt", help="학습된 모델 파일")
    parser.add_argument("--conf", type=float, default=0.25, help="신뢰도 기준 (0~1)")
    args = parser.parse_args()

    if not Path(args.model).exists():
        raise SystemExit(f"모델 파일이 없습니다: {args.model}")
    model = YOLO(args.model)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    if Path(args.source).suffix.lower() in IMAGE_EXT:
        frame = cv2.imread(args.source)
        if frame is None:
            raise SystemExit(f"이미지를 열 수 없습니다: {args.source}")
        view, count = detect(model, frame, args.conf)
        save(view, count)
        cv2.imshow(WINDOW, view)
        cv2.waitKey(0)
    else:
        source = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"카메라/영상을 열 수 없습니다: {args.source}")
        print("s: 저장, q: 종료")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            view, count = detect(model, frame, args.conf)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save(view, count)
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
