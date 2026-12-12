import cv2
import numpy as np
import argparse
import os


def create_sample_image(path="sample_input.png"):
    img = np.full((500, 700, 3), (235, 235, 235), dtype=np.uint8)
    pts = np.array([[140, 80], [560, 110], [520, 420], [100, 390]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))
    cv2.polylines(img, [pts], True, (180, 180, 180), 2)
    cv2.putText(img, "OPEN SOURCE SW", (175, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.putText(img, "DOCUMENT SCANNER", (165, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (70, 70, 70), 2)
    cv2.imwrite(path, img)
    return img


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def scan_document(image):
    orig = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    screen_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            screen_cnt = approx
            break

    detected = orig.copy()
    if screen_cnt is not None:
        cv2.drawContours(detected, [screen_cnt], -1, (0, 200, 0), 3)
        warped = four_point_transform(orig, screen_cnt.reshape(4, 2))
    else:
        warped = orig

    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(
        warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
    )
    return detected, scanned


def main():
    parser = argparse.ArgumentParser(description="OpenCV Document Scanner")
    parser.add_argument("--input", type=str, default="sample_input.png", help="Path to input image")
    parser.add_argument("--output", type=str, default="result.png", help="Path to output result image")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        image = create_sample_image(args.input)
    else:
        image = cv2.imread(args.input)

    detected, scanned = scan_document(image)
    scanned_bgr = cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)
    scanned_resized = cv2.resize(scanned_bgr, (detected.shape[1], detected.shape[0]))
    combined = np.hstack([detected, scanned_resized])

    cv2.imwrite(args.output, combined)
    print(f"Saved result image to {args.output}")


if __name__ == "__main__":
    main()
