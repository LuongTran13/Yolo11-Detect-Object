import cv2
import time
from ultralytics import YOLO

MODEL_PATH = r"runs\detect\runs\detect\kitti_yolov11n2\weights\best.pt"
  # sau khi train xong sẽ có
#SOURCE = 0  # webcam; hoặc r"D:\path\to\video.mp4"
#SOURCE = r"D:\BTL20251\AI\video1.mp4"
#SOURCE = r"D:\BTL20251\AI\highway1.mp4"
#SOURCE = r"D:\BTL20251\AI\pedestrian.mp4"
#SOURCE = r"D:\BTL20251\AI\videoxemay.mp4"
#SOURCE = r"D:\BTL20251\AI\DuongPhoHaNoi.mp4"
SOURCE = r"D:\BTL20251\AI\HN1.mp4"

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError("Không mở được webcam/video")

fps_smooth = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    t0 = time.time()
    results = model.predict(
        source=frame,
        imgsz=512,      # tăng FPS trên 1660Ti (có thể 640 nếu muốn đẹp hơn)
        conf=0.25,
        iou=0.45,
        device=0,
        half=True,
        verbose=False
    )
    annotated = results[0].plot()

    t1 = time.time()
    fps = 1.0 / max(t1 - t0, 1e-6)
    fps_smooth = 0.9 * fps_smooth + 0.1 * fps

    cv2.putText(annotated, f"FPS: {fps_smooth:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("YOLO11 Realtime", annotated)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
