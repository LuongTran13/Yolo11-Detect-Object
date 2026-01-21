import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # workaround cho OMP Error #15

from ultralytics import YOLO

def main():
    # 1. Load model (n/s/m tuỳ GPU)
    model = YOLO("yolo11n.pt")

    # 2. Train
    model.train(
        data="kitti.yaml",
        imgsz=512,
        epochs=120,
        batch=8,
        device=0,
        workers=4,
        #val=False,
        project="runs/detect",
        name="kitti_yolov11n"
    )

if __name__ == "__main__":
    main()
