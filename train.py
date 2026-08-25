from ultralytics import YOLO
import os

PROJECT_DIR = "/workspace/pothole_yolov8_project"

DATA_YAML = os.path.join(
    PROJECT_DIR,
    "dataset/pothole_dataset_v8/pothole.yaml"
)

model = YOLO("yolov8n.pt")

results = model.train(
    data=DATA_YAML,
    epochs=15,
    imgsz=640,
    batch=8,
    device=0,
    project=os.path.join(
        PROJECT_DIR,
        "outputs"
    ),
    name="pothole_yolov8n",
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001
)

print("Training Finished!")