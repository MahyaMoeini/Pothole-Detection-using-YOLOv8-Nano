# Pothole Detection using YOLOv8 Nano

This project implements a deep learning-based **pothole detection system** using **YOLOv8 Nano (YOLOv8n)**.

The model was fine-tuned on a pothole detection dataset and is capable of detecting potholes in road images, drawing bounding boxes around them, reporting confidence scores, and counting the detected potholes.

---

# Dataset

The pothole dataset used in this project was downloaded from Dropbox.

## Dataset Download

Direct download link:

[Download Pothole Dataset](https://www.dropbox.com/s/qvglw8pqo16769f/pothole_dataset_v8.zip?dl=1)

The dataset can also be downloaded directly from the command line:

```bash
wget "https://www.dropbox.com/s/qvglw8pqo16769f/pothole_dataset_v8.zip?dl=1" -O pothole_dataset_v8.zip
```

The downloaded archive is:

```text
pothole_dataset_v8.zip
```

After extraction, the dataset contains training and validation images together with YOLO-format annotations.

---

## Dataset Structure

```text
pothole_dataset_v8/
│
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
├── only_rainy_frames/
│
├── train_to_valid/
│
├── class.names
├── classes.txt
├── labelmap.txt
└── pothole.yaml
```

The dataset contains one object class:

```text
0 → pothole
```

The `pothole.yaml` configuration file is:

```yaml
train: train/images
val: valid/images

nc: 1

names: ['pothole']
```

---

# YOLO Annotation Format

Each image has a corresponding `.txt` annotation file.

The YOLO annotation format is:

```text
class_id x_center y_center width height
```

For example:

```text
0 0.52 0.43 0.25 0.18
```

The bounding-box coordinates are normalized between `0` and `1`.

---

# Model

The model used in this project is:

```text
YOLOv8 Nano
```

or:

```text
YOLOv8n
```

YOLO stands for **You Only Look Once**.

It is a single-stage object detection architecture capable of predicting:

- Object class
- Bounding-box coordinates
- Detection confidence

in a single forward pass through the neural network.

---

## Why YOLOv8 Nano?

YOLOv8 is available in several model sizes:

| Model | Size | Speed | Computational Cost |
|---|---|---|---|
| YOLOv8n | Nano | Very Fast | Very Low |
| YOLOv8s | Small | Fast | Low |
| YOLOv8m | Medium | Medium | Medium |
| YOLOv8l | Large | Slower | High |
| YOLOv8x | Extra Large | Slowest | Highest |

YOLOv8 Nano was selected because it provides a good balance between:

- Fast inference
- Low GPU memory consumption
- Small model size
- Real-time detection capability

---

# Transfer Learning

Instead of training YOLOv8 from scratch, the pretrained model was used:

```text
yolov8n.pt
```

The original YOLOv8n model was pretrained on the **COCO dataset**.

COCO stands for:

```text
Common Objects in Context
```

It is a large-scale computer vision dataset containing common real-world objects such as:

- Person
- Car
- Bicycle
- Motorcycle
- Bus
- Truck
- Dog
- Cat
- Chair
- Airplane
- and many others

The pretrained YOLOv8 model already contains useful visual representations learned from COCO.

The model was therefore fine-tuned on the pothole dataset instead of learning all image features from scratch.

---

# Model Architecture

YOLOv8 consists of three major components:

```text
Input Image
     ↓
 Backbone
     ↓
   Neck
     ↓
Detection Head
     ↓
Bounding Boxes
Classes
Confidence Scores
```

## Backbone

The backbone extracts visual features from the input image.

Low-level layers detect features such as:

- Edges
- Textures
- Simple patterns

while deeper layers learn more complex visual structures.

---

## Neck

The neck combines information extracted at different spatial resolutions.

This allows the network to detect potholes of different sizes.

For example:

- Small distant potholes
- Medium potholes
- Large potholes close to the camera

---

## Detection Head

The detection head produces the final predictions.

For each detected pothole, the network predicts:

```text
Class
Bounding Box
Confidence
```

YOLOv8 uses an **anchor-free detection approach**, unlike several older YOLO architectures.

---

# Training Configuration

The model was trained using **PyTorch through the Ultralytics YOLO framework**.

The main training configuration was:

| Parameter | Value |
|---|---:|
| Model | YOLOv8 Nano |
| Input resolution | 640 × 640 |
| Epochs | 50 |
| Batch size | 8 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Number of classes | 1 |
| Task | Object Detection |
| GPU | NVIDIA GeForce GTX 1080 Ti |

The training process was performed using transfer learning from the pretrained `yolov8n.pt` weights.

---

# Training Results

YOLO automatically generated training curves during the training process.

The complete training history can be visualized below.

![Training Results](outputs/pothole_yolov8n/results.png)

This figure includes important training and validation metrics such as:

- Box loss
- Classification loss
- Distribution Focal Loss
- Precision
- Recall
- mAP@0.50
- mAP@0.50:0.95

The general decrease in training losses indicates that the model progressively learned useful features for pothole detection.

---

# Validation Results

After training, the best model checkpoint was automatically selected:

```text
outputs/pothole_yolov8n/weights/best.pt
```

The final model was evaluated on:

```text
271 validation images
716 pothole instances
```

The final validation performance was:

| Metric | Value |
|---|---:|
| Precision | **0.562** |
| Recall | **0.332** |
| mAP@0.50 | **0.358** |
| mAP@0.50:0.95 | **0.143** |

---

# Precision

Precision measures how many detections predicted as potholes were actually correct.

The final model achieved:

```text
Precision = 56.2%
```

A higher Precision means fewer false-positive pothole detections.

---

# Recall

Recall measures how many of the actual potholes were successfully detected by the model.

The final model achieved:

```text
Recall = 33.2%
```

The lower Recall indicates that the model still misses some potholes.

---

# IoU

Object detection models use **Intersection over Union (IoU)** to measure the overlap between the predicted bounding box and the ground-truth bounding box.

```text
IoU = Intersection Area / Union Area
```

An IoU close to `1.0` represents very accurate bounding-box localization.

---

# mAP@0.50

The model achieved:

```text
mAP@0.50 = 35.8%
```

At this evaluation threshold, a detection is considered spatially acceptable when its predicted bounding box sufficiently overlaps with the ground-truth box at an IoU threshold of `0.50`.

---

# mAP@0.50:0.95

The stricter COCO-style evaluation metric was:

```text
mAP@0.50:0.95 = 14.3%
```

This metric calculates Average Precision at multiple IoU thresholds:

```text
0.50
0.55
0.60
0.65
0.70
0.75
0.80
0.85
0.90
0.95
```

and reports the average.

Therefore, it evaluates bounding-box localization more strictly than `mAP@0.50`.

---

# Precision-Recall Curve

The Precision-Recall curve illustrates the relationship between Precision and Recall.

![Precision Recall Curve](outputs/pothole_yolov8n/PR_curve.png)

A better model attempts to achieve both high Precision and high Recall.

---

# F1-Confidence Curve

The F1 score combines Precision and Recall.

![F1 Confidence Curve](outputs/pothole_yolov8n/F1_curve.png)

This graph is useful for identifying an appropriate confidence threshold for inference.

---

# Precision-Confidence Curve

The Precision-Confidence curve shows how Precision changes as the detection confidence threshold increases.

![Precision Confidence Curve](outputs/pothole_yolov8n/P_curve.png)

Higher confidence thresholds generally result in fewer detections but can improve Precision.

---

# Recall-Confidence Curve

![Recall Confidence Curve](outputs/pothole_yolov8n/R_curve.png)

Increasing the confidence threshold generally decreases Recall because more low-confidence detections are discarded.

---

# Confusion Matrix

The confusion matrix generated during validation is shown below.

![Confusion Matrix](outputs/pothole_yolov8n/confusion_matrix.png)

Since this project contains only one detection class, the matrix mainly represents:

- Correct pothole detections
- Missed potholes
- Background detections incorrectly classified as potholes

---

# Model Weights

Two checkpoints are generated during training:

```text
outputs/pothole_yolov8n/weights/
├── best.pt
└── last.pt
```

`best.pt` is used for final inference because it represents the checkpoint that achieved the best validation performance.

---

# Inference Speed

The final YOLOv8 Nano model achieved approximately:

```text
2.2 ms inference time per image
```

during validation on an:

```text
NVIDIA GeForce GTX 1080 Ti
```

This demonstrates the lightweight and computationally efficient nature of YOLOv8 Nano.

---

# Testing on New Images

After training and validation, the final model was tested on new road images.

Example inference code:

```python
from ultralytics import YOLO

model = YOLO(
    "outputs/pothole_yolov8n/weights/best.pt"
)

results = model.predict(
    source="test_images/images.jpg",
    conf=0.25,
    save=True
)

for result in results:
    print("Number of detected potholes:", len(result.boxes))
```

The model returns:

- Pothole bounding boxes
- Confidence values
- Object class
- Number of detected potholes

---

# Prediction Example 1

The first test prediction is stored in:

```text
runs/detect/predict/
```

If the output image is named `images.jpg`, it can be displayed as:

![Pothole Detection Example 1](runs/detect/predict/images.jpg)

The predicted bounding boxes indicate the regions that YOLOv8 identifies as potholes.

---

# Prediction Example 2

The second prediction was generated in:

```text
runs/detect/predict-2/
```

The original local Windows path was:

```text
D:\Intership\Tasks\Task-12\NNDL\Q2\pothole_yolov8_project_light\runs\detect\predict-2
```

For GitHub and README files, only the relative project path is required:

```text
runs/detect/predict-2/
```

To display the second prediction, use the actual output filename inside this directory:

```markdown
![Pothole Detection Example 2](runs/detect/predict-2/<second_output_image>.jpg)
```

Replace `<second_output_image>.jpg` with the exact filename stored in the `predict-2` directory.

---

# Additional Training Visualizations

Ultralytics automatically generates several useful visualizations during training.

These files are located in:

```text
outputs/pothole_yolov8n/
```

Important visualizations include:

```text
results.png
PR_curve.png
F1_curve.png
P_curve.png
R_curve.png
confusion_matrix.png
```

They are directly embedded in this README to make the model behavior and evaluation results easier to inspect.

---

# Project Structure

```text
pothole_yolov8_project_light/
│
├── train.py
│
├── dataset/
│   └── pothole_dataset_v8/
│       └── pothole.yaml
│
├── outputs/
│   └── pothole_yolov8n/
│       ├── weights/
│       │   └── best.pt
│       │
│       ├── results.png
│       ├── PR_curve.png
│       ├── F1_curve.png
│       ├── P_curve.png
│       ├── R_curve.png
│       └── confusion_matrix.png
│
├── test_images/
│
└── runs/
    └── detect/
        ├── predict/
        └── predict-2/
```

The full training dataset is intentionally excluded from the lightweight exported project because it can be downloaded again using the dataset link provided above.

---

# Installation

Install Ultralytics:

```bash
pip install ultralytics
```

A CUDA-enabled PyTorch installation is recommended when an NVIDIA GPU is available.

---

# Loading the Trained Model

The final trained model can be loaded using:

```python
from ultralytics import YOLO

model = YOLO(
    "outputs/pothole_yolov8n/weights/best.pt"
)
```

---

# Running Inference

To test the model on another road image:

```python
from ultralytics import YOLO

model = YOLO(
    "outputs/pothole_yolov8n/weights/best.pt"
)

results = model.predict(
    source="test_images/new_road_image.jpg",
    conf=0.25,
    save=True
)

for result in results:
    print(
        "Detected potholes:",
        len(result.boxes)
    )
```

---

# Final Results

After 50 training epochs, the fine-tuned YOLOv8 Nano model achieved:

```text
Precision      = 56.2%
Recall         = 33.2%
mAP@0.50       = 35.8%
mAP@0.50:0.95  = 14.3%
```

The final validation was performed on 271 images containing 716 annotated potholes.

The model also achieved approximately:

```text
2.2 ms inference time per image
```

on an NVIDIA GeForce GTX 1080 Ti.

---

# Conclusion

This project demonstrates how a lightweight pretrained YOLOv8 Nano object detector can be adapted to a custom pothole detection problem using transfer learning.

The model successfully learned to detect potholes while maintaining very fast inference.

The final results also indicate that further improvement is possible, particularly in Recall and strict bounding-box localization.

