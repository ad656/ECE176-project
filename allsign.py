import os
import cv2
import shutil
from ultralytics import YOLO
from collections import defaultdict

MODEL_PATH = "runs/detect/train7/weights/best.pt"
BASE_INPUT_DIR = "C:/Users/allan/Downloads/input_images"
OUTPUT_DIR = "output_images"

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

print("Model classes:")
print(model.names)


folder_stats = {}
condition_stats = defaultdict(lambda: {"correct": 0, "total": 0})


condition_speed_stats = defaultdict(lambda: {"correct": 0, "total": 0})


LABEL_MAP = {
    "ped": "pedestrianCrossing",
    "keepright": "keepRight",
    "speed35": "speedLimit35",
    "speed25": "speedLimit25",
    "stop": "stop",
    "yield": "yield",
    "yieldahead": "yieldAhead",
    "merge": "merge",
    "signalahead": "signalAhead",
    "lightahead": "signalAhead",
    "light": "signalAhead",
}

SPEED_CLASSES = {"speedLimit25", "speedLimit35"}

def parse_folder(folder_name):
    if "-" in folder_name:
        parts = folder_name.split("-", 1)
    else:
        parts = folder_name.split("_", 1)

    condition = parts[0]
    label = parts[1] if len(parts) > 1 else ""

    return condition, label


for folder in os.listdir(BASE_INPUT_DIR):
    folder_path = os.path.join(BASE_INPUT_DIR, folder)

    if not os.path.isdir(folder_path):
        continue

    condition, raw_label = parse_folder(folder)

    expected_label = LABEL_MAP.get(raw_label, raw_label)

    is_speed_folder = "speed" in raw_label

    total = 0
    correct = 0

    print(f"\nProcessing {folder} → expected: {expected_label}")

    for file in os.listdir(folder_path):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(folder_path, file)
        results = model(img_path)

        detected_labels = set()

        for r in results:
            annotated = r.plot()

       
            out_folder = os.path.join(OUTPUT_DIR, folder)
            os.makedirs(out_folder, exist_ok=True)

            out_path = os.path.join(out_folder, file)
            cv2.imwrite(out_path, annotated)

            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                detected_labels.add(label)

        total += 1

        is_correct = False

        if is_speed_folder:
          
            if len(detected_labels & SPEED_CLASSES) > 0:
                is_correct = True
        else:
            if expected_label in detected_labels:
                is_correct = True

        if is_correct:
            correct += 1
            condition_stats[condition]["correct"] += 1

            if is_speed_folder:
                condition_speed_stats[condition]["correct"] += 1

        condition_stats[condition]["total"] += 1

        if is_speed_folder:
            condition_speed_stats[condition]["total"] += 1

    folder_stats[folder] = {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total > 0 else 0
    }


print("\n==============================")
print(" Per Folder Accuracy")
print("==============================")
for folder, stats in folder_stats.items():
    print(f"{folder}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})")

print("\n==============================")
print(" Per Condition Accuracy")
print("==============================")
for condition, stats in condition_stats.items():
    acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
    print(f"{condition}: {acc:.2%} ({stats['correct']}/{stats['total']})")

print("\n==============================")
print(" Speed Limit Accuracy (Merged)")
print("==============================")
for condition, stats in condition_speed_stats.items():
    acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
    print(f"{condition}_speed: {acc:.2%} ({stats['correct']}/{stats['total']})")