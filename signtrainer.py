import os
import cv2
from ultralytics import YOLO



MODEL_PATH = "runs/detect/train7/weights/best.pt"

INPUT_DIR = "input_images/cloudy_ped"
OUTPUT_DIR = "output_images"


model = YOLO(MODEL_PATH)

print("Model classes:")
print(model.names)

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(INPUT_DIR):

    if file.lower().endswith((".jpg", ".jpeg", ".png")):

        img_path = os.path.join(INPUT_DIR, file)

        results = model(img_path)

        for r in results:

            annotated = r.plot()

            out_path = os.path.join(OUTPUT_DIR, file)

            cv2.imwrite(out_path, annotated)

            print(f"\nImage: {file}")

            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                label = model.names[cls]

                print(f"Detected: {label} | Confidence: {conf:.2f}")