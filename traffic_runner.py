import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
import cv2


def main():


    DATASET_DIR = "tiny_lisa"
    CSV_PATH = os.path.join(DATASET_DIR, "annotations.csv")
    IMAGE_DIR = DATASET_DIR

    YOLO_DIR = "yolo_dataset"

    TRAIN_RATIO = 0.8

    CLASSES = [
        "stop",
        "yield",
        "yieldAhead",
        "signalAhead",
        "merge",
        "pedestrianCrossing",
        "keepRight",
        "speedLimit25",
        "speedLimit35"
    ]

    for split in ["train", "val"]:
        os.makedirs(f"{YOLO_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{YOLO_DIR}/labels/{split}", exist_ok=True)

    df = pd.read_csv(CSV_PATH)

    grouped = df.groupby("filename")
    images = list(grouped.groups.keys())

    train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)


    def convert_box(img_w, img_h, x1, y1, x2, y2):

        x_center = ((x1 + x2) / 2) / img_w
        y_center = ((y1 + y2) / 2) / img_h

        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h

        return x_center, y_center, width, height


    def process_split(image_list, split):

        for img_name in image_list:

            img_path = os.path.join(IMAGE_DIR, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            h, w = img.shape[:2]

            label_lines = []

            rows = grouped.get_group(img_name)

            for _, row in rows.iterrows():

                cls = CLASSES.index(row["class"])

                x_center, y_center, width, height = convert_box(
                    w, h,
                    row["x1"], row["y1"],
                    row["x2"], row["y2"]
                )

                label_lines.append(
                    f"{cls} {x_center} {y_center} {width} {height}"
                )

            label_path = f"{YOLO_DIR}/labels/{split}/{img_name.replace('.png','.txt')}"

            with open(label_path, "w") as f:
                f.write("\n".join(label_lines))

            shutil.copy(
                img_path,
                f"{YOLO_DIR}/images/{split}/{img_name}"
            )


    process_split(train_imgs, "train")
    process_split(val_imgs, "val")

    yaml_text = f"""
path: {YOLO_DIR}

train: images/train
val: images/val

names:
"""

    for i, c in enumerate(CLASSES):
        yaml_text += f"  {i}: {c}\n"

    with open(f"{YOLO_DIR}/data.yaml", "w") as f:
        f.write(yaml_text)

    model = YOLO("yolov8n.pt")

    model.train(
        data=f"{YOLO_DIR}/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8
    )


if __name__ == "__main__":
    main()