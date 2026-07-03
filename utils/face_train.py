from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset_faces"
MODEL_DIR = BASE_DIR / "face_model"
MODEL_PATH = MODEL_DIR / "trainer.yml"
LABELS_PATH = MODEL_DIR / "labels.npy"
FACE_SIZE = (200, 200)


def train_model():
    if not DATASET_DIR.exists():
        raise FileNotFoundError("dataset_faces folder was not found.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    label_map = {}

    for label_id, person_dir in enumerate(sorted(DATASET_DIR.iterdir())):
        if not person_dir.is_dir():
            continue

        label_map[label_id] = person_dir.name
        for image_path in sorted(person_dir.glob("*")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(cv2.resize(image, FACE_SIZE))
            labels.append(label_id)

    if not faces:
        raise RuntimeError("No face images were found. Run capture_faces.py first.")

    recognizer.train(faces, np.array(labels))
    MODEL_DIR.mkdir(exist_ok=True)
    recognizer.save(str(MODEL_PATH))
    np.save(str(LABELS_PATH), label_map)
    return len(faces), label_map


if __name__ == "__main__":
    image_count, labels = train_model()
    print(f"Model trained with {image_count} images.")
    print(labels)
