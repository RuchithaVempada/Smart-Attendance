from pathlib import Path
import sqlite3

import cv2


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_faces"
DB_NAME = BASE_DIR / "database.db"
FACE_SIZE = (200, 200)


def save_student(roll_number, name, department):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                dept TEXT,
                qr TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO students (id, name, dept, qr)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                dept = excluded.dept
            """,
            (int(roll_number), name, department, ""),
        )


def capture_faces():
    roll_number = input("Enter roll number: ").strip()
    name = input("Enter name: ").strip()
    department = input("Enter department/class: ").strip() or "Smart Attendance"

    if not roll_number.isdigit() or not name:
        raise ValueError("Roll number must be numeric and name cannot be empty.")

    folder_name = f"{roll_number}_{name.lower().replace(' ', '_')}"
    student_dir = DATASET_DIR / folder_name
    student_dir.mkdir(parents=True, exist_ok=True)
    save_student(roll_number, name.title(), department)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the camera.")

    count = 0
    print("Collecting face images. Press Esc to stop.")

    try:
        while count < 60:
            ok, frame = camera.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                count += 1
                face = cv2.resize(gray[y : y + h, x : x + w], FACE_SIZE)
                cv2.imwrite(str(student_dir / f"{count}.jpg"), face)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 135, 84), 2)
                if count >= 60:
                    break

            cv2.imshow("Enroll Face", frame)
            if cv2.waitKey(1) == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Enrollment complete. Saved {count} images to {student_dir}.")
    print("Run: .venv\\Scripts\\python.exe utils\\face_train.py")


if __name__ == "__main__":
    capture_faces()
