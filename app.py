import base64
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, session, url_for


BASE_DIR = Path(__file__).resolve().parent
DB_NAME = BASE_DIR / "database.db"
DATASET_DIR = BASE_DIR / "dataset_faces"
MODEL_PATH = BASE_DIR / "face_model" / "trainer.yml"
LABELS_PATH = BASE_DIR / "face_model" / "labels.npy"
CAPTURE_DIR = BASE_DIR / "static" / "attendance_captures"
FACE_THRESHOLD = 85.0
MODEL_UNAVAILABLE_MESSAGE = "System under maintenance: Face model not trained yet."
CV2_ERROR = getattr(cv2, "error", RuntimeError)

app = Flask(__name__)
app.secret_key = os.environ.get("SMART_ATTENDANCE_SECRET", "smart_attendance_local_secret")


class FaceModelUnavailable(RuntimeError):
    pass


def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def table_columns(cursor, table_name):
    return {row[1] for row in cursor.execute(f"PRAGMA table_info({table_name})")}


def parse_student_folder(folder_name):
    roll, _, raw_name = folder_name.partition("_")
    if not roll or not roll.isdigit():
        return None
    name = raw_name.replace("_", " ").strip().title() or f"Student {roll}"
    return roll, name


def dataset_students():
    if not DATASET_DIR.exists():
        return []

    students = []
    for folder in sorted(DATASET_DIR.iterdir()):
        if folder.is_dir():
            parsed = parse_student_folder(folder.name)
            if parsed:
                students.append(parsed)
    return students


def init_db():
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                dept TEXT,
                qr TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER,
                name TEXT,
                date TEXT,
                time TEXT,
                method TEXT
            )
            """
        )

        student_columns = table_columns(cursor, "students")
        if "dept" not in student_columns:
            cursor.execute("ALTER TABLE students ADD COLUMN dept TEXT")
        if "qr" not in student_columns:
            cursor.execute("ALTER TABLE students ADD COLUMN qr TEXT")

        attendance_columns = table_columns(cursor, "attendance")
        extra_attendance_columns = {
            "event_type": "TEXT",
            "status": "TEXT",
            "timestamp": "TEXT",
            "confidence": "REAL",
            "captured_image": "TEXT",
        }
        for column, column_type in extra_attendance_columns.items():
            if column not in attendance_columns:
                cursor.execute(f"ALTER TABLE attendance ADD COLUMN {column} {column_type}")

        for roll, name in dataset_students():
            cursor.execute(
                """
                INSERT INTO students (id, name, dept, qr)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    dept = COALESCE(students.dept, excluded.dept)
                """,
                (int(roll), name, "Smart Attendance", ""),
            )


def get_student(roll_number):
    if not str(roll_number).isdigit():
        return None
    with get_db() as conn:
        return conn.execute(
            "SELECT id, name, dept FROM students WHERE id = ?",
            (int(roll_number),),
        ).fetchone()


def load_recognizer():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FaceModelUnavailable(MODEL_UNAVAILABLE_MESSAGE)

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(MODEL_PATH))
        labels = np.load(str(LABELS_PATH), allow_pickle=True).item()
    except (AttributeError, OSError, ValueError, CV2_ERROR) as exc:
        raise FaceModelUnavailable(MODEL_UNAVAILABLE_MESSAGE) from exc

    if not isinstance(labels, dict) or not labels:
        raise FaceModelUnavailable(MODEL_UNAVAILABLE_MESSAGE)

    return recognizer, labels


def decode_camera_frame(image_data):
    if not image_data or "," not in image_data:
        raise ValueError("Camera frame was not received.")

    _, encoded = image_data.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    except (AttributeError, CV2_ERROR) as exc:
        raise ValueError("Camera frame could not be decoded.") from exc

    if frame is None:
        raise ValueError("Camera frame could not be decoded.")
    return frame


def detect_largest_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    if len(faces) == 0:
        return None, None

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, (200, 200))
    return face, (x, y, w, h)


def recognize_face(frame):
    face, face_box = detect_largest_face(frame)
    if face is None:
        return None, None, None

    recognizer, labels = load_recognizer()
    label_id, confidence = recognizer.predict(face)
    folder_label = labels.get(label_id)
    if folder_label is None:
        return None, confidence, face_box

    parsed = parse_student_folder(folder_label)
    if not parsed:
        return None, confidence, face_box

    return parsed[0], confidence, face_box


def save_capture(frame, roll_number, event_type, face_box):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{roll_number}_{event_type.lower()}_{timestamp}.jpg"
    relative_path = Path("attendance_captures") / filename
    full_path = CAPTURE_DIR / filename

    if face_box:
        x, y, w, h = face_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 135, 84), 3)

    cv2.imwrite(str(full_path), frame)
    return str(relative_path).replace("\\", "/")


def latest_today_event(cursor, roll_number):
    today = datetime.now().strftime("%Y-%m-%d")
    return cursor.execute(
        """
        SELECT event_type
        FROM attendance
        WHERE student_id = ? AND date = ? AND event_type IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
        """,
        (int(roll_number), today),
    ).fetchone()


def insert_attendance(roll_number, name, event_type, confidence, captured_image):
    now = datetime.now()
    status = "Checked In" if event_type == "ENTRY" else "Checked Out"

    with get_db() as conn:
        cursor = conn.cursor()
        last_event = latest_today_event(cursor, roll_number)

        if event_type == "ENTRY" and last_event and last_event["event_type"] == "ENTRY":
            return None, "Entry is already recorded. Mark exit before another entry."
        if event_type == "EXIT" and (not last_event or last_event["event_type"] == "EXIT"):
            return None, "No open entry was found for today. Mark entry first."

        cursor.execute(
            """
            INSERT INTO attendance (
                student_id, name, date, time, method, event_type, status,
                timestamp, confidence, captured_image
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(roll_number),
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S"),
                "FACE",
                event_type,
                status,
                now.strftime("%Y-%m-%d %H:%M:%S"),
                float(confidence),
                captured_image,
            ),
        )
        record_id = cursor.lastrowid

    return {
        "id": record_id,
        "roll_number": roll_number,
        "name": name,
        "event_type": event_type,
        "status": status,
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "confidence": round(float(confidence), 2),
        "captured_image": captured_image,
    }, None


def attendance_logs(limit=50):
    with get_db() as conn:
        return conn.execute(
            """
            SELECT id, student_id, name, date, time, method, event_type, status,
                   timestamp, confidence, captured_image
            FROM attendance
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def today_summary():
    today = datetime.now().strftime("%Y-%m-%d")
    with get_db() as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        entries = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date = ? AND event_type = 'ENTRY'",
            (today,),
        ).fetchone()[0]
        exits = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date = ? AND event_type = 'EXIT'",
            (today,),
        ).fetchone()[0]
    return {"students": total_students, "entries": entries, "exits": exits}


@app.route("/")
def index():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    roll_number = request.form.get("roll_number", "").strip()
    student = get_student(roll_number)

    if not student:
        return render_template(
            "login.html",
            error="Roll number not found. Enroll the student face first, then train the model.",
            roll_number=roll_number,
        )

    session["student_id"] = str(student["id"])
    session["student_name"] = student["name"]
    session["student_dept"] = student["dept"] or "Smart Attendance"
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():
    if "student_id" not in session:
        return redirect(url_for("index"))

    student = get_student(session["student_id"])
    if not student:
        session.clear()
        return redirect(url_for("index"))

    return render_template(
        "dashboard.html",
        student=student,
        logs=attendance_logs(),
        summary=today_summary(),
    )


@app.route("/api/scan", methods=["POST"])
def scan_attendance():
    payload = request.get_json(silent=True) or {}
    event_type = payload.get("event_type", "ENTRY").upper()
    if event_type not in {"ENTRY", "EXIT"}:
        return jsonify({"status": "error", "message": "Choose either entry or exit attendance."}), 400

    try:
        frame = decode_camera_frame(payload.get("image"))
        matched_roll, confidence, face_box = recognize_face(frame)
    except FaceModelUnavailable as exc:
        return jsonify({"status": "error", "message": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400

    if matched_roll is None:
        return jsonify({"status": "error", "message": "No face detected. Face the camera and try again."}), 400

    if float(confidence) > FACE_THRESHOLD:
        return jsonify({"status": "error", "message": "Face was not clear enough. Improve lighting and try again."}), 400

    student = get_student(matched_roll)
    if not student:
        return jsonify(
            {
                "status": "error",
                "message": "Recognized face is not registered in the attendance database.",
                "matched_roll": matched_roll,
            }
        ), 404

    session["student_id"] = str(student["id"])
    session["student_name"] = student["name"]
    session["student_dept"] = student["dept"] or "Smart Attendance"

    captured_image = save_capture(frame, matched_roll, event_type, face_box)
    record, error = insert_attendance(
        matched_roll,
        student["name"],
        event_type,
        confidence,
        captured_image,
    )
    if error:
        return jsonify({"status": "error", "message": error}), 409

    return jsonify(
        {
            "status": "success",
            "message": f"{record['status']} at {record['timestamp']}",
            "record": record,
            "summary": today_summary(),
        }
    )


@app.route("/attendance")
def attendance():
    return render_template("attendance.html", records=attendance_logs(200))


@app.route("/student")
def student():
    return redirect(url_for("index"))


@app.route("/add_student")
def add_student():
    return render_template("add_student.html", students=dataset_students())


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


init_db()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
