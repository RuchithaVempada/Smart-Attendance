import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DB_NAME = BASE_DIR / "database.db"


def ensure_column(cursor, table_name, column_name, column_type):
    columns = {row[1] for row in cursor.execute(f"PRAGMA table_info({table_name})")}
    if column_name not in columns:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def init_database():
    with sqlite3.connect(DB_NAME) as conn:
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

        ensure_column(cursor, "attendance", "event_type", "TEXT")
        ensure_column(cursor, "attendance", "status", "TEXT")
        ensure_column(cursor, "attendance", "timestamp", "TEXT")
        ensure_column(cursor, "attendance", "confidence", "REAL")
        ensure_column(cursor, "attendance", "captured_image", "TEXT")


if __name__ == "__main__":
    init_database()
    print("Database is ready.")
