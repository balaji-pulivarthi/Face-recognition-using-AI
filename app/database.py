import sqlite3
import os

DATABASE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sqlite', 'attendance.db')

def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _column_exists(cursor, table_name, column_name):
    cursor.execute(f"PRAGMA table_info({table_name})")
    return any(row[1] == column_name for row in cursor.fetchall())

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create students table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            branch TEXT NOT NULL,
            academic_year TEXT NOT NULL,
            embedding_path TEXT NOT NULL,
            embedding_backend TEXT NOT NULL DEFAULT 'arcface'
        )
    ''')

    if not _column_exists(cursor, "students", "embedding_backend"):
        cursor.execute("ALTER TABLE students ADD COLUMN embedding_backend TEXT NOT NULL DEFAULT 'arcface'")
    
    # Create attendance_logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            roll_number TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT NOT NULL,
            FOREIGN KEY(student_id) REFERENCES students(id)
        )
    ''')
    
    conn.commit()
    conn.close()

if __name__ == '__main__':
    # When run directly, init the database
    init_db()
    print("Database initialized successfully.")
