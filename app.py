import base64
import io
import json
import os
import shlex
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import face_recognition
except ImportError:  # pragma: no cover
    face_recognition = None


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "attendance.db"
IMAGE_DIR = BASE_DIR / "static" / "employee_photos"
IRIS_IMAGE_DIR = BASE_DIR / "static" / "iris_photos"
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.48"))
IRIS_MATCH_THRESHOLD = float(os.getenv("IRIS_MATCH_THRESHOLD", "0.35"))
FACE_DUPLICATE_THRESHOLD = float(os.getenv("FACE_DUPLICATE_THRESHOLD", "0.42"))
IRIS_DUPLICATE_THRESHOLD = float(os.getenv("IRIS_DUPLICATE_THRESHOLD", "0.22"))
BIOMETRIC_MODE = os.getenv("BIOMETRIC_MODE", "hybrid").strip().lower() or "hybrid"
OSIRIS_MATCH_COMMAND = os.getenv("OSIRIS_MATCH_COMMAND", "").strip()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    IRIS_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS employees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                position TEXT NOT NULL,
                employee_code TEXT NOT NULL UNIQUE,
                photo_path TEXT NOT NULL,
                face_encoding BLOB NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        ensure_employee_column(conn, "iris_photo_path", "TEXT")
        ensure_employee_column(conn, "iris_signature", "BLOB")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id INTEGER NOT NULL,
                marked_at TEXT NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY (employee_id) REFERENCES employees(id)
            )
            """
        )


def ensure_employee_column(conn, column_name, column_type):
    existing_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(employees)").fetchall()
    }
    if column_name not in existing_columns:
        conn.execute(f"ALTER TABLE employees ADD COLUMN {column_name} {column_type}")


init_db()


def decode_data_url(data_url):
    if "," not in data_url:
        raise ValueError("Invalid image data.")
    _, encoded = data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def build_face_encoding(image):
    if face_recognition is None:
        raise RuntimeError(
            "Missing dependency: install the packages from requirements.txt first."
        )

    # The model expects an RGB numpy array and exactly one visible face.
    image_array = np.array(image)
    locations = face_recognition.face_locations(image_array)
    if len(locations) != 1:
        raise ValueError("Exactly one face must be visible in the camera frame.")

    encoding = face_recognition.face_encodings(image_array, locations)[0]
    return encoding.astype(np.float64)


def crop_to_face_frame(image):
    # Keep backend preprocessing aligned with the centered circular capture frame in the browser.
    width, height = image.size
    crop_size = min(width, height)
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    return image.crop((left, top, left + crop_size, top + crop_size))


def get_biometric_mode():
    allowed_modes = {"face", "iris", "hybrid"}
    return BIOMETRIC_MODE if BIOMETRIC_MODE in allowed_modes else "hybrid"


def face_feature_enabled():
    return get_biometric_mode() in {"face", "hybrid"} and face_recognition is not None


def iris_feature_enabled():
    return get_biometric_mode() in {"iris", "hybrid"} and cv2 is not None


def biometric_system_ready():
    return face_feature_enabled() or iris_feature_enabled()


def biometric_status_text():
    capabilities = []
    if face_feature_enabled():
        capabilities.append("face")
    if iris_feature_enabled():
        capabilities.append("iris")
    if not capabilities:
        return "No biometric engine is ready."
    if OSIRIS_MATCH_COMMAND and iris_feature_enabled():
        return f"Active modes: {', '.join(capabilities)} with OSIRIS iris matching enabled."
    return f"Active modes: {', '.join(capabilities)}."


def save_employee_photo(image, employee_code):
    safe_code = "".join(char for char in employee_code if char.isalnum() or char in "-_")
    filename = f"{safe_code or 'employee'}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    relative_path = Path("employee_photos") / filename
    output_path = IMAGE_DIR / filename
    image.save(output_path, format="JPEG", quality=92)
    return str(relative_path)


def save_iris_image(image, employee_code, suffix="iris"):
    safe_code = "".join(char for char in employee_code if char.isalnum() or char in "-_")
    filename = f"{safe_code or 'employee'}_{suffix}_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    relative_path = Path("iris_photos") / filename
    output_path = IRIS_IMAGE_DIR / filename
    image.save(output_path, format="PNG")
    return str(relative_path)


def delete_relative_file(relative_path):
    if not relative_path:
        return
    try:
        (BASE_DIR / "static" / relative_path).unlink(missing_ok=True)
    except OSError:
        pass


def delete_employee_record(employee_id):
    with get_connection() as conn:
        employee = conn.execute(
            "SELECT * FROM employees WHERE id = ?",
            (employee_id,),
        ).fetchone()
        if employee is None:
            return False, "Employee not found."

        conn.execute("DELETE FROM attendance WHERE employee_id = ?", (employee_id,))
        conn.execute("DELETE FROM employees WHERE id = ?", (employee_id,))

    delete_relative_file(employee["photo_path"])
    delete_relative_file(employee["iris_photo_path"] if "iris_photo_path" in employee.keys() else None)
    return True, employee


def serialize_encoding(encoding):
    return encoding.tobytes()


def deserialize_encoding(blob):
    return np.frombuffer(blob, dtype=np.float64)


def serialize_signature(signature):
    if signature is None:
        return None
    return signature.astype(np.float32).tobytes()


def deserialize_signature(blob):
    if not blob:
        return None
    signature = np.frombuffer(blob, dtype=np.float32)
    return signature if signature.size else None


def get_eye_detector():
    if cv2 is None:
        return None

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        return None
    return detector


EYE_DETECTOR = get_eye_detector()


def extract_iris_region(image):
    if EYE_DETECTOR is None:
        raise RuntimeError("OpenCV eye detector is not available for iris detection.")

    image_array = np.array(image)
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    upper_half = gray[: gray.shape[0] // 2, :]
    eyes = EYE_DETECTOR.detectMultiScale(
        upper_half,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(36, 36),
    )
    if len(eyes) == 0:
        raise ValueError("No clear eye detected. Keep the eyes open and look straight at the camera.")

    x, y, width, height = max(eyes, key=lambda eye: eye[2] * eye[3])
    center_x = x + (width // 2)
    center_y = y + (height // 2)
    crop_size = int(max(width, height) * 1.6)
    left = max(center_x - (crop_size // 2), 0)
    top = max(center_y - (crop_size // 2), 0)
    right = min(left + crop_size, image.width)
    bottom = min(top + crop_size, image.height)
    iris_region = image.crop((left, top, right, bottom))
    return iris_region.resize((160, 160))


def build_iris_signature(image):
    iris_array = np.array(image.convert("L").resize((64, 64)))
    if cv2 is not None:
        iris_array = cv2.equalizeHist(iris_array)

    histogram = np.histogram(iris_array, bins=32, range=(0, 256))[0].astype(np.float32)
    histogram /= max(np.linalg.norm(histogram), 1e-6)
    stats = np.array(
        [
            float(iris_array.mean()) / 255.0,
            float(iris_array.std()) / 255.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([histogram, stats]).astype(np.float32)


def compute_signature_distance(signature_a, signature_b):
    if signature_a is None or signature_b is None:
        return None
    return float(np.linalg.norm(signature_a - signature_b))


def detect_duplicate_biometrics(conn, face_encoding, iris_signature):
    duplicate_employee = None
    duplicate_reasons = []

    for employee in conn.execute("SELECT * FROM employees ORDER BY id ASC").fetchall():
        reasons = []

        if face_encoding is not None and employee["face_encoding"]:
            known_encoding = deserialize_encoding(employee["face_encoding"])
            if known_encoding.size:
                face_distance = float(face_recognition.face_distance([known_encoding], face_encoding)[0])
                if face_distance <= FACE_DUPLICATE_THRESHOLD:
                    reasons.append("face")

        if iris_signature is not None and employee["iris_signature"]:
            known_signature = deserialize_signature(employee["iris_signature"])
            iris_distance = compute_signature_distance(known_signature, iris_signature)
            if iris_distance is not None and iris_distance <= IRIS_DUPLICATE_THRESHOLD:
                reasons.append("iris")

        if reasons:
            duplicate_employee = employee
            duplicate_reasons = reasons
            break

    return duplicate_employee, duplicate_reasons


def run_osiris_match(enrolled_path, probe_path):
    if not OSIRIS_MATCH_COMMAND:
        return None

    command = OSIRIS_MATCH_COMMAND.format(enroll=enrolled_path, probe=probe_path)
    result = subprocess.run(
        shlex.split(command),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip() or "Unknown OSIRIS error."
        raise RuntimeError(f"OSIRIS match command failed: {stderr}")

    payload = json.loads((result.stdout or "").strip() or "{}")
    if "distance" in payload:
        distance = float(payload["distance"])
        score = max(0.0, 1.0 - distance)
        matched = distance <= IRIS_MATCH_THRESHOLD
    else:
        score = float(payload.get("score", 0.0))
        matched = bool(payload.get("match", score >= (1.0 - IRIS_MATCH_THRESHOLD)))
        distance = float(payload.get("distance", 1.0 - score))

    return {
        "distance": distance,
        "score": score,
        "matched": matched,
    }


def employee_to_dict(row):
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "position": row["position"],
        "employee_code": row["employee_code"],
        "photo_path": row["photo_path"],
        "iris_photo_path": row["iris_photo_path"] if "iris_photo_path" in row.keys() else None,
        "created_at": row["created_at"],
    }


def format_display_time(value):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%I:%M %p")
    except ValueError:
        return value


def format_display_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return value


def describe_active_biometric_method(face_used, iris_used):
    methods = []
    if face_used:
        methods.append("face")
    if iris_used:
        methods.append("iris")
    return "+".join(methods) if methods else "unknown"


def clean_employee_value(value, field_name, max_length=120):
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError(f"{field_name} is required.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} is too long.")
    return cleaned


def get_today_attendance_logs(conn, employee_id):
    return conn.execute(
        """
        SELECT marked_at, status
        FROM attendance
        WHERE employee_id = ? AND date(marked_at) = date('now', 'localtime')
        ORDER BY marked_at ASC
        """,
        (employee_id,),
    ).fetchall()


def summarize_attendance_logs(rows):
    in_time = None
    out_time = None

    for row in rows:
        if row["status"] in {"IN", "VERIFIED", "ALREADY_VERIFIED"} and not in_time:
            in_time = row["marked_at"]
        if row["status"] == "OUT" and not out_time:
            out_time = row["marked_at"]

    return {
        "in_time": in_time,
        "out_time": out_time,
        "in_time_display": format_display_time(in_time),
        "out_time_display": format_display_time(out_time),
    }


def build_dashboard_chart_points(conn):
    now = datetime.now()
    labels = []
    counts = []

    for offset in range(6, -1, -1):
        hour = now - timedelta(hours=offset)
        hour_key = hour.strftime("%Y-%m-%d %H")
        labels.append(hour.strftime("%I %p").lstrip("0"))
        count = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE strftime('%Y-%m-%d %H', marked_at) = ?
            """,
            (hour_key,),
        ).fetchone()[0]
        counts.append(count)

    max_count = max(counts) if any(counts) else 1
    points = []
    for index, count in enumerate(counts):
        x = 30 + (index * 100)
        y = 220 - ((count / max_count) * 150 if max_count else 0)
        points.append(f"{x},{y:.1f}")

    return {
        "labels": labels,
        "counts": counts,
        "polyline": " ".join(points),
    }


def get_dashboard_data():
    with get_connection() as conn:
        employee_count = conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
        attendance_count = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        today_logs = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE date(marked_at) = date('now', 'localtime')
            """
        ).fetchone()[0]
        today_in_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE date(marked_at) = date('now', 'localtime') AND status IN ('IN', 'VERIFIED', 'ALREADY_VERIFIED')
            """
        ).fetchone()[0]
        today_out_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE date(marked_at) = date('now', 'localtime') AND status = 'OUT'
            """
        ).fetchone()[0]
        recent_logs = conn.execute(
            """
            SELECT attendance.marked_at, attendance.status, employees.full_name, employees.position,
                   employees.employee_code, employees.photo_path
            FROM attendance
            JOIN employees ON employees.id = attendance.employee_id
            ORDER BY attendance.marked_at DESC
            LIMIT 8
            """
        ).fetchall()
        employees = conn.execute(
            """
            SELECT id, full_name, position, employee_code, photo_path, created_at
            FROM employees
            ORDER BY created_at DESC
            """
        ).fetchall()

        employee_profiles = []
        for employee in employees:
            profile = employee_to_dict(employee)
            profile.update(summarize_attendance_logs(get_today_attendance_logs(conn, employee["id"])))
            employee_profiles.append(profile)

        traffic_chart = build_dashboard_chart_points(conn)

    recent_logs_view = []
    for row in recent_logs:
        normalized_status = "IN" if row["status"] in {"VERIFIED", "ALREADY_VERIFIED"} else row["status"]
        recent_logs_view.append(
            {
                "full_name": row["full_name"],
                "position": row["position"],
                "employee_code": row["employee_code"],
                "photo_path": row["photo_path"],
                "status": normalized_status,
                "marked_at": row["marked_at"],
                "marked_at_display": format_display_date(row["marked_at"]),
            }
        )

    return {
        "employee_count": employee_count,
        "attendance_count": attendance_count,
        "today_logs": today_logs,
        "today_in_count": today_in_count,
        "today_out_count": today_out_count,
        "recent_logs": recent_logs_view,
        "employee_profiles": employee_profiles,
        "traffic_chart": traffic_chart,
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        face_ready=biometric_system_ready(),
        biometric_status=biometric_status_text(),
        **get_dashboard_data(),
    )


@app.route("/register")
def register_page():
    return render_template(
        "register.html",
        face_ready=biometric_system_ready(),
        biometric_status=biometric_status_text(),
    )


@app.route("/attendance")
def attendance_page():
    return render_template(
        "attendance.html",
        face_ready=biometric_system_ready(),
        biometric_status=biometric_status_text(),
    )


@app.post("/api/register")
def register_employee():
    data = request.get_json(silent=True) or {}
    photo_data = data.get("photo_data")

    if not photo_data:
        return jsonify({"ok": False, "message": "All fields and the live photo are required."}), 400

    try:
        if not biometric_system_ready():
            raise RuntimeError("No biometric engine is ready. Install face-recognition or enable OpenCV iris detection.")

        full_name = clean_employee_value(data.get("full_name"), "Full name")
        position = clean_employee_value(data.get("position"), "Position")
        employee_code = clean_employee_value(data.get("employee_code"), "Employee ID", max_length=40)
        image = crop_to_face_frame(decode_data_url(photo_data))
        photo_path = save_employee_photo(image, employee_code)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        face_encoding_bytes = b""
        face_encoding = None
        iris_photo_path = None
        iris_signature_bytes = None
        iris_signature = None

        if face_feature_enabled():
            face_encoding = build_face_encoding(image)
            face_encoding_bytes = serialize_encoding(face_encoding)

        if iris_feature_enabled():
            iris_region = extract_iris_region(image)
            iris_photo_path = save_iris_image(iris_region, employee_code)
            iris_signature = build_iris_signature(iris_region)
            iris_signature_bytes = serialize_signature(iris_signature)

        if not face_encoding_bytes and not iris_signature_bytes:
            raise RuntimeError("Registration could not extract any biometric features from the live image.")
    except Exception as exc:
        return jsonify({"ok": False, "message": str(exc)}), 400

    try:
        with get_connection() as conn:
            duplicate_employee, duplicate_reasons = detect_duplicate_biometrics(
                conn,
                face_encoding,
                iris_signature,
            )
            if duplicate_employee is not None:
                delete_relative_file(photo_path)
                delete_relative_file(iris_photo_path)
                matched_by = " and ".join(duplicate_reasons)
                return (
                    jsonify(
                        {
                            "ok": False,
                            "message": (
                                f"Duplicate biometric detected. This {matched_by} sample already belongs to "
                                f"{duplicate_employee['full_name']} ({duplicate_employee['employee_code']})."
                            ),
                        }
                    ),
                    409,
                )

            cursor = conn.execute(
                """
                INSERT INTO employees (
                    full_name, position, employee_code, photo_path, face_encoding,
                    iris_photo_path, iris_signature, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    full_name,
                    position,
                    employee_code,
                    photo_path,
                    face_encoding_bytes,
                    iris_photo_path,
                    iris_signature_bytes,
                    created_at,
                ),
            )
            employee_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        delete_relative_file(photo_path)
        delete_relative_file(iris_photo_path)
        return jsonify({"ok": False, "message": "Employee ID already exists."}), 400

    return jsonify(
        {
            "ok": True,
            "message": "Employee registered successfully.",
            "employee": {
                "id": employee_id,
                "full_name": full_name,
                "position": position,
                "employee_code": employee_code,
                "photo_path": photo_path,
                "iris_photo_path": iris_photo_path,
                "biometric_method": describe_active_biometric_method(
                    bool(face_encoding_bytes),
                    bool(iris_signature_bytes),
                ),
            },
        }
    )


@app.post("/api/verify")
def verify_employee():
    data = request.get_json(silent=True) or {}
    photo_data = data.get("photo_data")

    if not photo_data:
        return jsonify({"ok": False, "message": "Live photo is required for verification."}), 400

    if not biometric_system_ready():
        return jsonify({"ok": False, "message": "No biometric engine is ready for verification."}), 503

    try:
        image = crop_to_face_frame(decode_data_url(photo_data))
        unknown_face_encoding = build_face_encoding(image) if face_feature_enabled() else None
        probe_iris_region = extract_iris_region(image) if iris_feature_enabled() else None
        probe_iris_signature = (
            build_iris_signature(probe_iris_region) if probe_iris_region is not None else None
        )
    except Exception as exc:
        return jsonify({"ok": False, "message": str(exc)}), 400

    best_match = None
    best_score = None
    best_face_score = None
    best_iris_score = None
    probe_iris_temp_path = None

    try:
        if probe_iris_region is not None and OSIRIS_MATCH_COMMAND:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                probe_iris_region.save(temp_file.name, format="PNG")
                probe_iris_temp_path = temp_file.name

        with get_connection() as conn:
            employees = conn.execute("SELECT * FROM employees").fetchall()

            if not employees:
                return jsonify({"ok": False, "message": "No employees registered yet."}), 404

            for employee in employees:
                face_score = None
                iris_score = None
                face_matched = False
                iris_matched = False

                if face_feature_enabled() and employee["face_encoding"]:
                    known_encoding = deserialize_encoding(employee["face_encoding"])
                    if known_encoding.size:
                        face_distance = float(
                            face_recognition.face_distance([known_encoding], unknown_face_encoding)[0]
                        )
                        face_score = max(0.0, 1.0 - face_distance)
                        face_matched = face_distance <= FACE_MATCH_THRESHOLD

                if iris_feature_enabled() and employee["iris_signature"]:
                    if OSIRIS_MATCH_COMMAND and employee["iris_photo_path"] and probe_iris_temp_path:
                        enrolled_iris_path = str(BASE_DIR / "static" / employee["iris_photo_path"])
                        iris_result = run_osiris_match(enrolled_iris_path, probe_iris_temp_path)
                        iris_score = iris_result["score"]
                        iris_matched = iris_result["matched"]
                    else:
                        known_signature = deserialize_signature(employee["iris_signature"])
                        iris_distance = compute_signature_distance(known_signature, probe_iris_signature)
                        if iris_distance is not None:
                            iris_score = max(0.0, 1.0 - iris_distance)
                            iris_matched = iris_distance <= IRIS_MATCH_THRESHOLD

                active_scores = [score for score in (face_score, iris_score) if score is not None]
                if not active_scores:
                    continue

                if get_biometric_mode() == "face":
                    candidate_matched = face_matched
                elif get_biometric_mode() == "iris":
                    candidate_matched = iris_matched
                else:
                    enabled_results = []
                    if face_score is not None:
                        enabled_results.append(face_matched)
                    if iris_score is not None:
                        enabled_results.append(iris_matched)
                    candidate_matched = bool(enabled_results) and all(enabled_results)

                if not candidate_matched:
                    continue

                combined_score = float(sum(active_scores) / len(active_scores))
                if best_score is None or combined_score > best_score:
                    best_score = combined_score
                    best_face_score = face_score
                    best_iris_score = iris_score
                    best_match = employee

            if best_match is None or best_score is None:
                return jsonify(
                    {"ok": False, "message": "Biometric match failed. Keep the eyes visible and try again."}
                ), 404

            attendance_logs = get_today_attendance_logs(conn, best_match["id"])
            attendance_summary = summarize_attendance_logs(attendance_logs)
            if attendance_summary["in_time"] and attendance_summary["out_time"]:
                marked_at = attendance_summary["out_time"]
                status = "ALREADY_MARKED"
            else:
                marked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                status = "OUT" if attendance_summary["in_time"] else "IN"
                conn.execute(
                    "INSERT INTO attendance (employee_id, marked_at, status) VALUES (?, ?, ?)",
                    (best_match["id"], marked_at, status),
                )
                attendance_logs = get_today_attendance_logs(conn, best_match["id"])
                attendance_summary = summarize_attendance_logs(attendance_logs)
    finally:
        if probe_iris_temp_path:
            try:
                os.unlink(probe_iris_temp_path)
            except OSError:
                pass

    payload = employee_to_dict(best_match)
    payload["verified_at"] = marked_at
    payload["verified_at_display"] = format_display_date(marked_at)
    payload["match_score"] = round(best_score, 3)
    payload["face_score"] = round(best_face_score, 3) if best_face_score is not None else None
    payload["iris_score"] = round(best_iris_score, 3) if best_iris_score is not None else None
    payload["biometric_method"] = describe_active_biometric_method(
        best_face_score is not None,
        best_iris_score is not None,
    )
    payload["attendance_status"] = status
    payload["in_time"] = attendance_summary["in_time"]
    payload["out_time"] = attendance_summary["out_time"]
    payload["in_time_display"] = attendance_summary["in_time_display"]
    payload["out_time_display"] = attendance_summary["out_time_display"]

    return jsonify({"ok": True, "message": "Attendance verified successfully.", "employee": payload})


def delete_employee_response(employee_id):
    deleted, payload = delete_employee_record(employee_id)
    if not deleted:
        return jsonify({"ok": False, "message": payload}), 404

    return jsonify(
        {
            "ok": True,
            "message": f"Removed employee {payload['full_name']} successfully.",
            "employee_id": employee_id,
        }
    )


@app.delete("/api/employees/<int:employee_id>")
def delete_employee(employee_id):
    return delete_employee_response(employee_id)


@app.post("/api/employees/<int:employee_id>/delete")
def delete_employee_post(employee_id):
    return delete_employee_response(employee_id)


@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify({"ok": False, "message": "Image payload is too large."}), 413


if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("FLASK_PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "").lower() == "true",
        use_reloader=False,
    )
