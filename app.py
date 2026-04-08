import base64
import io
import json
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, Form
from fastapi.responses import JSONResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import face_recognition

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "attendance.db"
IMAGE_DIR = BASE_DIR / "static" / "employee_photos"
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.48"))
FACE_DUPLICATE_THRESHOLD = float(os.getenv("FACE_DUPLICATE_THRESHOLD", "0.42"))

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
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

init_db()

def decode_data_url(data_url):
    if "," not in data_url:
        raise ValueError("Invalid image data.")
    _, encoded = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")

def build_face_encoding(image):
    scaled_image = image.copy()
    scaled_image.thumbnail((500, 500))
    image_array = np.array(scaled_image)
    locations = face_recognition.face_locations(image_array, model="hog")
    if len(locations) != 1:
        raise ValueError("Exactly one face must be visible.")
    encoding = face_recognition.face_encodings(image_array, locations)[0]
    return encoding.astype(np.float64)

def crop_to_face_frame(image):
    width, height = image.size
    crop_size = min(width, height)
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    return image.crop((left, top, left + crop_size, top + crop_size))

def save_employee_photo(image, employee_code):
    safe_code = "".join(char for char in employee_code if char.isalnum() or char in "-_")
    filename = f"{safe_code}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    output_path = IMAGE_DIR / filename
    image.save(output_path, format="JPEG", quality=92)
    return str(Path("employee_photos") / filename)

def serialize_encoding(encoding):
    return encoding.tobytes()

def deserialize_encoding(blob):
    return np.frombuffer(blob, dtype=np.float64)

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
    in_time, out_time = None, None
    for row in rows:
        if row["status"] in {"IN"} and not in_time:
            in_time = row["marked_at"]
        if row["status"] == "OUT" and not out_time:
            out_time = row["marked_at"]
    fmt = lambda x: datetime.strptime(x, "%Y-%m-%d %H:%M:%S").strftime("%I:%M %p") if x else None
    return {"in_time": in_time, "out_time": out_time, "in_time_display": fmt(in_time), "out_time_display": fmt(out_time)}

def employee_to_dict(row):
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "position": row["position"],
        "employee_code": row["employee_code"],
        "photo_path": row["photo_path"],
        "created_at": row["created_at"],
    }

def get_dashboard_data():
    with get_connection() as conn:
        employee_count = conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
        attendance_count = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        today_in_count = conn.execute("SELECT COUNT(*) FROM attendance WHERE date(marked_at) = date('now', 'localtime') AND status = 'IN'").fetchone()[0]
        today_out_count = conn.execute("SELECT COUNT(*) FROM attendance WHERE date(marked_at) = date('now', 'localtime') AND status = 'OUT'").fetchone()[0]
        
        recent_logs = conn.execute(
            """
            SELECT a.marked_at, a.status, e.full_name, e.position, e.employee_code, e.photo_path
            FROM attendance a JOIN employees e ON e.id = a.employee_id
            ORDER BY a.marked_at DESC LIMIT 8
            """
        ).fetchall()
        
        employees = conn.execute("SELECT * FROM employees ORDER BY created_at DESC").fetchall()
        profiles = []
        for emp in employees:
            profile = employee_to_dict(emp)
            profile.update(summarize_attendance_logs(get_today_attendance_logs(conn, emp["id"])))
            present = conn.execute("SELECT COUNT(DISTINCT date(marked_at)) FROM attendance WHERE employee_id = ? AND strftime('%Y-%m', marked_at) = strftime('%Y-%m', 'now', 'localtime')", (emp["id"],)).fetchone()[0]
            profile["days_present"] = present
            profile["days_absent"] = max(0, datetime.now().day - present)
            profiles.append(profile)

        now = datetime.now()
        labels, counts, points = [], [], []
        for offset in range(6, -1, -1):
            h = now - timedelta(hours=offset)
            labels.append(h.strftime("%I %p").lstrip("0"))
            counts.append(conn.execute("SELECT COUNT(*) FROM attendance WHERE strftime('%Y-%m-%d %H', marked_at) = ?", (h.strftime("%Y-%m-%d %H"),)).fetchone()[0])
        max_count = max(counts) if any(counts) else 1
        for i, c in enumerate(counts):
            points.append(f"{30 + (i * 100)},{220 - ((c / max_count) * 150)}")

    recent_logs_view = [
        {
            "full_name": r["full_name"], "position": r["position"], "employee_code": r["employee_code"],
            "photo_path": r["photo_path"], "status": "IN" if r["status"] == "ALREADY_MARKED" else r["status"],
            "marked_at": r["marked_at"], "marked_at_display": datetime.strptime(r["marked_at"], "%Y-%m-%d %H:%M:%S").strftime("%d %b %Y, %I:%M %p")
        } for r in recent_logs
    ]

    return {
        "employee_count": employee_count, "attendance_count": attendance_count, "today_logs": today_in_count + today_out_count,
        "today_in_count": today_in_count, "today_out_count": today_out_count,
        "recent_logs": recent_logs_view, "employee_profiles": profiles,
        "traffic_chart": {"labels": labels, "counts": counts, "polyline": " ".join(points)}
    }

@app.get("/", response_class=HTMLResponse)
async def attendance_page(request: Request):
    return templates.TemplateResponse(request=request, name="attendance.html", context={"request": request})

@app.get("/login", response_class=HTMLResponse)
async def login_get(request: Request):
    return templates.TemplateResponse(request=request, name="login.html", context={"request": request})

@app.post("/login", response_class=HTMLResponse)
async def login_post(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == "admin" and password == "admin":
        r = RedirectResponse(url="/admin", status_code=302)
        r.set_cookie(key="admin_session", value="true", httponly=True)
        return r
    return templates.TemplateResponse(request=request, name="login.html", context={"request": request, "error": "Invalid username or password"})

@app.get("/logout")
async def logout():
    r = RedirectResponse(url="/", status_code=302)
    r.delete_cookie("admin_session")
    return r

@app.get("/admin", response_class=HTMLResponse)
async def admin_dashboard(request: Request):
    if request.cookies.get("admin_session") != "true":
        return RedirectResponse(url="/login")
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request, **get_dashboard_data()})

@app.get("/admin/register", response_class=HTMLResponse)
async def register_page(request: Request):
    if request.cookies.get("admin_session") != "true":
        return RedirectResponse(url="/login")
    return templates.TemplateResponse(request=request, name="register.html", context={"request": request})

@app.post("/api/register")
def register_employee(data: dict):
    if not (data and data.get("photo_data")):
        return JSONResponse(content={"ok": False, "message": "Live photo required"}, status_code=400)
    try:
        img = crop_to_face_frame(decode_data_url(data["photo_data"]))
        enc = build_face_encoding(img)
        path = save_employee_photo(img, data["employee_code"].strip())
        
        with get_connection() as conn:
            for emp in conn.execute("SELECT full_name, employee_code, face_encoding FROM employees").fetchall():
                if emp["face_encoding"]:
                    known_enc = deserialize_encoding(emp["face_encoding"])
                    if known_enc.size == 128:
                        if face_recognition.face_distance([known_enc], enc)[0] <= FACE_DUPLICATE_THRESHOLD:
                            return JSONResponse(content={"ok": False, "message": f"Duplicate detected for {emp['full_name']}."}, status_code=409)

            c = conn.execute(
                "INSERT INTO employees (full_name, position, employee_code, photo_path, face_encoding, created_at) VALUES (?,?,?,?,?,?)",
                (data["full_name"].strip(), data["position"].strip(), data["employee_code"].strip(), path, serialize_encoding(enc), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
            return JSONResponse(content={"ok": True, "message": "Registered."})
    except sqlite3.IntegrityError:
        return JSONResponse(content={"ok": False, "message": "Employee ID already exists."}, status_code=400)
    except Exception as exc:
        return JSONResponse(content={"ok": False, "message": str(exc)}, status_code=400)

@app.post("/api/verify")
def verify_employee(data: dict):
    if not (data and data.get("photo_data")):
        return JSONResponse(content={"ok": False, "message": "Live photo required."}, status_code=400)
    try:
        img = crop_to_face_frame(decode_data_url(data["photo_data"]))
        unknown_enc = build_face_encoding(img)
    except Exception as exc:
        return JSONResponse(content={"ok": False, "message": str(exc)}, status_code=400)

    best_match, best_score = None, None
    with get_connection() as conn:
        employees = conn.execute("SELECT * FROM employees").fetchall()
        if not employees:
            return JSONResponse(content={"ok": False, "message": "No employees registered."}, status_code=404)

        if employees:
            valid_encs = []
            valid_employees = []
            for e in employees:
                if e["face_encoding"]:
                    enc = deserialize_encoding(e["face_encoding"])
                    if enc.size == 128:
                        valid_encs.append(enc)
                        valid_employees.append(e)

            if not valid_encs:
                return JSONResponse(content={"ok": False, "message": "No valid face data found in database."}, status_code=404)

            distances = face_recognition.face_distance(valid_encs, unknown_enc)
            for e, dist in zip(valid_employees, distances):
                if dist <= FACE_MATCH_THRESHOLD:
                    score = 1.0 - dist
                    if not best_score or score > best_score:
                        best_score, best_match = score, e

        if not best_match:
            return JSONResponse(content={"ok": False, "message": "Match failed."}, status_code=404)

        logs = get_today_attendance_logs(conn, best_match["id"])
        summary = summarize_attendance_logs(logs)
        marked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if summary["in_time"] and summary["out_time"]:
            marked_at = summary["out_time"]
            status = "ALREADY_MARKED"
        else:
            status = "OUT" if summary["in_time"] else "IN"
            conn.execute("INSERT INTO attendance (employee_id, marked_at, status) VALUES (?, ?, ?)", (best_match["id"], marked_at, status))
            summary = summarize_attendance_logs(get_today_attendance_logs(conn, best_match["id"]))

    payload = employee_to_dict(best_match)
    payload.update({"verified_at_display": datetime.now().strftime("%d %b %Y, %I:%M %p"), "match_score": round(best_score, 3), "attendance_status": status})
    payload.update({"in_time_display": summary["in_time_display"], "out_time_display": summary["out_time_display"]})
    return JSONResponse(content={"ok": True, "message": "Verified.", "employee": payload})

@app.delete("/api/employees/{employee_id}")
@app.post("/api/employees/{employee_id}/delete")
def delete_employee(employee_id: int):
    with get_connection() as conn:
        e = conn.execute("SELECT photo_path FROM employees WHERE id = ?", (employee_id,)).fetchone()
        if not e:
            return JSONResponse(content={"ok": False, "message": "Not found"}, status_code=404)
        conn.execute("DELETE FROM attendance WHERE employee_id = ?", (employee_id,))
        conn.execute("DELETE FROM employees WHERE id = ?", (employee_id,))
    try:
        (BASE_DIR / "static" / e["photo_path"]).unlink(missing_ok=True)
    except:
        pass
    return JSONResponse(content={"ok": True, "message": "Deleted", "employee_id": employee_id})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=5000, reload=True)
