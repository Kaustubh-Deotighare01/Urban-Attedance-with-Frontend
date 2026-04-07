const ATTENDANCE_SCAN_INTERVAL_MS = 5000;

// Tracks the automatic attendance scanner so we do not fire overlapping requests.
const verificationState = {
    running: false,
    completed: false,
    lastAttemptAt: 0,
};

async function startCamera(videoId) {
    const video = document.getElementById(videoId);
    if (!video) return null;

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user" },
            audio: false,
        });
        video.srcObject = stream;
        video.muted = true;
        video.setAttribute("muted", "");
        video.setAttribute("autoplay", "");
        video.setAttribute("playsinline", "");
        await video.play().catch(() => null);
        return stream;
    } catch (error) {
        console.error(error);
        alert("Unable to access webcam. Please allow camera permission.");
        return null;
    }
}

function capturePhoto(mode) {
    const video = document.getElementById(`${mode}-video`);
    const canvas = document.getElementById(`${mode}-canvas`);
    const preview = document.getElementById(`${mode}-preview`);

    if (!video || !canvas || !preview) return null;

    // We capture the centered square section so the saved image matches the circular UI frame.
    const sourceWidth = video.videoWidth || 640;
    const sourceHeight = video.videoHeight || 480;
    const squareSize = Math.min(sourceWidth, sourceHeight);
    canvas.width = squareSize;
    canvas.height = squareSize;
    const context = canvas.getContext("2d");
    const sx = (sourceWidth - squareSize) / 2;
    const sy = (sourceHeight - squareSize) / 2;
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(video, sx, sy, squareSize, squareSize, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.92);

    preview.src = dataUrl;
    preview.classList.add("show");
    return dataUrl;
}

function renderRegisterResult(result) {
    const panel = document.getElementById("register-result");
    if (!panel) return;

    panel.hidden = false;
    if (!result.ok) {
        panel.innerHTML = `<p class="status-error">${result.message}</p>`;
        return;
    }

    panel.innerHTML = `
        <div class="verified-mark">REGISTERED</div>
        <div class="employee-card" style="margin-top: 18px;">
            <img src="/static/${result.employee.photo_path}" alt="${result.employee.full_name}">
            <div class="employee-meta">
                <strong>${result.employee.full_name}</strong>
                <span>Auto Increment ID: ${result.employee.id}</span>
                <span>Employee ID: ${result.employee.employee_code}</span>
                <span>Position: ${result.employee.position}</span>
                <span>Biometric Method: ${result.employee.biometric_method || "face"}</span>
            </div>
        </div>
    `;
}

function renderAttendanceResult(result) {
    const panel = document.getElementById("attendance-result");
    if (!panel) return;

    if (!result.ok) {
        panel.innerHTML = `<h3>Verification In Progress</h3><p class="status-error">${result.message}</p>`;
        return;
    }

    const employee = result.employee;
    const isAlreadyMarked = employee.attendance_status === "ALREADY_MARKED";
    const statusLabel = isAlreadyMarked ? "ALREADY MARKED TODAY" : `${employee.attendance_status} MARKED`;
    panel.innerHTML = `
        <div class="verified-mark ${isAlreadyMarked ? "warn" : ""}">${statusLabel}</div>
        <div class="employee-card" style="margin-top: 18px;">
            <img src="/static/${employee.photo_path}" alt="${employee.full_name}">
            <div class="employee-meta">
                <strong>${employee.full_name}</strong>
                <span>Auto Increment ID: ${employee.id}</span>
                <span>Employee ID: ${employee.employee_code}</span>
                <span>Position: ${employee.position}</span>
                <span>Verified At: ${employee.verified_at_display || employee.verified_at}</span>
                <span>In Time: ${employee.in_time_display || "--"}</span>
                <span>Out Time: ${employee.out_time_display || "--"}</span>
                <span>Biometric Method: ${employee.biometric_method || "--"}</span>
                <span>Match Score: ${employee.match_score}</span>
                ${employee.face_score !== null && employee.face_score !== undefined ? `<span>Face Score: ${employee.face_score}</span>` : ""}
                ${employee.iris_score !== null && employee.iris_score !== undefined ? `<span>Iris Score: ${employee.iris_score}</span>` : ""}
            </div>
        </div>
    `;
}

function renderAttendanceWaiting(message) {
    const panel = document.getElementById("attendance-result");
    if (!panel) return;

    panel.innerHTML = `<h3>Scanning Biometrics</h3><p class="status-info">${message}</p>`;
}

async function postJson(url, payload) {
    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    return response.json();
}

async function deleteJson(url) {
    try {
        const response = await fetch(url, {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
        });
        return response.json();
    } catch (error) {
        const fallbackResponse = await fetch(`${url}/delete`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({}),
        });
        return fallbackResponse.json();
    }
}

document.querySelectorAll("[data-capture-for]").forEach((button) => {
    button.addEventListener("click", async () => {
        const mode = button.dataset.captureFor;
        const photoData = capturePhoto(mode);
        if (!photoData) return;

        if (mode === "attendance") {
            const result = await postJson("/api/verify", { photo_data: photoData });
            renderAttendanceResult(result);
        }
    });
});

async function autoVerifyAttendance() {
    const attendanceVideo = document.getElementById("attendance-video");
    if (!attendanceVideo || verificationState.completed || verificationState.running) {
        return;
    }

    if (attendanceVideo.readyState < 2 || !attendanceVideo.videoWidth) {
        return;
    }

    const now = Date.now();
    if (now - verificationState.lastAttemptAt < ATTENDANCE_SCAN_INTERVAL_MS) {
        return;
    }

    verificationState.running = true;
    verificationState.lastAttemptAt = now;
    renderAttendanceWaiting("Trying to verify face and iris automatically...");

    try {
        const photoData = capturePhoto("attendance");
        if (!photoData) {
            return;
        }

        const result = await postJson("/api/verify", { photo_data: photoData });
        if (result.ok) {
            verificationState.completed = true;
            renderAttendanceResult(result);
        } else {
            // Keep the scanner alive so the next 5-second cycle can try again automatically.
            renderAttendanceWaiting(result.message || "Waiting for a clear face and visible eye region inside the frame.");
        }
    } catch (error) {
        console.error(error);
        renderAttendanceWaiting("Camera is active. Waiting to retry biometric verification...");
    } finally {
        verificationState.running = false;
    }
}

const registerForm = document.getElementById("register-form");
if (registerForm) {
    registerForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        // Registration still uses a manual submit so biometric enrollment only happens after the user confirms details.
        const photoData = capturePhoto("register");
        if (!photoData) {
            renderRegisterResult({ ok: false, message: "Please capture a live biometric photo first." });
            return;
        }

        const payload = {
            full_name: document.getElementById("full_name").value.trim(),
            position: document.getElementById("position").value.trim(),
            employee_code: document.getElementById("employee_code").value.trim(),
            photo_data: photoData,
        };

        const result = await postJson("/api/register", payload);
        renderRegisterResult(result);
        if (result.ok) {
            registerForm.reset();
        }
    });
}

document.querySelectorAll("[data-delete-employee]").forEach((button) => {
    button.addEventListener("click", async () => {
        const employeeId = button.dataset.deleteEmployee;
        const employeeName = button.dataset.employeeName || "this employee";
        const confirmed = window.confirm(`Delete ${employeeName}? This will also remove attendance logs and stored biometric images.`);
        if (!confirmed) {
            return;
        }

        button.disabled = true;

        try {
            const result = await deleteJson(`/api/employees/${employeeId}`);
            if (!result.ok) {
                alert(result.message || "Unable to delete employee.");
                button.disabled = false;
                return;
            }

            window.location.reload();
        } catch (error) {
            console.error(error);
            alert("Unable to delete employee right now.");
            button.disabled = false;
        }
    });
});

startCamera("register-video");
startCamera("attendance-video").then((stream) => {
    if (!stream) {
        return;
    }

    renderAttendanceWaiting("Camera is ready. Stand in front of the frame and keep your eyes visible.");
    window.setInterval(autoVerifyAttendance, ATTENDANCE_SCAN_INTERVAL_MS);
});
