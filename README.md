# Face And Iris Attendance System

This project is a Flask-based biometric attendance app with:

- employee registration
- automatic `IN` / `OUT` attendance logging
- face-based matching when `face_recognition` is installed
- iris extraction from live webcam photos using OpenCV
- optional OSIRIS-backed iris matching through a configurable command hook

## Tech Stack

- Python
- Flask
- SQLite
- HTML, CSS, JavaScript
- OpenCV
- optional `face_recognition`
- optional OSIRIS matcher integration

## Setup

1. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install packages:

```bash
pip install -r requirements.txt
```

3. Choose the biometric mode:

```bash
export BIOMETRIC_MODE=hybrid
```

Allowed values:

- `face`
- `iris`
- `hybrid`

4. Optional: enable OSIRIS iris matching by wiring a command that accepts an enrolled iris image and a probe iris image and prints JSON to stdout.

Expected stdout contract:

```json
{"distance": 0.21}
```

or

```json
{"match": true, "score": 0.88}
```

Example:

```bash
export OSIRIS_MATCH_COMMAND='python3 /absolute/path/to/osiris_wrapper.py --enroll {enroll} --probe {probe}'
```

The app replaces `{enroll}` and `{probe}` with file paths before running the command.

5. Run the app:

```bash
python3 app.py
```

6. Open:

```text
http://127.0.0.1:5000
```

## How Iris Enrollment Works

- the browser captures a live square frame
- the backend crops the upper eye region with OpenCV
- the extracted iris crop is saved in `static/iris_photos/`
- a local iris signature is stored in SQLite
- if `OSIRIS_MATCH_COMMAND` is configured, verification can route iris matching through OSIRIS

## Notes About OSIRIS

This repo now supports OSIRIS integration on the app side, but it does not bundle the native OSIRIS software itself.

OSIRIS commonly runs as a separate executable or Dockerized pipeline with config files and output folders. One public Docker usage example shows invoking `/OSIRIS/src/osiris` with a configuration file and mounted script/data/result directories:

- https://github.com/tohki/iris-osiris

Because OSIRIS deployment varies by machine, this app uses the `OSIRIS_MATCH_COMMAND` hook so you can connect your local OSIRIS installation without rewriting Flask logic.

## Features

### Register Employee

- enter full name
- enter position
- enter employee ID
- capture a live image
- save face data when available
- save iris data when available

### Verify Attendance

- capture a new live image
- verify with face, iris, or both depending on `BIOMETRIC_MODE`
- first successful match marks `IN`
- second successful match marks `OUT`
- later scans show `ALREADY MARKED`

## Notes

- iris extraction works best when the subject is looking straight at the camera with eyes clearly visible
- the database file is `attendance.db`
- face photos are stored in `static/employee_photos/`
- iris crops are stored in `static/iris_photos/`
- if `face_recognition` is unavailable, the app can still run in iris mode if OpenCV is installed
# Urban-Attedance-with-Frontend
