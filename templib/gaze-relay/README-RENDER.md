# Render Deployment Instructions

## Quick Setup

**Build Command:** (Leave empty - Render will auto-detect Python)

**Start Command:**
```bash
gunicorn --worker-class sync --threads 4 -w 1 --bind 0.0.0.0:$PORT server:app
```

**OR** for development/testing:
```bash
python3 server.py
```

**Root Directory:** `gaze-relay` (if deploying from repo root)

## Optional: MediaPipe Installation

MediaPipe is **optional** but **required for gaze tracking**. If MediaPipe installation fails (common on Python 3.11+), the server will still start but gaze tracking will be disabled.

To try installing MediaPipe manually (if compatible with your Python version):
```bash
pip install mediapipe
```

**Note:** MediaPipe may not be available for Python 3.11+. If installation fails, the server will work but gaze tracking will be disabled until MediaPipe is available.

## Environment Variables

- `PORT` - Automatically set by Render (no need to configure)

## Notes

- The server will start even if OpenCV or MediaPipe fail to install (with limited functionality)
- numpy and opencv-python-headless are large packages and may take 5-10 minutes to install
- Gaze tracking requires MediaPipe for face landmark detection

