# Gaze Tracking Test Setup

This directory contains a modular test setup for gaze tracking calculations.

## Files

- **`gaze_calculator.py`** - Core gaze calculation module
  - `GazeCalculator` class with all gaze tracking algorithms
  - Frame decoding from base64 JPEG
  - MediaPipe landmark extraction
  - Compression handling

- **`test_server.py`** - Simple test server
  - Flask + SocketIO server for testing
  - Minimal implementation focused on gaze tracking
  - Runs on port 5001 by default

- **`test.html`** - Test client interface
  - Web-based test page
  - Video capture and frame sending
  - Real-time gaze cursor visualization
  - Configurable parameters (smoothing, distance, JPEG quality)

## Usage

### 1. Start the Test Server

```bash
cd gaze-relay
python test_server.py
```

The server will start on `http://localhost:5001`

### 2. Open the Test Page

Open `test.html` in a web browser (or serve it via a local web server):

```bash
# Option 1: Direct file open (may have CORS issues)
# Just open test.html in browser

# Option 2: Use Python's HTTP server
python -m http.server 8000
# Then open http://localhost:8000/test.html
```

### 3. Configure and Test

1. Adjust server URL if needed (default: `http://localhost:5001`)
2. Configure parameters:
   - **Smoothing**: 1-10 (higher = smoother but slower response)
   - **Screen Distance**: 20-150 cm (distance from screen)
   - **JPEG Quality**: 0.7-1.0 (higher = better quality, larger payload)
3. Click "Start Tracking"
4. Allow camera access
5. Watch the green cursor follow your gaze

## Features

- **Real-time gaze tracking** with visual cursor
- **Configurable compression** (JPEG quality)
- **Frame rate control** (5 FPS default)
- **Diagnostic information** (FPS, frame count, gaze position)
- **Modular design** - gaze calculations separated from server logic

## Integration

To use `gaze_calculator.py` in your main server:

```python
from gaze_calculator import (
    GazeCalculator,
    decode_frame_from_base64,
    extract_landmarks_from_frame
)

# Create calculator
calculator = GazeCalculator()

# Decode frame
frame = decode_frame_from_base64(frame_data)

# Extract landmarks
landmarks = extract_landmarks_from_frame(frame, client=client)

# Calculate gaze
gaze = calculator.calculate_gaze(
    landmarks,
    screen_width=1920,
    screen_height=1080,
    distance=50,
    smoothing=5
)
```

## Troubleshooting

- **No cursor movement**: Check browser console and server logs
- **Camera not working**: Ensure HTTPS or localhost (browser security)
- **Connection issues**: Verify server URL and port
- **Poor tracking**: Try increasing JPEG quality or adjusting distance

