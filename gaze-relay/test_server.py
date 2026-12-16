"""
Simple Test Server for Gaze Tracking
Connects to test.html for testing gaze calculations
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import time
from dataclasses import dataclass, field
from typing import Optional

from gaze_calculator import (
    GazeCalculator,
    decode_frame_from_base64,
    extract_landmarks_from_frame,
    HAS_OPENCV,
    HAS_MEDIAPIPE
)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

socketio = SocketIO(
    app,
    async_mode='threading',
    cors_allowed_origins="*",
    ping_timeout=60,
    ping_interval=25,
    max_http_buffer_size=512 * 1024,
    engineio_logger=False,
    logger=False
)


@dataclass
class TestClient:
    """Test client connection"""
    sid: str
    screen_width: int = 1920
    screen_height: int = 1080
    gaze_calculator: Optional[GazeCalculator] = None
    frame_count: int = 0
    connected_at: float = field(default_factory=time.time)


# Simple storage
clients = {}


@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    sid = request.sid
    print(f"✅ Client connected: {sid}")
    clients[sid] = TestClient(sid=sid)
    emit('connected', {'sid': sid})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    sid = request.sid
    print(f"❌ Client disconnected: {sid}")
    if sid in clients:
        del clients[sid]


@socketio.on('init')
def handle_init(data):
    """Initialize client with screen dimensions"""
    sid = request.sid
    if sid not in clients:
        clients[sid] = TestClient(sid=sid)
    
    client = clients[sid]
    client.screen_width = data.get('screenWidth', 1920)
    client.screen_height = data.get('screenHeight', 1080)
    client.gaze_calculator = GazeCalculator()
    
    print(f"📐 Initialized client {sid}: {client.screen_width}x{client.screen_height}")
    emit('initialized', {
        'screenWidth': client.screen_width,
        'screenHeight': client.screen_height
    })


@socketio.on('process_frame')
def handle_process_frame(data):
    """Process video frame and calculate gaze"""
    sid = request.sid
    
    if sid not in clients:
        emit('error', {'error': 'Client not initialized'})
        return
    
    client = clients[sid]
    
    if not client.gaze_calculator:
        emit('error', {'error': 'Gaze calculator not initialized'})
        return
    
    try:
        # Decode frame
        frame_data = data.get('frame')
        if not frame_data:
            return
        
        frame = decode_frame_from_base64(frame_data)
        if frame is None:
            return
        
        # Extract landmarks
        landmarks = extract_landmarks_from_frame(frame, client=client)
        if not landmarks or len(landmarks) < 468:
            return
        
        # Get parameters
        screen_width = data.get('screenWidth') or client.screen_width
        screen_height = data.get('screenHeight') or client.screen_height
        distance = data.get('distance', 50)
        smoothing = data.get('smoothing', 5)
        
        # Update client screen size if provided
        if data.get('screenWidth') and data.get('screenHeight'):
            client.screen_width = screen_width
            client.screen_height = screen_height
        
        # Get brightness score from client (set during landmark extraction)
        brightness = getattr(client, '_last_brightness', 0.5)
        
        # Calculate gaze
        gaze = client.gaze_calculator.calculate_gaze(
            landmarks,
            screen_width,
            screen_height,
            distance,
            smoothing,
            brightness
        )
        
        # Check if gaze is valid (not None and is a tuple/list)
        if gaze is not None and isinstance(gaze, (tuple, list)) and len(gaze) >= 2:
            client.frame_count += 1
            
            # Extract gaze coordinates and PNP data
            gaze_x = gaze[0]
            gaze_y = gaze[1]
            pnp_data = gaze[2] if len(gaze) > 2 else None
            variations = gaze[3] if len(gaze) > 3 else None
            
            # Send gaze data with PNP information for client calibration
            gaze_response = {
                'x': gaze_x,
                'y': gaze_y,
                'frameCount': client.frame_count
            }
            
            # Include PNP data if available
            if pnp_data:
                gaze_response['pnp'] = pnp_data
            
            # Include variations if available
            if variations:
                gaze_response['variations'] = variations
            
            emit('gaze', gaze_response)
            
            # Log occasionally
            if client.frame_count % 25 == 0 and gaze is not None:
                print(f"📊 Frame {client.frame_count}: gaze=({gaze_x}, {gaze_y})")
    
    except Exception as e:
        print(f"❌ Error processing frame: {e}")
        import traceback
        traceback.print_exc()


@socketio.on('ping')
def handle_ping():
    """Heartbeat"""
    emit('pong')


@app.route('/health')
def health():
    """Health check"""
    return {
        'status': 'ok',
        'clients': len(clients),
        'has_opencv': HAS_OPENCV,
        'has_mediapipe': HAS_MEDIAPIPE
    }


@app.route('/')
def index():
    """API info"""
    return {
        'service': 'Gaze Tracking Test Server',
        'endpoints': {
            'websocket': '/socket.io/',
            'health': '/health'
        }
    }


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    
    print("=" * 70)
    print("GAZE TRACKING TEST SERVER")
    print("=" * 70)
    print(f"SocketIO: http://0.0.0.0:{port}/socket.io/")
    print(f"Health: http://0.0.0.0:{port}/health")
    print(f"OpenCV: {'Available' if HAS_OPENCV else 'Not Available'}")
    print(f"MediaPipe: {'Available' if HAS_MEDIAPIPE else 'Not Available'}")
    print("=" * 70)
    
    socketio.run(
        app,
        host='0.0.0.0',
        port=port,
        debug=False,
        allow_unsafe_werkzeug=True
    )

