"""
High-Performance Gaze Tracking Relay Server (Python)
Based on jsrelay/server.py with optional C++ acceleration
"""

# Suppress TensorFlow warnings before importing anything
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*tensorflow.*')

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from flask_socketio import SocketIO, emit, join_room, leave_room, disconnect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import numpy as np
import secrets
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
import math
import cv2
from threading import Lock, Thread
from collections import deque, defaultdict
from functools import wraps
import hashlib
import json
import os
import base64
import zlib
from pathlib import Path

# Import gaze calculator from module
from gaze_calculator import (
    GazeCalculator,
    extract_landmarks_from_frame,
    get_client_face_mesh,
    decode_frame_from_base64
)

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(32)
CORS(app, resources={r"/*": {"origins": "*"}})

# Rate limiting
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["1000 per hour"],
    storage_uri="memory://"
)

# Initialize SocketIO with threading (works with Python 3.13, no gevent/eventlet needed)
socketio = SocketIO(
    app,
    async_mode='threading',
    cors_allowed_origins="*",
    ping_timeout=60,
    ping_interval=25,
    max_http_buffer_size=512 * 1024,  # 512KB
    engineio_logger=False,
    logger=False
)

# C++ extension not available (removed to reduce build size)
HAS_CPP_EXTENSION = False

# Check if OpenCV is available
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    print("⚠ OpenCV not available - gaze tracking will be limited")

# Check if MediaPipe is available
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
except ImportError:
    HAS_MEDIAPIPE = False
    print("⚠ MediaPipe not available - face detection will be limited")

# Thread-safe storage
sessions_lock = Lock()
tracking_sessions = {}  # key -> TrackingSession
client_connections = {}  # sid -> ClientConnection
connection_rate_limits = defaultdict(lambda: deque(maxlen=100))
rate_limit_lock = Lock()
chat_cooldowns = {}  # sid -> last message time
chat_cooldown_lock = Lock()

# Security
ADMIN_TOKEN = secrets.token_urlsafe(32)
print(f"\n{'='*60}\nADMIN TOKEN: {ADMIN_TOKEN}\n{'='*60}\n")

# Chat history file storage
CHAT_HISTORY_DIR = Path(__file__).parent / "chat_history"
CHAT_HISTORY_DIR.mkdir(exist_ok=True)


def get_chat_history_file(meeting_code: str) -> Path:
    """Get the file path for a meeting's chat history"""
    return CHAT_HISTORY_DIR / f"{meeting_code}.json"


def save_chat_history(meeting_code: str, messages: List[Dict]) -> None:
    """Save chat messages to file"""
    try:
        file_path = get_chat_history_file(meeting_code)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(messages, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[Chat] Error saving chat history to file: {e}")


def load_chat_history(meeting_code: str) -> List[Dict]:
    """Load chat messages from file"""
    try:
        file_path = get_chat_history_file(meeting_code)
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                messages = json.load(f)
                return messages if isinstance(messages, list) else []
    except Exception as e:
        print(f"[Chat] Error loading chat history from file: {e}")
    return []


def delete_chat_history(meeting_code: str) -> None:
    """Delete chat history file when meeting ends"""
    try:
        file_path = get_chat_history_file(meeting_code)
        if file_path.exists():
            file_path.unlink()
            print(f"[Chat] Deleted chat history file for meeting: {meeting_code}")
    except Exception as e:
        print(f"[Chat] Error deleting chat history file: {e}")


@dataclass
class ClientConnection:
    """Individual client connection"""
    sid: str
    role: str  # 'observer', 'tracked', 'creator', 'participant', 'lobby'
    session_key: Optional[str] = None
    user_id: str = field(default_factory=lambda: secrets.token_hex(8))
    display_name: str = ""
    email: str = ""
    is_creator: bool = False
    screen_width: int = 1920
    screen_height: int = 1080
    connected_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    frame_count: int = 0
    gaze_calculator: Optional['GazeCalculator'] = None


@dataclass
class QuestionSession:
    """Active question session"""
    question_id: str
    questioner_sid: str
    questioned_sid: str
    question_text: str
    started_at: float = field(default_factory=time.time)
    active: bool = True


@dataclass
class TrackingSession:
    """Single-key tracking session with multiple tracked users"""
    key: str
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    tracked_clients: Set[str] = field(default_factory=set)  # Set of sids
    observer_sid: Optional[str] = None
    max_tracked: int = 10
    total_frames: int = 0
    lock: Lock = field(default_factory=Lock)
    chat_messages: List[Dict] = field(default_factory=list)
    active_question: Optional[QuestionSession] = None
    lobby_participants: Dict[str, Dict] = field(default_factory=dict)
    admitted_participants: Set[str] = field(default_factory=set)


# GazeCalculator is now imported from gaze_calculator module


def check_rate_limit(sid: str, max_per_second: int = 30) -> bool:
    """Check if connection exceeds rate limit"""
    with rate_limit_lock:
        now = time.time()
        timestamps = connection_rate_limits[sid]
        
        # Remove old timestamps (older than 1 second)
        while timestamps and timestamps[0] < now - 1.0:
            timestamps.popleft()
        
        # Allow if under limit
        if len(timestamps) < max_per_second:
            timestamps.append(now)
            return True
        
        # Over limit
        return False


# SocketIO Event Handlers

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    sid = request.sid
    print(f"Client connected: {sid}")
    
    with sessions_lock:
        # Clean up any stale connection with same sid (shouldn't happen, but be safe)
        if sid in client_connections:
            old_client = client_connections[sid]
            # Clean up old client's state
            if old_client.session_key and old_client.session_key in tracking_sessions:
                session = tracking_sessions[old_client.session_key]
                with session.lock:
                    session.tracked_clients.discard(sid)
                    # Clear observer_sid if this was the observer
                    if session.observer_sid == sid:
                        session.observer_sid = None
                    # Clear active question if this client was involved
                    if session.active_question:
                        if (session.active_question.questioner_sid == sid or 
                            session.active_question.questioned_sid == sid):
                            print(f"[Question] Clearing active question on reconnect: {session.active_question.question_id}")
                            session.active_question = None
        
        # Create new client connection
        client_connections[sid] = ClientConnection(
            sid=sid,
            role='pending'
        )
        
        # Clear rate limit history for fresh start
        if sid in connection_rate_limits:
            connection_rate_limits[sid].clear()
    
    emit('connected', {'sid': sid})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    sid = request.sid
    print(f"Client disconnected: {sid}")
    
    with sessions_lock:
        if sid in client_connections:
            client = client_connections[sid]
            
            # Clear active question if this client was involved
            meeting_code = client.session_key
            if meeting_code and meeting_code in tracking_sessions:
                session = tracking_sessions[meeting_code]
                with session.lock:
                    session.tracked_clients.discard(sid)
                    session.admitted_participants.discard(sid)
                    session.lobby_participants.pop(sid, None)
                    
                    # Clear active question if this client was questioner or questioned
                    if session.active_question:
                        if (session.active_question.questioner_sid == sid or 
                            session.active_question.questioned_sid == sid):
                            print(f"[Question] Clearing active question due to disconnect: {session.active_question.question_id}")
                            session.active_question = None
                    
                    # If session has no more participants, delete chat history file
                    if (len(session.tracked_clients) == 0 and 
                        len(session.admitted_participants) == 0 and 
                        len(session.lobby_participants) == 0 and
                        session.observer_sid is None):
                        print(f"[Chat] No more participants in meeting {meeting_code}, deleting chat history file")
                        delete_chat_history(meeting_code)
                        # Optionally delete the session itself
                        # del tracking_sessions[meeting_code]
            
            del client_connections[sid]
        
        if sid in connection_rate_limits:
            del connection_rate_limits[sid]
        if sid in chat_cooldowns:
            del chat_cooldowns[sid]


@socketio.on('join_lobby')
def handle_join_lobby(data):
    """Join meeting lobby"""
    try:
        sid = request.sid
        meeting_code = data.get('meetingCode')
        user_id = data.get('userId')
        display_name = data.get('displayName', '')
        email = data.get('email', '')
        is_creator = data.get('isCreator', False)
        
        print(f"[Lobby] join_lobby received from {sid}: meeting_code={meeting_code}, user_id={user_id}, is_creator={is_creator}")
        
        if not meeting_code:
            print(f"[Lobby] ❌ Missing meeting code from {sid}")
            emit('error', {'error': 'Missing meeting code'})
            return
        
        with sessions_lock:
            # Clean up duplicate connections: if same user_id already exists in this session, remove old connection
            if user_id:
                for old_sid, old_client in list(client_connections.items()):
                    if (old_sid != sid and 
                        old_client.user_id == user_id and 
                        old_client.session_key == meeting_code):
                        print(f"[Lobby] 🔄 Removing duplicate connection: old_sid={old_sid}, new_sid={sid}, user_id={user_id}")
                        # Clean up old connection from session
                        if meeting_code in tracking_sessions:
                            old_session = tracking_sessions[meeting_code]
                            with old_session.lock:
                                old_session.tracked_clients.discard(old_sid)
                                old_session.lobby_participants.pop(old_sid, None)
                                old_session.admitted_participants.discard(old_sid)
                                if old_session.observer_sid == old_sid:
                                    old_session.observer_sid = None
                        # Remove old connection
                        del client_connections[old_sid]
                        # Disconnect old socket
                        try:
                            socketio.server.disconnect(old_sid)
                        except:
                            pass
            
            if sid not in client_connections:
                client_connections[sid] = ClientConnection(
                    sid=sid,
                    role='lobby'
                )
            
            client = client_connections[sid]
            
            # If client already joined this lobby, skip duplicate join
            if client.session_key == meeting_code and client.role in ['lobby', 'creator']:
                print(f"[Lobby] ⚠️ Client {sid} already in lobby for {meeting_code}, skipping duplicate join")
                if is_creator:
                    emit('lobby_joined', {'isCreator': True, 'admitted': True})
                else:
                    session = tracking_sessions.get(meeting_code)
                    if session and sid in session.admitted_participants:
                        emit('lobby_joined', {'isCreator': False, 'admitted': True})
                    else:
                        emit('lobby_joined', {'isCreator': False, 'admitted': False})
                return
            
            client.session_key = meeting_code
            client.user_id = user_id or client.user_id
            client.display_name = display_name
            client.email = email
            client.is_creator = is_creator
            client.role = 'creator' if is_creator else 'lobby'
            
            # Get or create session
            if meeting_code not in tracking_sessions:
                tracking_sessions[meeting_code] = TrackingSession(key=meeting_code)
                if is_creator:
                    tracking_sessions[meeting_code].observer_sid = sid
                # Load chat history from file if it exists
                loaded_messages = load_chat_history(meeting_code)
                if loaded_messages:
                    tracking_sessions[meeting_code].chat_messages = loaded_messages
                    print(f"[Chat] Loaded {len(loaded_messages)} messages from file for meeting {meeting_code}")
            else:
                # Update observer_sid if creator is reconnecting
                if is_creator:
                    tracking_sessions[meeting_code].observer_sid = sid
            
            session = tracking_sessions[meeting_code]
            
            with session.lock:
                if is_creator:
                    session.admitted_participants.add(sid)
                    join_room(meeting_code)
                    emit('lobby_joined', {
                        'isCreator': True,
                        'admitted': True
                    })
                else:
                    session.lobby_participants[sid] = {
                        'userId': client.user_id,
                        'displayName': display_name,
                        'email': email,
                        'joinedAt': time.time()
                    }
                    join_room(meeting_code)
                    
                    # Notify creator
                    if session.observer_sid:
                        socketio.emit('lobby_request', {
                            'sid': sid,
                            'userId': client.user_id,
                            'displayName': display_name,
                            'email': email
                        }, room=session.observer_sid)
                    
                    emit('lobby_joined', {
                        'isCreator': False,
                        'admitted': False
                    })
            
    except Exception as e:
        print(f"Join lobby error: {e}")
        emit('error', {'error': str(e)})


@socketio.on('participant_joined')
def handle_participant_joined(data):
    """Handle participant joining meeting (set up as tracked)"""
    try:
        sid = request.sid
        meeting_code = data.get('meetingCode')
        screen_width = data.get('screenWidth', 1920)
        screen_height = data.get('screenHeight', 1080)
        user_id = data.get('userId')
        
        print(f"[Participant] participant_joined received from {sid}: meeting_code={meeting_code}, user_id={user_id}")
        
        if not meeting_code:
            print(f"[Participant] ❌ Missing meeting code from {sid}")
            emit('error', {'error': 'Missing meeting code'})
            return
        
        with sessions_lock:
            if sid not in client_connections:
                emit('error', {'error': 'Invalid connection'})
                return
            
            client = client_connections[sid]
            
            # Clean up duplicate connections: if same user_id already exists in this session, remove old connection
            if user_id or client.user_id:
                check_user_id = user_id or client.user_id
                for old_sid, old_client in list(client_connections.items()):
                    if (old_sid != sid and 
                        old_client.user_id == check_user_id and 
                        old_client.session_key == meeting_code and
                        old_client.role in ['tracked', 'participant', 'creator']):
                        print(f"[Participant] 🔄 Removing duplicate tracked connection: old_sid={old_sid}, new_sid={sid}, user_id={check_user_id}")
                        # Clean up old connection from session
                        if meeting_code in tracking_sessions:
                            old_session = tracking_sessions[meeting_code]
                            with old_session.lock:
                                old_session.tracked_clients.discard(old_sid)
                                old_session.admitted_participants.discard(old_sid)
                        # Remove old connection
                        del client_connections[old_sid]
                        # Disconnect old socket
                        try:
                            socketio.server.disconnect(old_sid)
                        except:
                            pass
            
            # Ensure session exists
            if meeting_code not in tracking_sessions:
                tracking_sessions[meeting_code] = TrackingSession(key=meeting_code)
                # Load chat history from file if it exists
                loaded_messages = load_chat_history(meeting_code)
                if loaded_messages:
                    tracking_sessions[meeting_code].chat_messages = loaded_messages
                    print(f"[Chat] Loaded {len(loaded_messages)} messages from file for meeting {meeting_code}")
            
            session = tracking_sessions[meeting_code]
            
            # Check if already registered as tracked participant to avoid duplicates
            if client.session_key == meeting_code and sid in session.tracked_clients:
                print(f"[Participant] ⚠️ Client {sid} already registered as tracked participant, skipping duplicate")
                return
            
            # Update client session key if needed
            if client.session_key != meeting_code:
                # Clean up old session if switching
                if client.session_key and client.session_key in tracking_sessions:
                    old_session = tracking_sessions[client.session_key]
                    with old_session.lock:
                        old_session.tracked_clients.discard(sid)
                        if old_session.observer_sid == sid:
                            old_session.observer_sid = None
                
                client.session_key = meeting_code
            
            # Update user_id if provided
            if user_id:
                client.user_id = user_id
            
            with session.lock:
                # Ensure client is in the room for chat
                join_room(meeting_code)
                
                # Re-register as observer if creator (in case of reconnect)
                if client.is_creator:
                    session.observer_sid = sid
                    print(f"[Participant] Re-registered creator as observer: {sid}")
                
                # Update active question socket IDs if this client reconnected
                if session.active_question:
                    # Update questioner_sid if creator reconnected
                    if client.is_creator:
                        old_questioner_sid = session.active_question.questioner_sid
                        if old_questioner_sid not in client_connections or old_questioner_sid == sid:
                            session.active_question.questioner_sid = sid
                            print(f"[Participant] Updated questioner_sid to {sid} for question {session.active_question.question_id}")
                    
                    # Update questioned_sid if this is the questioned participant
                    questioned_client = None
                    for csid, c in client_connections.items():
                        if c.user_id == client.user_id and c.session_key == meeting_code:
                            questioned_client = c
                            break
                    if questioned_client and questioned_client.sid == sid:
                        old_questioned_sid = session.active_question.questioned_sid
                        if old_questioned_sid not in client_connections or old_questioned_sid == sid:
                            session.active_question.questioned_sid = sid
                            print(f"[Participant] Updated questioned_sid to {sid} for question {session.active_question.question_id}")
                
                # Set up as tracked client for gaze tracking
                if client.role in ['lobby', 'participant', 'creator']:
                    if client.role != 'creator':
                        client.role = 'tracked'
                    client.screen_width = screen_width
                    client.screen_height = screen_height
                    if not client.gaze_calculator:
                        client.gaze_calculator = GazeCalculator()
                    session.tracked_clients.add(sid)
                
                # Add to admitted participants if not already
                session.admitted_participants.add(sid)
                
                # Automatically send chat history to newly joined participant
                if session.chat_messages:
                    emit('chat_history', session.chat_messages)
                    print(f"[Chat] Sent {len(session.chat_messages)} chat messages to newly joined participant {sid}")
                
                # If there's an active question, notify the reconnected client
                if session.active_question:
                    # If this is the questioned participant
                    if session.active_question.questioned_sid == sid:
                        print(f"[Participant] Sending active question to reconnected participant: {sid}")
                        socketio.emit('question_asked', {
                            'questionId': session.active_question.question_id,
                            'question': session.active_question.question_text,
                            'questionerName': 'Creator',
                            'questionedUserId': client.user_id,
                            'questionedSid': sid
                        }, room=sid)
                    
                    # If this is the creator
                    if client.is_creator and session.active_question.questioner_sid == sid:
                        questioned_user_id = None
                        questioned_sid = session.active_question.questioned_sid
                        if questioned_sid in client_connections:
                            questioned_user_id = client_connections[questioned_sid].user_id
                        print(f"[Participant] Sending active question status to reconnected creator: {sid}")
                        emit('question_started', {
                            'questionId': session.active_question.question_id,
                            'questionedSid': questioned_sid,
                            'questionedUserId': questioned_user_id or client.user_id
                        })
            
            # Notify others in the meeting
            socketio.emit('participant_joined', {
                'userId': client.user_id,
                'sid': sid,
                'displayName': client.display_name,
                'email': client.email
            }, room=meeting_code, skip_sid=sid)
        
    except Exception as e:
        print(f"Participant joined error: {e}")
        emit('error', {'error': str(e)})


@socketio.on('process_frame')
def handle_process_frame(data):
    """Process video frame on server - detect face, calculate landmarks, then gaze"""
    sid = request.sid
    
    try:
        with sessions_lock:
            if sid not in client_connections:
                print(f"[Gaze] ⚠️ Frame from unknown client: {sid}")
                return
            
            client = client_connections[sid]
            
            # Track frame count per client (not per request)
            if not hasattr(client, '_frame_count'):
                client._frame_count = 0
                print(f"[Gaze] 🆕 First frame received from {sid}")
            client._frame_count += 1
            
            # Log every 10 frames for debugging (more frequent)
            if client._frame_count % 10 == 0:
                print(f"[Gaze] 📥 Frame {client._frame_count} received from {sid}")
            
            # Log first few frames to confirm handler is being called
            if client._frame_count <= 3:
                print(f"[Gaze] ✅ Handler called! Frame {client._frame_count} from {sid}, data keys: {list(data.keys()) if isinstance(data, dict) else 'not dict'}")
            
            # Allow any client with a session_key (in a meeting)
            if not client.session_key:
                if client._frame_count % 10 == 0:
                    print(f"[Gaze] ⚠️ Client {sid} has no session_key (frame {client._frame_count})")
                return
            
            if client.session_key not in tracking_sessions:
                if client._frame_count % 10 == 0:
                    print(f"[Gaze] ⚠️ Session {client.session_key} not found in tracking_sessions (frame {client._frame_count})")
                return
            
            # Only process gaze during question mode
            session = tracking_sessions[client.session_key]
            if not session.active_question:
                if client._frame_count % 10 == 0:  # More frequent logging
                    print(f"[Gaze] ⚠️ No active question for session {client.session_key} (sid: {sid}, frame {client._frame_count})")
                    print(f"[Gaze] Session state: observer_sid={session.observer_sid}, tracked_clients={list(session.tracked_clients)}")
                return
            
            # Log active question state occasionally
            if client._frame_count % 10 == 0:
                print(f"[Gaze] ✅ Active question exists: questioner_sid={session.active_question.questioner_sid}, questioned_sid={session.active_question.questioned_sid}, observer_sid={session.observer_sid}")
            
            # Check if this client is the questioned participant
            # Handle reconnections by checking both socket ID and user_id
            questioned_sid = session.active_question.questioned_sid
            questioned_client = client_connections.get(questioned_sid)
            questioned_user_id = questioned_client.user_id if questioned_client else None
            
            # Check if this is the questioned participant by user_id (handles reconnections)
            is_questioned_participant = False
            if questioned_sid == sid:
                # Socket ID matches
                is_questioned_participant = True
            elif questioned_user_id and questioned_user_id == client.user_id:
                # User ID matches but socket ID changed (reconnection) - update it
                print(f"[Gaze] 🔄 Socket ID changed for questioned participant: {questioned_sid} -> {sid} (user_id={client.user_id})")
                session.active_question.questioned_sid = sid
                is_questioned_participant = True
            elif client.user_id and session.active_question.questioned_sid not in client_connections:
                # Old socket ID doesn't exist anymore, check if this client is the questioned one
                # Find questioned participant by user_id
                for csid, c in client_connections.items():
                    if c.user_id == client.user_id and c.session_key == client.session_key:
                        if client._frame_count % 30 == 0:
                            print(f"[Gaze] 🔄 Found questioned participant by user_id: {csid} (user_id={client.user_id})")
                        session.active_question.questioned_sid = csid
                        is_questioned_participant = (csid == sid)
                        break
            
            if not is_questioned_participant:
                if client._frame_count % 10 == 0:
                    print(f"[Gaze] ⚠️ Frame from wrong participant: sid={sid} (user_id={client.user_id}) != questioned_sid={session.active_question.questioned_sid}")
                return
            
            # Log that we're processing frames (once per client)
            if not hasattr(client, '_processing_frame_logged'):
                print(f"[Gaze] ✅ Processing frames from questioned participant: {sid}")
                client._processing_frame_logged = True
            
            # Initialize gaze calculator if not present
            if not client.gaze_calculator:
                client.gaze_calculator = GazeCalculator()
                if not client.screen_width:
                    client.screen_width = 1920
                if not client.screen_height:
                    client.screen_height = 1080
        
        # Extract frame data (base64 encoded JPEG)
        # CRITICAL: Compression quality affects iris landmark detection (landmarks 468, 473)
        # - 0.95+ (high): Best accuracy, minimal compression artifacts
        # - 0.85-0.94 (medium): Good accuracy, some artifacts but usually acceptable
        # - 0.70-0.84 (low): May degrade iris detection, test carefully
        # - < 0.70 (very low): Likely to cause tracking issues, not recommended
        # Client can send 'jpegQuality' parameter to override default (0.95)
        frame_data = data.get('frame')
        if not frame_data:
            if not hasattr(client, '_last_no_frame_log') or time.time() - client._last_no_frame_log > 10:
                print(f"[Gaze] ⚠️ No frame data in request from {sid}")
                client._last_no_frame_log = time.time()
            return
        
        # Decode base64 image using the same function as test_server.py for consistency
        try:
            frame = decode_frame_from_base64(frame_data)
            
            if frame is None:
                if not hasattr(client, '_last_decode_fail_log') or time.time() - client._last_decode_fail_log > 5:
                    print(f"[Gaze] ❌ Failed to decode frame image (decode_frame_from_base64 returned None)")
                    client._last_decode_fail_log = time.time()
                return
            
            # Validate frame dimensions match expected size (480x360)
            # Client sends frames at 480x360, but JPEG decompression may yield different dimensions
            # Verify and log if dimensions don't match (compression artifacts shouldn't change size)
            expected_width = 480  # GazeCalculator.FW
            expected_height = 360  # GazeCalculator.FH
            client_width = data.get('width')
            client_height = data.get('height')
            
            if frame.shape[1] != expected_width or frame.shape[0] != expected_height:
                # Log dimension mismatch (shouldn't happen with proper client setup)
                if not hasattr(client, '_last_dimension_mismatch_log') or time.time() - client._last_dimension_mismatch_log > 10:
                    print(f"[Gaze] ⚠️ Frame dimension mismatch: decoded={frame.shape[1]}x{frame.shape[0]}, expected={expected_width}x{expected_height}, client_sent={client_width}x{client_height}")
                    client._last_dimension_mismatch_log = time.time()
            
            # Validate client-sent dimensions match decoded frame
            if client_width and client_height:
                if abs(frame.shape[1] - client_width) > 2 or abs(frame.shape[0] - client_height) > 2:
                    # Allow 2px tolerance for rounding
                    if not hasattr(client, '_last_client_dimension_mismatch_log') or time.time() - client._last_client_dimension_mismatch_log > 10:
                        print(f"[Gaze] ⚠️ Client dimension mismatch: client={client_width}x{client_height}, decoded={frame.shape[1]}x{frame.shape[0]}")
                        client._last_client_dimension_mismatch_log = time.time()
            
            # Log frame decoded successfully (once per client)
            if not hasattr(client, '_frame_decoded_logged'):
                print(f"[Gaze] ✅ Frame decoded successfully: shape={frame.shape}, client_dimensions={client_width}x{client_height}")
                client._frame_decoded_logged = True
        except Exception as e:
            if not hasattr(client, '_last_decode_error_log') or time.time() - client._last_decode_error_log > 5:
                print(f"[Gaze] ❌ Error decoding frame: {e}")
                import traceback
                print(f"[Gaze] Traceback: {traceback.format_exc()}")
                client._last_decode_error_log = time.time()
            return
        
        # Process frame to get landmarks (requires MediaPipe)
        # CRITICAL: Pass client to get per-client MediaPipe instance (prevents crashes)
        # Wrap in try-except to prevent crashes
        try:
            landmarks = extract_landmarks_from_frame(frame, client=client)
        except Exception as e:
            if not hasattr(client, '_last_extract_error_log') or time.time() - client._last_extract_error_log > 10:
                print(f"[Gaze] ❌ Error extracting landmarks for {client.sid}: {e}")
                import traceback
                print(f"[Gaze] Traceback: {traceback.format_exc()}")
                client._last_extract_error_log = time.time()
            return
        
        if not landmarks or len(landmarks) < 468:
            # MediaPipe not available or no face detected - log more frequently for debugging
            if not hasattr(client, '_last_landmark_fail_log') or time.time() - client._last_landmark_fail_log > 3:
                if not HAS_MEDIAPIPE:
                    print(f"[Gaze] ⚠️ MediaPipe not available - cannot process frames")
                elif not landmarks:
                    print(f"[Gaze] ⚠️ No landmarks detected in frame (face not found) - frame size: {frame.shape if frame is not None else 'None'}")
                elif len(landmarks) < 468:
                    print(f"[Gaze] ⚠️ Insufficient landmarks ({len(landmarks)} < 468) - face partially detected")
                client._last_landmark_fail_log = time.time()
            return
        
        # Log successful landmark detection (more frequently to confirm it's working)
        if not hasattr(client, '_last_landmark_success_log') or time.time() - client._last_landmark_success_log > 5:
            print(f"[Gaze] ✅ Landmarks detected: {len(landmarks)} points")
            client._last_landmark_success_log = time.time()
        
        distance = data.get('distance', 50)
        smoothing = data.get('smoothing', 5)
        
        # CRITICAL: Get screen size from frame data (preferred) or use stored client screen size
        # Screen size is essential for accurate gaze projection to screen coordinates
        # Client sends window.screen.width/height which represents the physical screen dimensions
        screen_width = data.get('screenWidth')
        screen_height = data.get('screenHeight')
        
        # Validate screen dimensions are reasonable
        if screen_width and screen_height:
            if screen_width < 100 or screen_width > 7680 or screen_height < 100 or screen_height > 4320:
                # Invalid screen size, use defaults
                if not hasattr(client, '_last_invalid_screen_size_log') or time.time() - client._last_invalid_screen_size_log > 30:
                    print(f"[Gaze] ⚠️ Invalid screen size from client: {screen_width}x{screen_height}, using defaults")
                    client._last_invalid_screen_size_log = time.time()
                screen_width = None
                screen_height = None
        
        # Fallback to stored client screen size or defaults
        if not screen_width or not screen_height:
            screen_width = client.screen_width or 1920
            screen_height = client.screen_height or 1080
        
        # Update client's screen size if provided (in case it changed or wasn't set)
        # This ensures we always have the latest screen dimensions
        if data.get('screenWidth') and data.get('screenHeight'):
            old_width, old_height = client.screen_width, client.screen_height
            client.screen_width = screen_width
            client.screen_height = screen_height
            # Log if screen size changed (e.g., window moved to different monitor)
            if old_width != screen_width or old_height != screen_height:
                if not hasattr(client, '_last_screen_size_change_log') or time.time() - client._last_screen_size_change_log > 10:
                    print(f"[Gaze] 📐 Screen size changed for {client.sid}: {old_width}x{old_height} -> {screen_width}x{screen_height}")
                    client._last_screen_size_change_log = time.time()
            elif client._frame_count % 50 == 0:  # Log occasionally
                print(f"[Gaze] Using screen size for {client.sid}: {screen_width}x{screen_height}")
        
        # Calculate gaze with diagnostic logging
        # Log iris landmark positions for debugging (occasionally)
        # CRITICAL: Iris landmarks (468, 473) are essential for accurate gaze tracking
        # Compression artifacts can blur these small features, reducing sensitivity
        if not hasattr(client, '_last_iris_log') or time.time() - client._last_iris_log > 5:
            iris_left = landmarks[468] if len(landmarks) > 468 else None
            iris_right = landmarks[473] if len(landmarks) > 473 else None
            if iris_left and iris_right:
                # Calculate iris position relative to eye center to detect if compression is affecting detection
                FW, FH = 480, 360  # GazeCalculator frame dimensions
                eye_center_l = {
                    'x': (landmarks[133]['x'] + landmarks[33]['x']) * 0.5,  # inner + outer
                    'y': (landmarks[159]['y'] + landmarks[145]['y']) * 0.5  # top + bottom
                }
                eye_center_r = {
                    'x': (landmarks[362]['x'] + landmarks[263]['x']) * 0.5,
                    'y': (landmarks[386]['y'] + landmarks[374]['y']) * 0.5
                }
                iris_offset_l = {
                    'x': (iris_left['x'] - eye_center_l['x']) * FW,
                    'y': (iris_left['y'] - eye_center_l['y']) * FH
                }
                iris_offset_r = {
                    'x': (iris_right['x'] - eye_center_r['x']) * FW,
                    'y': (iris_right['y'] - eye_center_r['y']) * FH
                }
                # Calculate magnitude of iris movement
                iris_mag_l = np.sqrt(iris_offset_l['x']**2 + iris_offset_l['y']**2)
                iris_mag_r = np.sqrt(iris_offset_r['x']**2 + iris_offset_r['y']**2)
                print(f"[Gaze] 🔍 Iris landmarks - L: ({iris_left['x']:.4f}, {iris_left['y']:.4f}) "
                      f"offset=({iris_offset_l['x']:.1f}, {iris_offset_l['y']:.1f})px mag={iris_mag_l:.1f}px | "
                      f"R: ({iris_right['x']:.4f}, {iris_right['y']:.4f}) "
                      f"offset=({iris_offset_r['x']:.1f}, {iris_offset_r['y']:.1f})px mag={iris_mag_r:.1f}px")
                # Warn if iris movement is very small (likely compression or detection issue)
                if iris_mag_l < 3.0 or iris_mag_r < 3.0:
                    print(f"[Gaze] ⚠️ WARNING: Very small iris movement detected! This may indicate:")
                    print(f"[Gaze]    - Compression artifacts blurring iris (try higher JPEG quality)")
                    print(f"[Gaze]    - MediaPipe iris detection not accurate (check lighting/angle)")
                    print(f"[Gaze]    - User not moving eyes enough (try looking at screen corners)")
            client._last_iris_log = time.time()
        
        # Get brightness score from client (set during landmark extraction)
        brightness = getattr(client, '_last_brightness', 0.5)
        
        # Calculate gaze
        try:
            gaze = client.gaze_calculator.calculate_gaze(
                landmarks,
                screen_width,
                screen_height,
                distance,
                smoothing,
                brightness
            )
        except Exception as e:
            if not hasattr(client, '_last_gaze_calc_error_log') or time.time() - client._last_gaze_calc_error_log > 5:
                print(f"[Gaze] ❌ Error calculating gaze: {e}")
                client._last_gaze_calc_error_log = time.time()
            return
        
        # Check if gaze is valid (not None and is a tuple/list)
        if gaze is not None and isinstance(gaze, (tuple, list)) and len(gaze) >= 2:
            client.frame_count += 1
            client.last_activity = time.time()
            
            # Extract gaze coordinates and PNP data
            gaze_x = gaze[0]
            gaze_y = gaze[1]
            pnp_data = gaze[2] if len(gaze) > 2 else None
            variations = gaze[3] if len(gaze) > 3 else None
            
            # CRITICAL: Ensure observer_sid is ALWAYS set when there's an active question
            # This is the most common reason gaze data stops
            if not session.observer_sid and session.active_question:
                # Try to recover: find creator
                questioner_sid = session.active_question.questioner_sid
                if questioner_sid in client_connections:
                    questioner_client = client_connections[questioner_sid]
                    if questioner_client.is_creator:
                        print(f"[Gaze] 🔧 CRITICAL RECOVERY: Setting observer_sid to questioner {questioner_sid}")
                        session.observer_sid = questioner_sid
                else:
                    # Find any creator in the session
                    for csid, c in client_connections.items():
                        if c.is_creator and c.session_key == client.session_key:
                            print(f"[Gaze] 🔧 CRITICAL RECOVERY: Setting observer_sid to creator {csid}")
                            session.observer_sid = csid
                            break
            # Also verify observer_sid is still valid (in case of disconnect)
            elif session.observer_sid and session.observer_sid not in client_connections:
                # Observer disconnected, try to find new one
                print(f"[Gaze] ⚠️ Observer {session.observer_sid} disconnected, recovering...")
                if session.active_question:
                    questioner_sid = session.active_question.questioner_sid
                    if questioner_sid in client_connections:
                        questioner_client = client_connections[questioner_sid]
                        if questioner_client.is_creator:
                            print(f"[Gaze] 🔧 Recovered observer_sid: {session.observer_sid} -> {questioner_sid}")
                            session.observer_sid = questioner_sid
                    else:
                        # Find any creator
                        for csid, c in client_connections.items():
                            if c.is_creator and c.session_key == client.session_key:
                                print(f"[Gaze] 🔧 Recovered observer_sid: {session.observer_sid} -> {csid}")
                                session.observer_sid = csid
                                break
            
            # Log every 25 frames (5 seconds at 5fps) for debugging
            if client.frame_count % 25 == 0:
                print(f"[Gaze] ✅ Frame {client.frame_count}: gaze=({gaze_x}, {gaze_y}), observer_sid={session.observer_sid}")
            
            # Send gaze data directly to observer/creator via direct socket connection
            # Format: [userId, x, y] - direct connection
            if session.observer_sid:
                # Verify observer is still connected
                if session.observer_sid not in client_connections:
                    print(f"[Gaze] ⚠️ Observer {session.observer_sid} not in client_connections, trying to recover...")
                    # Try to find creator again
                    for csid, c in client_connections.items():
                        if c.is_creator and c.session_key == client.session_key:
                            print(f"[Gaze] 🔧 Recovering: Setting observer_sid to creator {csid}")
                            session.observer_sid = csid
                            break
                
                if session.observer_sid in client_connections:
                    try:
                        # Direct emit to observer's socket room
                        # Include PNP data and variations if available for client-side post-processing
                        gaze_response = {
                            'x': int(gaze_x),
                            'y': int(gaze_y),
                            'frameCount': client.frame_count,
                            'userId': client.user_id  # Include userId for client matching
                        }
                        
                        # Include PNP data if available (for client calibration)
                        if pnp_data:
                            gaze_response['pnp'] = pnp_data
                        
                        # Include variations if available (for debugging/visualization)
                        if variations:
                            gaze_response['variations'] = variations
                        
                        # Send as 'gaze' event (matching test_server.py format)
                        socketio.emit('gaze', gaze_response, room=session.observer_sid)
                        
                        # Also send legacy format for backward compatibility
                        socketio.emit('g', [client.user_id, int(gaze_x), int(gaze_y)], 
                                     room=session.observer_sid)
                        
                        # Log every 25 frames when sending
                        if client.frame_count % 25 == 0:
                            print(f"[Gaze] 📤 Sent gaze data to observer {session.observer_sid}: userId={client.user_id}, coords=({gaze_x}, {gaze_y})")
                    except Exception as e:
                        print(f"[Gaze] ❌ Error emitting gaze data to {session.observer_sid}: {e}")
                        import traceback
                        print(f"[Gaze] Traceback: {traceback.format_exc()}")
                else:
                    if client.frame_count % 10 == 0:
                        print(f"[Gaze] ⚠️ Observer {session.observer_sid} not found in client_connections")
            else:
                # Critical: No observer means gaze data is lost
                if client.frame_count % 10 == 0:
                    print(f"[Gaze] ⚠️ CRITICAL: No observer_sid! Session={client.session_key}, ActiveQuestion={session.active_question is not None}")
                    if session.active_question:
                        print(f"[Gaze] Question state: questioner_sid={session.active_question.questioner_sid}, questioned_sid={session.active_question.questioned_sid}")
        else:
            if not hasattr(client, '_last_no_gaze_log') or time.time() - client._last_no_gaze_log > 5:
                print(f"[Gaze] ⚠️ Gaze calculation returned None")
                client._last_no_gaze_log = time.time()
        
        # Update session stats
        with sessions_lock:
            if client.session_key in tracking_sessions:
                tracking_sessions[client.session_key].total_frames += 1
                tracking_sessions[client.session_key].last_activity = time.time()
    
    except Exception as e:
        # Log errors but don't crash - reduce frequency
        if not hasattr(request, '_last_process_error_log') or time.time() - getattr(request, '_last_process_error_log', 0) > 10:
            print(f"[Gaze] ❌ Error processing frame: {e}")
            request._last_process_error_log = time.time()
        # Don't re-raise - just return silently


# get_client_face_mesh and extract_landmarks_from_frame are now imported from gaze_calculator module


@socketio.on('track_event')
def handle_track_event(data):
    """Handle tracking events (copy, paste, fullscreen changes, etc.)"""
    try:
        sid = request.sid
        event_type = data.get('type')
        
        print(f"[Event] track_event received from {sid}: type={event_type}")
        
        with sessions_lock:
            if sid not in client_connections:
                print(f"[Event] ❌ Unknown client: {sid}")
                return
            
            client = client_connections[sid]
            if not client.session_key:
                print(f"[Event] ❌ Client {sid} has no session_key")
                return
            
            if client.session_key not in tracking_sessions:
                print(f"[Event] ❌ Session {client.session_key} not found")
                return
            
            session = tracking_sessions[client.session_key]
            
            # Only track events during question mode
            if not session.active_question:
                print(f"[Event] ⚠️ Event received but no active question (sid: {sid}, session: {client.session_key})")
                return
            
            # Only track events for the questioned participant
            # Check both socket ID and user_id to handle reconnections
            questioned_sid = session.active_question.questioned_sid
            questioned_client = client_connections.get(questioned_sid)
            questioned_user_id = questioned_client.user_id if questioned_client else None
            
            if questioned_sid != sid and questioned_user_id != client.user_id:
                print(f"[Event] ⚠️ Event from wrong participant: sid={sid} (user_id={client.user_id}) != questioned_sid={questioned_sid} (user_id={questioned_user_id})")
                return
            
            # If socket ID doesn't match but user_id does, update questioned_sid (reconnection)
            if questioned_sid != sid and questioned_user_id == client.user_id:
                print(f"[Event] ⚠️ Socket ID mismatch but user_id matches - updating questioned_sid: {questioned_sid} -> {sid}")
                session.active_question.questioned_sid = sid
            
            event_data = data.get('data', {})
            timestamp = time.time()
            
            # Send to observer/creator
            if session.observer_sid:
                print(f"[Event] ✅ Sending {event_type} event to observer: {session.observer_sid}")
                socketio.emit('tracking_event', {
                    'userId': client.user_id,
                    'type': event_type,
                    'data': event_data,
                    'timestamp': timestamp
                }, room=session.observer_sid)
                # Log occasionally
                if event_type in ['copy', 'paste', 'fullscreen_change']:
                    print(f"[Event] ✅ Sent {event_type} event to observer: {session.observer_sid}")
            else:
                if not hasattr(client, '_last_no_observer_event_log') or time.time() - client._last_no_observer_event_log > 10:
                    print(f"[Event] ⚠️ No observer_sid set - event not sent")
                    client._last_no_observer_event_log = time.time()
        
    except Exception as e:
        print(f"[Event] ❌ Track event error: {e}")


@socketio.on('ask_question')
def handle_ask_question(data):
    """Ask a question to a participant"""
    try:
        sid = request.sid
        print(f"[Question] 📥 ask_question event received from {sid}")
        print(f"[Question] Raw data: {data}")
        
        questioned_sid = data.get('questionedSid')
        participant_identity = data.get('participantIdentity')
        question_text = data.get('question', '').strip()
        
        print(f"[Question] Parsed: questioned_sid={questioned_sid}, participant_identity={participant_identity}, question_text={question_text[:50] if question_text else 'None'}")
        
        if not question_text:
            print(f"[Question] ❌ Missing question text from {sid}")
            emit('error', {'error': 'Missing question'})
            return
        
        with sessions_lock:
            if sid not in client_connections:
                emit('error', {'error': 'Invalid connection'})
                return
            
            questioner = client_connections[sid]
            if not questioner.is_creator:
                emit('error', {'error': 'Only creator can ask questions'})
                return
            
            if not questioner.session_key or questioner.session_key not in tracking_sessions:
                emit('error', {'error': 'Session not found'})
                return
            
            session = tracking_sessions[questioner.session_key]
            
            # If questionedSid is not a socket ID, try to find it by participant identity
            if not questioned_sid or questioned_sid not in client_connections:
                # Try to find by participant identity (userId)
                for client_sid, client in client_connections.items():
                    if (client.session_key == questioner.session_key and 
                        (client.user_id == participant_identity or 
                         client.user_id == questioned_sid or
                         client_sid == questioned_sid)):
                        questioned_sid = client_sid
                        break
            
            if not questioned_sid or questioned_sid not in client_connections:
                emit('error', {'error': 'Participant not found'})
                return
            
            with session.lock:
                # Check if there's an active question, but allow override if clients disconnected
                if session.active_question and session.active_question.active:
                    questioned_client_still_exists = questioned_sid in client_connections
                    questioner_still_exists = session.active_question.questioner_sid in client_connections
                    
                    if not questioned_client_still_exists or not questioner_still_exists:
                        # One of the clients disconnected, clear the stale question
                        print(f"[Question] Clearing stale active question - client disconnected")
                        session.active_question = None
                    else:
                        # Both clients exist, so question is still valid
                        emit('error', {'error': 'Another question is already active'})
                        return
                
                question_id = secrets.token_hex(8)
                
                # IMPORTANT: Always set observer_sid to the creator (questioner) so they receive gaze/events
                # This ensures it's set correctly even after reconnection
                session.observer_sid = sid  # Creator is the observer
                print(f"[Question] Set observer_sid to creator: {sid}")
                
                session.active_question = QuestionSession(
                    question_id=question_id,
                    questioner_sid=sid,
                    questioned_sid=questioned_sid,
                    question_text=question_text
                )
                print(f"[Question] Active question created: questioner={sid}, questioned={questioned_sid}, observer={session.observer_sid}")
            
            # Get questioned participant info
            questioned_client = client_connections[questioned_sid]
            questioned_user_id = questioned_client.user_id
            
            # Ensure questioned client is in tracked clients
            if questioned_client.session_key == questioner.session_key:
                session.tracked_clients.add(questioned_sid)
                # Initialize gaze calculator if needed
                if not questioned_client.gaze_calculator:
                    questioned_client.gaze_calculator = GazeCalculator()
            
            # Notify questioned participant
            socketio.emit('question_asked', {
                'questionId': question_id,
                'question': question_text,
                'questionerName': questioner.display_name or 'Creator',
                'questionedUserId': questioned_user_id,
                'questionedSid': questioned_sid
            }, room=questioned_sid)
            
            # Notify creator (ALWAYS emit, even if same client)
            print(f"[Question] ✅ Emitting question_started to creator: {sid}")
            print(f"[Question] Question data: questionId={question_id}, questionedSid={questioned_sid}, questionedUserId={questioned_user_id}")
            try:
                emit('question_started', {
                    'questionId': question_id,
                    'questionedSid': questioned_sid,
                    'questionedUserId': questioned_user_id
                })
                print(f"[Question] ✅ question_started emitted successfully to {sid}")
            except Exception as e:
                print(f"[Question] ❌ Error emitting question_started to {sid}: {e}")
                import traceback
                print(f"[Question] Traceback: {traceback.format_exc()}")
            
            print(f"[Question] Started: {question_id}, Questioner: {sid}, Questioned: {questioned_sid} ({questioned_user_id})")
            
    except Exception as e:
        print(f"Ask question error: {e}")
        emit('error', {'error': str(e)})


@socketio.on('stop_question')
def handle_stop_question():
    """Stop current question"""
    try:
        sid = request.sid
        
        with sessions_lock:
            if sid not in client_connections:
                return
            
            client = client_connections[sid]
            if not client.is_creator or not client.session_key:
                return
            
            if client.session_key not in tracking_sessions:
                return
            
            session = tracking_sessions[client.session_key]
            
            with session.lock:
                if session.active_question and session.active_question.active:
                    questioned_sid = session.active_question.questioned_sid
                    session.active_question.active = False
                    session.active_question = None
                    
                    # Notify questioned participant
                    socketio.emit('question_stopped', {}, room=questioned_sid)
                    
                    # Notify creator
                    emit('question_stopped', {})
            
    except Exception as e:
        print(f"Stop question error: {e}")


@socketio.on('get_lobby_participants')
def handle_get_lobby_participants():
    """Get lobby participants (creator only)"""
    try:
        sid = request.sid
        
        with sessions_lock:
            if sid not in client_connections:
                return
            
            client = client_connections[sid]
            if not client.is_creator or not client.session_key:
                return
            
            if client.session_key not in tracking_sessions:
                return
            
            session = tracking_sessions[client.session_key]
            
            with session.lock:
                participants = []
                for part_sid, part_data in session.lobby_participants.items():
                    if part_sid not in session.admitted_participants:
                        participants.append({
                            'sid': part_sid,
                            **part_data
                        })
                
                emit('lobby_participants', participants)
            
    except Exception as e:
        print(f"Get lobby participants error: {e}")


@socketio.on('lobby_action')
def handle_lobby_action(data):
    """Handle lobby action (admit/decline)"""
    try:
        sid = request.sid
        action = data.get('action')  # 'admit' or 'decline'
        participant_sid = data.get('participantSid')
        
        if action not in ['admit', 'decline'] or not participant_sid:
            emit('error', {'error': 'Invalid action'})
            return
        
        with sessions_lock:
            if sid not in client_connections:
                emit('error', {'error': 'Invalid connection'})
                return
            
            client = client_connections[sid]
            if not client.is_creator or not client.session_key:
                emit('error', {'error': 'Only creator can perform lobby actions'})
                return
            
            if client.session_key not in tracking_sessions:
                emit('error', {'error': 'Session not found'})
                return
            
            session = tracking_sessions[client.session_key]
            
            with session.lock:
                if participant_sid not in session.lobby_participants:
                    emit('error', {'error': 'Participant not in lobby'})
                    return
                
                if action == 'admit':
                    session.admitted_participants.add(participant_sid)
                    # Notify participant
                    socketio.emit('lobby_admitted', {}, room=participant_sid)
                    # Notify creator
                    emit('lobby_action_success', {
                        'action': 'admitted',
                        'participantSid': participant_sid
                    })
                else:  # decline
                    del session.lobby_participants[participant_sid]
                    # Notify participant
                    socketio.emit('lobby_declined', {}, room=participant_sid)
                    # Notify creator
                    emit('lobby_action_success', {
                        'action': 'declined',
                        'participantSid': participant_sid
                    })
            
    except Exception as e:
        print(f"Lobby action error: {e}")
        emit('error', {'error': str(e)})


@socketio.on('send_message')
def handle_send_message(data):
    """Handle chat message sending"""
    try:
        sid = request.sid
        message = data.get('message', '').strip()
        
        if not message:
            emit('chat_error', {'error': 'Message cannot be empty'})
            return
        
        with sessions_lock:
            if sid not in client_connections:
                emit('chat_error', {'error': 'Invalid connection'})
                return
            
            client = client_connections[sid]
            if not client.session_key:
                emit('chat_error', {'error': 'Not in a session'})
                return
            
            if client.session_key not in tracking_sessions:
                emit('chat_error', {'error': 'Session not found'})
                return
            
            session = tracking_sessions[client.session_key]
            
            # Check cooldown
            with chat_cooldown_lock:
                now = time.time()
                last_message_time = chat_cooldowns.get(sid, 0)
                cooldown_remaining = 2.0 - (now - last_message_time)
                
                if cooldown_remaining > 0:
                    emit('chat_error', {
                        'error': 'Message cooldown active',
                        'cooldown': cooldown_remaining
                    })
                    return
                
                chat_cooldowns[sid] = now
            
            # Create message object
            chat_message = {
                'userId': client.user_id,
                'displayName': client.display_name or client.user_id,
                'message': message,
                'timestamp': now
            }
            
            # Store in session
            with session.lock:
                session.chat_messages.append(chat_message)
                # Keep only last 100 messages
                if len(session.chat_messages) > 100:
                    session.chat_messages = session.chat_messages[-100:]
                # Save to file
                save_chat_history(client.session_key, session.chat_messages)
            
            # Broadcast to all participants in the session
            socketio.emit('chat_message', chat_message, room=client.session_key)
            
            # Confirm to sender
            emit('chat_sent', {})
            
            print(f"[Chat] Message from {client.user_id} ({client.display_name}): {message[:50]}")
            
    except Exception as e:
        print(f"Send message error: {e}")
        emit('chat_error', {'error': str(e)})


@socketio.on('get_chat_history')
def handle_get_chat_history():
    """Get chat history for current session"""
    try:
        sid = request.sid
        
        with sessions_lock:
            if sid not in client_connections:
                emit('chat_history', [])
                return
            
            client = client_connections[sid]
            if not client.session_key:
                emit('chat_history', [])
                return
            
            if client.session_key not in tracking_sessions:
                emit('chat_history', [])
                return
            
            session = tracking_sessions[client.session_key]
            
            with session.lock:
                emit('chat_history', session.chat_messages)
            
    except Exception as e:
        print(f"Get chat history error: {e}")
        emit('chat_history', [])


@socketio.on('ping')
def handle_ping():
    """Heartbeat"""
    emit('pong')


@app.route('/health')
def health():
    """Health check"""
    with sessions_lock:
        return jsonify({
            'status': 'ok',
            'healthy': True,
            'service': 'gaze-relay',
            'sessions': len(tracking_sessions),
            'connections': len(client_connections),
            'timestamp': time.time(),
            'has_cpp': False
        })


@app.route('/')
def index():
    """API info"""
    return jsonify({
        'service': 'High-Performance Gaze Tracking Relay Server (Python)',
        'version': '2.0',
        'cpp_extension': False,
        'endpoints': {
            'websocket': '/socket.io/',
            'health': '/health',
            'gaze_calculator_js': '/static/gaze_calculator.js (always obfuscated)'
        }
    })


@app.route('/static/gaze_calculator.js')
@limiter.exempt
def serve_gaze_calculator_js():
    """Serve gaze calculator JavaScript file - ALWAYS OBFUSCATED
    
    This endpoint always returns obfuscated code for security.
    Access should be controlled via jsnet/api/main.py proxy endpoint
    which verifies email authentication.
    
    Direct access: https://api.dalmian.com/static/gaze_calculator.js
    (Note: Direct access should be restricted - use /api/cdn/gaze_calculator.js instead)
    """
    try:
        # Get the path to the JavaScript file
        script_dir = Path(__file__).parent
        js_file_path = script_dir / 'gaze_calculator.js'
        
        if not js_file_path.exists():
            return Response(
                '// Gaze calculator JavaScript file not found',
                mimetype='application/javascript',
                status=404
            )
        
        # Read the JavaScript file
        with open(js_file_path, 'r', encoding='utf-8') as f:
            js_code = f.read()
        
        # ALWAYS obfuscate - mandatory for CDN access
        # Simple obfuscation: base64 encode (works without external dependencies)
        # For stronger obfuscation, use a tool like javascript-obfuscator in production
        js_bytes = js_code.encode('utf-8')
        obfuscated_b64 = base64.b64encode(js_bytes).decode('ascii')
        
        # Create self-extracting obfuscated code using only built-in browser APIs
        # Fixed: Properly escape curly braces in f-string
        # After (correct - all braces doubled):
        f'''(function(){{{{var _0='{obfuscated_b64}';try{{{{var _1=atob(_0);eval(_1);}}}}catch(e){{{{console.error('Gaze calculator load error:',e);}}}}}}}})();'''
        
        return Response(
            obfuscated_code,
            mimetype='application/javascript',
            headers={
                'Cache-Control': 'public, max-age=3600',
                'Content-Type': 'application/javascript; charset=utf-8',
                'Access-Control-Allow-Origin': '*'
            }
        )
    except Exception as e:
        import traceback
        print(f"Error serving gaze calculator JS: {e}")
        traceback.print_exc()
        return Response(
            f'// Error loading gaze calculator: {str(e)}',
            mimetype='application/javascript',
            status=500
        )

# Preload MediaPipe and OpenCV on module import (for faster first use)
def preload_models():
    """Preload MediaPipe and OpenCV models on startup"""
    print("🔄 Preloading models...")
    try:
        if HAS_OPENCV:
            # Test OpenCV with a dummy image
            test_img = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
            print("  ✓ OpenCV loaded")
        else:
            print("  ⚠ OpenCV not available")
        
        if HAS_MEDIAPIPE:
            # Preload MediaPipe FaceMesh
            try:
                # Create a test instance to verify MediaPipe works
                # Note: We use per-client instances in production to avoid thread-safety issues
                test_face_mesh = mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                # Test with a dummy image
                test_img = np.zeros((480, 640, 3), dtype=np.uint8)
                rgb_test = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
                test_face_mesh.process(rgb_test)
                # Clean up test instance
                del test_face_mesh
                print("  ✓ MediaPipe FaceMesh loaded and ready")
            except Exception as e:
                print(f"  ⚠ MediaPipe preload error: {e}")
        else:
            print("  ⚠ MediaPipe not available")
    except Exception as e:
        print(f"  ⚠ Preload error: {e}")
    print("✅ Model preloading complete\n")

# Preload on module import
preload_models()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    
    print("=" * 70)
    print("HIGH-PERFORMANCE GAZE TRACKING RELAY SERVER (PYTHON)")
    print("=" * 70)
    print(f"SocketIO: http://0.0.0.0:{port}/socket.io/")
    print(f"Health: http://0.0.0.0:{port}/health")
    print(f"Admin Token: {ADMIN_TOKEN}")
    print("C++ Extension: Not Available (using Python implementation)")
    print(f"OpenCV: {'Available' if HAS_OPENCV else 'Not Available'}")
    print(f"MediaPipe: {'Available' if HAS_MEDIAPIPE else 'Not Available'}")
    print("=" * 70)
    print("Features:")
    print("  ✓ Python implementation")
    if HAS_MEDIAPIPE:
        print("  ✓ Gaze tracking (MediaPipe)")
    else:
        print("  ⚠ Gaze tracking (MediaPipe not available)")
    print("  ✓ Keystroke/fullscreen tracking")
    print("  ✓ Question mode monitoring")
    print("  ✓ Rate limiting")
    print("=" * 70)
    
    # For production, use: gunicorn --worker-class sync --threads 4 -w 1 --bind 0.0.0.0:$PORT server:app
    # This socketio.run() is for development/testing only
    socketio.run(
        app,
        host='0.0.0.0',
        port=port,
        debug=False,
        allow_unsafe_werkzeug=True
    )

