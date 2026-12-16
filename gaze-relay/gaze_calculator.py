"""
Gaze Calculation Module
Handles gaze tracking calculations and frame compression/decompression
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*tensorflow.*')

import numpy as np
import time
import base64
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import math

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
except ImportError:
    HAS_MEDIAPIPE = False
    print("⚠ MediaPipe not available - face detection will be limited")


@dataclass
class GazeCalculator:
    """Optimized desktop gaze calculation (Python implementation)"""
    FW: int = 480
    FH: int = 360
    max_history_size: int = 10
    SENS: float = 8.0  # Sensitivity multiplier - increased from 1.0 to compensate for small iris movements
    # JavaScript uses 1.0, but we need higher sensitivity because:
    # 1. Iris movements detected are very small (0.2-2.3px vs expected 5-15px)
    # 2. This may be due to compression or MediaPipe detection differences
    # 3. Higher sensitivity allows cursor to reach screen edges with small eye movements
    DEG_X: float = field(init=False)
    DEG_Y: float = field(init=False)
    DEG_RAD: float = math.pi / 180.0
    
    def __post_init__(self):
        # Match JavaScript implementation exactly: DEG_X and DEG_Y use same formula
        self.DEG_X = (25.0 / 150.0) * self.SENS
        # Vertical sensitivity: Increased significantly for better up/down tracking
        # Vertical eye movements are naturally smaller, so we need much higher sensitivity
        self.DEG_Y = (25.0 / 100.0) * self.SENS * 2.5  # 2.5x boost for vertical sensitivity
        
        self.HEAD_INDICES = [1, 152, 33, 263, 61, 291]
        self.L_EYE = {'in': 133, 'out': 33, 'top': 159, 'bot': 145, 'iris': 468}
        self.R_EYE = {'in': 362, 'out': 263, 'top': 386, 'bot': 374, 'iris': 473}
        
        # Smoothing buffers
        self.history_x = np.zeros(self.max_history_size, dtype=np.float32)
        self.history_y = np.zeros(self.max_history_size, dtype=np.float32)
        self.history_index = 0
        self.history_size = 0
        
        # 3D model points
        self.model_points = np.array([
            [0.0, 0.0, 0.0],
            [0.0, -6.3, -3.75],
            [-4.3, 3.2, -2.5],
            [4.3, 3.2, -2.5],
            [-2.85, -2.5, -2.5],
            [2.85, -2.5, -2.5]
        ], dtype=np.float64)
        
        focal = self.FW
        self.camera_matrix = np.array([
            [focal, 0, self.FW / 2],
            [0, focal, self.FH / 2],
            [0, 0, 1]
        ], dtype=np.float64)
        
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Blinking detection state
        self.blink_history = []  # History of eye aspect ratios
        self.blink_history_size = 10
        self.blink_threshold = 0.25  # EAR threshold for blink detection (lower = more sensitive)
        self.blink_frame_count = 0  # Consecutive frames with closed eyes
        self.is_blinking = False
        self.last_blink_time = 0.0

    def calculate_eye_aspect_ratio(self, landmarks: List[Dict], eye_indices: Dict) -> float:
        """Calculate Eye Aspect Ratio (EAR) for blinking detection
        
        EAR = (vertical_dist_1 + vertical_dist_2) / (2 * horizontal_dist)
        When eyes are closed, EAR decreases significantly.
        
        Args:
            landmarks: Face landmarks from MediaPipe
            eye_indices: Dictionary with eye landmark indices
        
        Returns:
            EAR value (typically 0.2-0.3 when open, <0.2 when closed)
        """
        try:
            def get_lm(idx):
                p = landmarks[idx]
                return np.array([p['x'] * self.FW, p['y'] * self.FH])
            
            # Get eye landmarks
            inner = get_lm(eye_indices['in'])
            outer = get_lm(eye_indices['out'])
            top = get_lm(eye_indices['top'])
            bottom = get_lm(eye_indices['bot'])
            
            # Calculate vertical distances (top to bottom)
            vertical_1 = np.linalg.norm(top - bottom)
            
            # Calculate horizontal distance (inner to outer corner)
            horizontal = np.linalg.norm(outer - inner)
            
            if horizontal < 1e-6:
                return 0.3  # Default open eye value
            
            # EAR formula
            ear = vertical_1 / horizontal
            
            return float(ear)
        except Exception:
            return 0.3  # Default to open eye if calculation fails

    def detect_blink(self, landmarks: List[Dict], timestamp: float = 0.0) -> Dict:
        """Detect blinking using Eye Aspect Ratio (EAR)
        
        Args:
            landmarks: Face landmarks from MediaPipe
            timestamp: Current timestamp (optional, for tracking blink timing)
        
        Returns:
            Dictionary with blink detection results:
            {
                'is_blinking': bool,
                'ear_left': float,
                'ear_right': float,
                'ear_avg': float,
                'blink_detected': bool  # True if a new blink was just detected
            }
        """
        if not landmarks or len(landmarks) < 478:
            return {
                'is_blinking': False,
                'ear_left': 0.3,
                'ear_right': 0.3,
                'ear_avg': 0.3,
                'blink_detected': False
            }
        
        try:
            # Calculate EAR for both eyes
            ear_left = self.calculate_eye_aspect_ratio(landmarks, self.L_EYE)
            ear_right = self.calculate_eye_aspect_ratio(landmarks, self.R_EYE)
            ear_avg = (ear_left + ear_right) / 2.0
            
            # Add to history
            self.blink_history.append(ear_avg)
            if len(self.blink_history) > self.blink_history_size:
                self.blink_history.pop(0)
            
            # Detect blink: EAR below threshold indicates closed eyes
            is_closed = ear_avg < self.blink_threshold
            
            blink_detected = False
            if is_closed:
                self.blink_frame_count += 1
                if not self.is_blinking and self.blink_frame_count >= 2:
                    # Just started blinking
                    self.is_blinking = True
                    self.last_blink_time = timestamp if timestamp > 0 else time.time()
            else:
                if self.is_blinking and self.blink_frame_count >= 2:
                    # Just finished blinking - detect the blink event
                    blink_detected = True
                self.blink_frame_count = 0
                self.is_blinking = False
            
            return {
                'is_blinking': self.is_blinking,
                'ear_left': ear_left,
                'ear_right': ear_right,
                'ear_avg': ear_avg,
                'blink_detected': blink_detected
            }
        except Exception as e:
            return {
                'is_blinking': False,
                'ear_left': 0.3,
                'ear_right': 0.3,
                'ear_avg': 0.3,
                'blink_detected': False
            }

    def calculate_viewing_angle_from_depth(self, landmarks: List[Dict]) -> float:
        """Calculate face viewing angle (pitch) from MediaPipe 3D landmark depth
        
        Uses z-coordinates (depth) of facial landmarks to determine viewing angle.
        Uses geometric relationships - no calibration needed.
        
        MediaPipe z coordinates: negative = closer to camera, positive = farther
        When face looks up: forehead moves closer (more negative z), chin moves away (more positive z)
        When face looks down: chin moves closer (more negative z), forehead moves away (more positive z)
        
        Args:
            landmarks: List of MediaPipe landmarks with x, y, z coordinates
        
        Returns:
            Viewing angle in radians (positive = looking up, negative = looking down)
        """
        if not landmarks or len(landmarks) < 478:
            return 0.0
        
        try:
            # Use reliable landmarks from MediaPipe face mesh
            # Forehead: top center of face (landmark 10 is forehead center)
            # Chin: bottom center (landmark 18 is chin center)
            # These are stable landmarks that work well for depth analysis
            forehead_idx = 10  # Forehead center
            chin_idx = 18      # Chin center
            nose_tip_idx = 1   # Nose tip (reference point)
            
            if (forehead_idx >= len(landmarks) or chin_idx >= len(landmarks) or 
                nose_tip_idx >= len(landmarks)):
                return 0.0
            
            # Get z (depth) coordinates
            # More negative z = closer to camera, more positive = farther
            forehead_z = landmarks[forehead_idx]['z']
            chin_z = landmarks[chin_idx]['z']
            nose_tip_z = landmarks[nose_tip_idx]['z']
            
            # Calculate vertical depth difference
            # MediaPipe z: negative = closer, positive = farther
            # When looking UP at screen: forehead moves closer (more negative), chin moves away (more positive)
            #   -> forehead_z < chin_z -> vertical_depth_diff is negative
            # When looking DOWN at screen: chin moves closer (more negative), forehead moves away (more positive)
            #   -> chin_z < forehead_z -> vertical_depth_diff is positive
            # So: negative diff = looking up, positive diff = looking down
            vertical_depth_diff = chin_z - forehead_z  # Inverted: positive = looking up, negative = looking down
            
            # Normalize by face depth (using nose tip as reference)
            # This accounts for different distances from camera
            face_depth = abs(nose_tip_z)
            if face_depth > 1e-6:
                # Normalize depth difference
                normalized_diff = vertical_depth_diff / face_depth
            else:
                # Fallback: use raw difference with scaling
                normalized_diff = vertical_depth_diff * 5.0
            
            # Convert to viewing angle (pitch)
            # Use atan for proper angle conversion
            # Scale factor tuned for MediaPipe depth range
            # After inversion: positive normalized_diff = looking up, negative = looking down
            viewing_angle = math.atan(normalized_diff * 2.0)
            
            return viewing_angle
            
        except Exception as e:
            # If calculation fails, return neutral angle
            return 0.0
    
    def solve_pnp_ippe(self, image_points: np.ndarray) -> Tuple[float, np.ndarray]:
        """Solve PnP using IPPE for ellipse-to-rectangle projection in pupil tracking
        
        Uses SOLVEPNP_IPPE (Infinitesimal Plane-based Pose Estimation) optimized for
        approximately planar objects like faces. Extracts plane depth for accurate
        ellipse-to-screen rectangle projection.
        
        Args:
            image_points: Array of 2D image points (face landmarks)
        
        Returns:
            Tuple of (plane_depth, tvec) where plane_depth is the depth from camera
            to the face plane, and tvec is the translation vector
        """
        if not HAS_OPENCV:
            raise ImportError("OpenCV is required for gaze calculation")
        
        image_points = np.array(image_points, dtype=np.float64).reshape(-1, 1, 2)
        
        # Use IPPE for approximately planar face model
        # IPPE is optimized for planar objects and provides accurate depth estimation
        try:
            # Check if IPPE is available (OpenCV 3.4+)
            if hasattr(cv2, 'SOLVEPNP_IPPE'):
                success, rvec, tvec = cv2.solvePnP(
                    self.model_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE
                )
            else:
                # Fallback to ITERATIVE if IPPE not available
                success, rvec, tvec = cv2.solvePnP(
                    self.model_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
        except Exception as e:
            # Fallback to ITERATIVE on error
            try:
                success, rvec, tvec = cv2.solvePnP(
                    self.model_points,
                    image_points,
                    self.camera_matrix,
                    self.dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            except Exception as e2:
                raise ValueError(f"IPPE PnP solve failed: {e2}") from e
        
        if not success:
            raise ValueError("IPPE PnP solve failed")
        if rvec is None or tvec is None:
            raise ValueError("IPPE PnP solve returned None")
        
        # Extract plane depth from translation vector
        # tvec[2] represents the distance from camera to the plane (depth)
        # IPPE provides more accurate depth estimation for planar objects
        try:
            tvec_flat = tvec.flatten()
            plane_depth = float(abs(tvec_flat[2])) if len(tvec_flat) > 2 else 50.0
            # Clamp to reasonable range (20cm to 150cm)
            plane_depth = max(20.0, min(150.0, plane_depth))
        except (IndexError, AttributeError):
            plane_depth = 50.0  # Default fallback
        
        return plane_depth, tvec
    
    def solve_pnp(self, image_points: np.ndarray, landmarks: Optional[List[Dict]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve PnP for head pose with depth-based viewing angle compensation
        
        Uses standard ITERATIVE solver for gaze tracking.
        Uses MediaPipe 3D landmark depth to determine viewing angle and compensate
        for camera position bias (laptop above/below user) without calibration.
        """
        if not HAS_OPENCV:
            raise ImportError("OpenCV is required for gaze calculation")
        
        try:
            image_points = np.array(image_points, dtype=np.float64).reshape(-1, 1, 2)
            
            # Validate inputs
            if image_points is None or image_points.size == 0:
                raise ValueError("Invalid image_points")
            if self.model_points is None or self.camera_matrix is None:
                raise ValueError("Model points or camera matrix not initialized")
            
            success, rvec, tvec = cv2.solvePnP(
                self.model_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not success:
                raise ValueError("PnP solve failed")
            if rvec is None or tvec is None:
                raise ValueError("PnP solve returned None")
            
            rotation_matrix, _ = cv2.Rodrigues(rvec)
            if rotation_matrix is None:
                raise ValueError("Rodrigues transformation failed")
        except Exception as e:
            # Re-raise with context
            raise ValueError(f"PnP solve error: {e}") from e
        
        # Depth-based viewing angle compensation
        # Use MediaPipe 3D landmarks to determine actual viewing angle and compensate
        # for camera position bias (laptop above/below user)
        if landmarks:
            try:
                # Calculate viewing angle from depth geometry
                # This tells us the pitch angle of the face relative to camera
                viewing_angle = self.calculate_viewing_angle_from_depth(landmarks)
                
                # The viewing angle represents how the face is oriented:
                # Positive = face looking up (laptop likely below user)
                # Negative = face looking down (laptop likely above user)
                
                # Extract pitch from rotation matrix for validation
                R = rotation_matrix
                sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
                if sy > 1e-6:
                    rotation_pitch = math.atan2(-R[2, 0], sy)
                else:
                    rotation_pitch = 0.0
                
                # Use depth-based angle as primary (more reliable for camera position)
                # Only use rotation pitch as a small correction
                combined_pitch = viewing_angle * 0.9 + rotation_pitch * 0.1
                
                # Compensate for camera position bias
                # Viewing angle: positive = looking up (forehead closer), negative = looking down (chin closer)
                # When looking up (positive): camera is below -> head is tilted up -> need to rotate head pose DOWN
                # When looking down (negative): camera is above -> head is tilted down -> need to rotate head pose UP
                # Compensation rotates the head pose in OPPOSITE direction to correct for camera position
                # This ensures gaze projection accounts for where the face is actually looking
                compensation_angle = -combined_pitch * 0.6  # 60% compensation, opposite direction
                
                # Only apply compensation if it's significant (avoid jitter)
                if abs(compensation_angle) > 0.01:  # ~0.57 degrees threshold
                    # Create pitch compensation rotation matrix (rotate around X-axis)
                    # This only affects vertical (pitch), not horizontal (yaw/roll)
                    cos_comp = math.cos(compensation_angle)
                    sin_comp = math.sin(compensation_angle)
                    pitch_compensation = np.array([
                        [1, 0, 0],
                        [0, cos_comp, -sin_comp],
                        [0, sin_comp, cos_comp]
                    ], dtype=np.float64)
                    
                    # Apply compensation to rotation matrix
                    # This corrects the head pose for camera position
                    rotation_matrix = pitch_compensation @ rotation_matrix
                
            except Exception as e:
                # If depth calculation fails, continue without compensation
                pass
        
        return rvec, tvec, rotation_matrix

    def calculate_pnp_gaze(self, landmarks: List[Dict], eye_indices: Dict, 
                          rot_mat: np.ndarray, tvec: np.ndarray,
                          brightness: float = 0.5,
                          ellipse_normalized_distance: float = 0.0,
                          apply_normalization: bool = True) -> Tuple[float, float, float]:
        """Calculate PNP-based gaze angles using head pose directly
        
        This method uses head pose (rotation matrix) to estimate gaze direction.
        More sensitive at edges, gradually takes over from ellipse model.
        Includes depth-based normalization, lighting compensation, and downward bias correction.
        
        Args:
            brightness: Frame brightness score (0-1) for lighting compensation
            ellipse_normalized_distance: Normalized distance in ellipse space (0.0 = center, 1.0+ = edge)
                                         Used to determine when PNP should take over from ellipse
            
        Returns:
            Tuple of (angle_x, angle_y, edge_factor) where edge_factor is 0.0 (center) to 1.0 (edge)
        """
        # Calculate edge proximity factor from ellipse-normalized distance
        # Use ellipse position to determine blending, not predicted screen position
        # This ensures center uses ellipse, edges use PNP
        # Edge factor: 0.0 at center (ellipse_normalized_distance = 0), 1.0 at edges (ellipse_normalized_distance >= 1.0)
        # Start transitioning when ellipse_normalized_distance > 0.5 (halfway to edge)
        transition_start = 0.5  # Start transitioning at 50% of ellipse radius
        transition_end = 1.2    # Fully transitioned at 120% of ellipse radius
        
        if ellipse_normalized_distance < transition_start:
            # In center: use ellipse (edge_factor = 0.0)
            edge_factor = 0.0
        elif ellipse_normalized_distance > transition_end:
            # At edges: use PNP (edge_factor = 1.0)
            edge_factor = 1.0
        else:
            # Smooth transition between center and edge
            transition_range = transition_end - transition_start
            transition_progress = (ellipse_normalized_distance - transition_start) / transition_range
            # Use smooth exponential curve for transition
            edge_factor = math.pow(transition_progress, 0.8)  # Smooth transition
        
        # Extract depth from translation vector for distance-based normalization
        # tvec[2] is the depth (Z-axis distance from camera to face)
        tvec_flat = tvec.flatten() if tvec is not None else np.array([0.0, 0.0, 50.0])
        face_depth = float(abs(tvec_flat[2])) if len(tvec_flat) > 2 else 50.0
        # Clamp to reasonable range (20cm to 150cm)
        face_depth = max(20.0, min(150.0, face_depth))
        
        # Reference depth for normalization (50cm typical viewing distance)
        reference_depth = 50.0
        depth_scale = reference_depth / face_depth  # < 1.0 when closer, > 1.0 when farther
        
        # Calculate viewing angle from depth for downward bias compensation
        viewing_angle = 0.0
        if landmarks:
            try:
                viewing_angle = self.calculate_viewing_angle_from_depth(landmarks)
            except:
                pass
        
        # Extract eye position in face coordinates
        eye_center = np.array([
            landmarks[eye_indices['in']]['x'] * self.FW,
            landmarks[eye_indices['in']]['y'] * self.FH
        ])
        eye_outer = np.array([
            landmarks[eye_indices['out']]['x'] * self.FW,
            landmarks[eye_indices['out']]['y'] * self.FH
        ])
        
        # Calculate eye direction vector (horizontal)
        eye_dir = eye_outer - eye_center
        eye_dir_norm = np.linalg.norm(eye_dir)
        if eye_dir_norm > 1e-6:
            eye_dir = eye_dir / eye_dir_norm
        
        # Use rotation matrix to estimate gaze direction
        # Extract forward direction from rotation matrix (Z-axis in camera space)
        forward = rot_mat[:, 2]  # Forward direction
        
        # Calculate gaze angles from rotation matrix
        # Extract yaw (horizontal) and pitch (vertical) from rotation matrix
        R = rot_mat
        sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        
        if sy > 1e-6:
            # Yaw (horizontal gaze)
            yaw = math.atan2(R[1, 0], R[0, 0])
            # Pitch (vertical gaze) from rotation matrix
            rotation_pitch = math.atan2(-R[2, 0], sy)
        else:
            yaw = 0.0
            rotation_pitch = 0.0
        
        # Calculate head position normalization (vertical and horizontal offset from screen center)
        # This accounts for where the head is positioned relative to the screen
        head_position_pitch_offset = 0.0
        head_position_yaw_offset = 0.0
        if landmarks:
            try:
                # Use nose tip as reference for head center
                nose_tip_idx = 1
                if nose_tip_idx < len(landmarks):
                    nose_x = landmarks[nose_tip_idx]['x']  # Normalized X position (0-1, 0 = left)
                    nose_y = landmarks[nose_tip_idx]['y']  # Normalized Y position (0-1, 0 = top)
                    
                    # Head position normalization: compensate for head position in camera frame
                    # This ensures neutral gaze (looking straight) maps to screen center regardless of head position
                    
                    # Vertical position: frame center is at 0.5, screen center should be at screen_height/2
                    # If head is above frame center (nose_y < 0.5), we need positive pitch offset to look down to center
                    # If head is below frame center (nose_y > 0.5), we need negative pitch offset to look up to center
                    head_position_offset_y = (0.5 - nose_y)  # Range: -0.5 to 0.5 (0.5 when head at top, -0.5 at bottom)
                    # Convert to screen-space offset and then to angle
                    # Use focal length and distance to convert frame offset to angle offset
                    # Approximate: frame offset * focal_length / distance gives angle in radians
                    # Scale factor accounts for projection geometry
                    focal_length = self.FH  # Use frame height as focal reference
                    # Normalize by frame dimension to get relative offset
                    frame_relative_y = head_position_offset_y  # Already normalized [-0.5, 0.5]
                    # Convert to angle offset (degrees): frame offset maps to screen offset
                    # Increased scale factor for better head position compensation
                    head_position_pitch_offset = frame_relative_y * 35.0  # Increased from 25.0 (degrees)
                    
                    # Horizontal position: frame center is at 0.5
                    # If head is left of frame center (nose_x < 0.5), we need positive yaw offset to look right to center
                    # If head is right of frame center (nose_x > 0.5), we need negative yaw offset to look left to center
                    head_position_offset_x = (0.5 - nose_x)  # Range: -0.5 to 0.5 (0.5 when head at left, -0.5 at right)
                    frame_relative_x = head_position_offset_x  # Already normalized [-0.5, 0.5]
                    # Convert to angle offset (degrees)
                    # Increased scale factor for better head position compensation
                    head_position_yaw_offset = frame_relative_x * 30.0  # Increased from 20.0 (degrees)
            except:
                pass
        
        # Normalize pitch using depth and viewing angle to fix downward bias
        # The viewing angle accounts for camera position (laptop above/below user)
        # When viewing angle is positive (looking up at screen), we need to compensate
        # Combine rotation pitch with viewing angle for accurate pitch estimation
        # Viewing angle: positive = looking up, negative = looking down
        # We blend viewing angle (90%) with rotation pitch (10%) for stability
        pitch = rotation_pitch * 0.1 + viewing_angle * 0.9
        
        # Apply normalization if enabled
        if apply_normalization:
            # Compensate for downward bias: subtract viewing angle offset (more aggressive)
            # This ensures neutral head pose corresponds to center screen gaze
            # The viewing angle represents the camera-relative head angle, not the screen-relative gaze
            # Increased compensation for better head angle normalization
            pitch_compensation = -viewing_angle * 0.90  # Increased from 0.85 (90%)
            pitch = pitch + pitch_compensation
            
            # Apply head position normalization: add position-based pitch and yaw offsets
            # head_position_pitch_offset is already in degrees, convert to radians for pitch
            pitch = pitch + math.radians(head_position_pitch_offset)
            # Apply horizontal (yaw) offset to yaw angle
            yaw = yaw + math.radians(head_position_yaw_offset)
        
        # Convert to gaze angles (degrees)
        # Scale factors for PNP sensitivity - higher at edges, scaled by depth
        base_pnp_sensitivity_x = 120.0  # Base horizontal sensitivity
        base_pnp_sensitivity_y = 180.0  # Base vertical sensitivity (higher for vertical)
        
        # Exponential sensitivity scaling at edges
        edge_sensitivity_boost = 1.0 + edge_factor * 2.5  # Up to 3.5x at edges
        
        # Apply depth-based scaling: closer = more sensitive, farther = less sensitive
        # This ensures consistent behavior regardless of distance from screen
        if apply_normalization:
            # Depth scale: < 1.0 when closer, > 1.0 when farther
            # For closer faces, we want less sensitivity; for farther faces, more sensitivity
            # So we use inverse depth scale (farther = more movement needed)
            depth_sensitivity_scale = 1.0 / depth_scale  # Inverse: compensates for distance
            # Clamp depth scaling to reasonable range (0.7x to 1.5x)
            depth_sensitivity_scale = max(0.7, min(1.5, depth_sensitivity_scale))
        else:
            depth_sensitivity_scale = 1.0
        
        pnp_sensitivity_x = base_pnp_sensitivity_x * edge_sensitivity_boost * depth_sensitivity_scale
        pnp_sensitivity_y = base_pnp_sensitivity_y * edge_sensitivity_boost * depth_sensitivity_scale
        
        # Calculate gaze angles
        # Note: yaw sign might need to be inverted depending on coordinate system
        # yaw: positive = head turned left = gaze left = cursor should move left (negative screen X)
        # pitch: positive = head tilted up = gaze up = cursor should move up (negative screen Y)
        angle_x = -math.degrees(yaw) * pnp_sensitivity_x / 90.0  # Inverted for correct direction
        angle_y = -math.degrees(pitch) * pnp_sensitivity_y / 90.0  # Inverted for correct direction
        
        # Add iris offset for fine gaze adjustment
        # Use iris position relative to eye center
        if 'iris' in eye_indices:
            iris_pos = np.array([
                landmarks[eye_indices['iris']]['x'] * self.FW,
                landmarks[eye_indices['iris']]['y'] * self.FH
            ])
            iris_offset = iris_pos - eye_center
            
            # Calculate iris offset in eye space
            # Horizontal: along eye direction
            # Vertical: perpendicular to eye direction
            eye_perp = np.array([-eye_dir[1], eye_dir[0]])  # Perpendicular to eye direction
            
            iris_offset_x = np.dot(iris_offset, eye_dir)
            iris_offset_y = np.dot(iris_offset, eye_perp)
            
            # Convert to gaze angle offset (more sensitive at edges)
            # Check sign: iris moving right (positive offset_x) should move cursor right (positive angle_x)
            # For left eye: eye_dir points left-to-right, so positive offset = right movement
            # For right eye: eye_dir points right-to-left, so we need to account for this
            iris_scale_x = 15.0 * edge_sensitivity_boost  # Degrees per pixel
            iris_scale_y = 25.0 * edge_sensitivity_boost  # Higher for vertical
            
            # Apply iris offset with correct sign
            # Left eye: positive offset_x (iris right) = positive angle_x (cursor right) ✓
            # Right eye: positive offset_x (iris right) = negative angle_x (cursor left) - need to invert
            if eye_indices.get('out', 0) == 33:  # Left eye (out = 33)
                angle_x += iris_offset_x * iris_scale_x / 100.0
            else:  # Right eye (out = 263)
                angle_x -= iris_offset_x * iris_scale_x / 100.0  # Invert for right eye
            
            angle_y += iris_offset_y * iris_scale_y / 100.0
        
        # Normalize PNP angles to prevent wild movements
        # Calculate angle magnitude and normalize based on expected range
        angle_magnitude = math.sqrt(angle_x * angle_x + angle_y * angle_y)
        
        # Expected magnitude based on head pose angles (yaw, pitch)
        # Normalize yaw and pitch to reasonable gaze angle ranges
        expected_magnitude = math.sqrt(
            (math.degrees(abs(yaw)) * base_pnp_sensitivity_x / 90.0) ** 2 +
            (math.degrees(abs(pitch)) * base_pnp_sensitivity_y / 90.0) ** 2
        )
        
        # Apply normalization: clamp to maximum expected range (with edge boost allowance)
        max_allowed_ratio = 2.5  # Allow up to 2.5x expected for edge sensitivity
        if angle_magnitude > 1e-6 and expected_magnitude > 1e-6:
            if angle_magnitude > expected_magnitude * max_allowed_ratio:
                # Normalize to prevent excessive wild movements
                normalization = expected_magnitude * max_allowed_ratio / angle_magnitude
                angle_x *= normalization
                angle_y *= normalization
                angle_magnitude = expected_magnitude * max_allowed_ratio
        
        # Apply lighting compensation (similar to ellipse model)
        # Bright light sources can cause bias in PNP gaze estimation
        lighting_compensation = 1.0
        
        if brightness < 0.35:
            # Very low light: moderate reduction but maintain responsiveness
            lighting_compensation = 0.85 + ((brightness - 0.2) / 0.15) * 0.15 if brightness > 0.2 else 0.85
            lighting_compensation *= 1.1  # 10% boost to maintain sensitivity
        elif brightness < 0.45:
            # Low light: slight reduction
            lighting_compensation = 0.95 + (brightness - 0.35) / 0.1 * 0.05
        elif brightness > 0.75:
            # Bright light/glare: aggressive reduction to prevent bias from light sources
            lighting_compensation = 0.6 - ((brightness - 0.75) / 0.25) * 0.2
            lighting_compensation *= 0.85  # Additional 15% reduction to prevent bias
        elif brightness > 0.65:
            # Moderately bright: more reduction to prevent bias
            lighting_compensation = 0.9 - ((brightness - 0.65) / 0.1) * 0.1
        
        angle_x *= lighting_compensation
        angle_y *= lighting_compensation
        
        # Additional bias reduction for bright light sources
        if brightness > 0.7:
            # In bright light, reduce sensitivity more aggressively to prevent bias
            bias_reduction = 0.85  # Additional 15% reduction
            angle_x *= bias_reduction
            angle_y *= bias_reduction
        
        # Apply damping to prevent overshoot and wild movements
        # Damping factor reduces sensitivity for large movements
        movement_magnitude = math.sqrt(angle_x * angle_x + angle_y * angle_y)
        if movement_magnitude > 8.0:  # If movement is large (degrees)
            # Apply progressive damping: larger movements get more damping
            damping_factor = 1.0 - min((movement_magnitude - 8.0) / 15.0, 0.35)  # Up to 35% damping
            angle_x *= damping_factor
            angle_y *= damping_factor
        
        return angle_x, angle_y, edge_factor

    def eye_gaze(self, landmarks: List[Dict], eye_indices: Dict, distance: float = 50.0, 
                 brightness: float = 0.5, plane_depth: Optional[float] = None,
                 screen_width: Optional[int] = None, screen_height: Optional[int] = None,
                 predicted_screen_x: Optional[float] = None, predicted_screen_y: Optional[float] = None,
                 rot_mat: Optional[np.ndarray] = None, tvec: Optional[np.ndarray] = None,
                 apply_normalization: bool = True, blend_with_pnp: bool = True) -> Tuple[float, float]:
        """Calculate eye gaze angles from iris position with elliptical depth-aware normalization
        
        Uses IPPE plane depth for accurate ellipse-to-rectangle projection for pupil tracking.
        Can use predicted screen position for edge-aware sensitivity boost.
        
        Args:
            landmarks: Face landmarks from MediaPipe
            eye_indices: Dictionary with eye landmark indices
            distance: User-provided distance from screen (cm)
            brightness: Frame brightness score (0-1) for lighting compensation
            plane_depth: Optional plane depth from IPPE for ellipse projection
            screen_width: Optional screen width for edge detection
            screen_height: Optional screen height for edge detection
            predicted_screen_x: Optional predicted screen X position for edge boost
            predicted_screen_y: Optional predicted screen Y position for edge boost
        """
        def get_lm(idx):
            p = landmarks[idx]
            return np.array([p['x'] * self.FW, p['y'] * self.FH])
        
        inner = get_lm(eye_indices['in'])
        outer = get_lm(eye_indices['out'])
        top = get_lm(eye_indices['top'])
        bottom = get_lm(eye_indices['bot'])
        iris = get_lm(eye_indices['iris'])
        
        # Eye center (matches JavaScript: (ix + ox + tx + bx) * 0.25)
        center = (inner + outer + top + bottom) * 0.25
        
        # Iris offset from center
        delta = iris - center
        
        # Horizontal axis (normalized) - matches JavaScript exactly
        h_axis = outer - inner
        h_len = np.linalg.norm(h_axis)
        if h_len < 1e-6:
            h_len = 1
        h_axis /= h_len
        
        # Vertical axis (normalized) - matches JavaScript exactly
        v_axis = bottom - top
        v_len = np.linalg.norm(v_axis)
        if v_len < 1e-6:
            v_len = 1
        v_axis /= v_len
        
        # Calculate horizontal and vertical components in eye space
        delta_x = np.dot(delta, h_axis)  # Horizontal component
        delta_y = np.dot(delta, v_axis)  # Vertical component
        
        # Quaternion-based gaze tracking model with elliptical normalization
        # Quaternion q = (w, x, y, z) encodes:
        #   w: depth-compensated sensitivity scale
        #   x, y: elliptically-normalized gaze direction components
        #   z: edge-reaching and directional enhancement factor
        
        # Elliptical normalization: account for asymmetric eye movement (wider horizontal, narrower vertical)
        # Base ellipse axes (at reference distance of 50cm)
        base_ellipse_a = 18.0  # Horizontal semi-axis (wider)
        base_ellipse_b = 10.0  # Vertical semi-axis (narrower)
        
        # Calculate position in ellipse for vector field correction (before depth scaling)
        # This will be used to apply corneal model corrections
        raw_normalized_x = delta_x / base_ellipse_a if abs(base_ellipse_a) > 1e-6 else 0.0
        raw_normalized_y = delta_y / base_ellipse_b if abs(base_ellipse_b) > 1e-6 else 0.0
        raw_normalized_distance = math.sqrt(raw_normalized_x * raw_normalized_x + raw_normalized_y * raw_normalized_y)
        
        # Calculate base depth compensation
        reference_distance = 50.0
        if plane_depth is not None:
            # Blend IPPE plane depth with user-provided distance for stability
            blended_depth = plane_depth * 0.7 + distance * 0.3
            blended_depth = max(20.0, min(150.0, blended_depth))
            base_depth_scale = reference_distance / blended_depth
        else:
            base_depth_scale = reference_distance / max(distance, 20.0)
        
        # Apply corneal vector field corrections to depth and translation
        # Vector field provides position-dependent corrections (stronger at edges)
        # This improves edge accuracy while maintaining center accuracy
        if raw_normalized_distance > 1e-6:
            # Calculate edge factor: increases from 0 at center to 1 at edge
            edge_factor = min(raw_normalized_distance / 1.5, 1.0)
            
            # Corner factor: stronger correction in diagonal directions
            raw_angle = math.atan2(raw_normalized_y, raw_normalized_x)
            corner_angles = [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]
            min_corner_dist_raw = min([min(abs(raw_angle - ca), abs(2*math.pi - abs(raw_angle - ca))) 
                                      for ca in corner_angles])
            corner_factor = math.cos(min_corner_dist_raw * 2.0)
            
            # Combined correction strength
            correction_strength = edge_factor * (1.0 + corner_factor * 0.5)
            
            # Depth correction: adjust depth scale based on position
            # At edges, perspective distortion affects depth estimation
            depth_correction = 1.0 + correction_strength * 0.15  # Up to 15% correction at edges
            
            # Translation correction: compensate for edge perspective distortion
            translation_correction_x = raw_normalized_x * correction_strength * 0.1
            translation_correction_y = raw_normalized_y * correction_strength * 0.1
        else:
            # At center: minimal corrections (ellipse model works well here)
            depth_correction = 1.0
            translation_correction_x = 0.0
            translation_correction_y = 0.0
        
        # Apply depth correction from vector field
        depth_scale = base_depth_scale * depth_correction
        
        # Apply depth scaling to ellipse axes (with vector field correction)
        ellipse_a = base_ellipse_a * depth_scale
        ellipse_b = base_ellipse_b * depth_scale
        
        # Normalize to ellipse space: this corrects vertical bias
        # Critical: divide by semi-axes BEFORE creating quaternion to ensure proper normalization
        # Apply translation corrections from vector field
        corrected_delta_x = delta_x + translation_correction_x * base_ellipse_a
        corrected_delta_y = delta_y + translation_correction_y * base_ellipse_b
        
        normalized_x = corrected_delta_x / ellipse_a if abs(ellipse_a) > 1e-6 else 0.0
        normalized_y = corrected_delta_y / ellipse_b if abs(ellipse_b) > 1e-6 else 0.0
        
        # Calculate normalized magnitude in ellipse space
        # This gives us the distance from center in normalized ellipse coordinates
        ellipse_normalized_distance = math.sqrt(normalized_x * normalized_x + normalized_y * normalized_y)
        
        # Clamp for stability (allow up to 3.0x ellipse to reach full screen edges)
        # Increased from 2.5 to 3.0 to allow reaching 100% of screen
        if ellipse_normalized_distance > 3.0:
            scale_factor = 3.0 / ellipse_normalized_distance
            normalized_x *= scale_factor
            normalized_y *= scale_factor
            ellipse_normalized_distance = 3.0
        
        # Calculate angle in normalized ellipse space
        movement_angle = math.atan2(normalized_y, normalized_x)
        
        # Quaternion components:
        # w: encodes depth-compensated sensitivity with EXPONENTIAL scaling
        # Extremely sensitive at edges, especially vertically
        # Exponential sensitivity: sensitivity increases exponentially with distance from center
        if ellipse_normalized_distance > 1e-6:
            # Exponential scaling: base^distance
            # At center (distance=0): sensitivity = 1.0
            # At edge (distance=1.0): sensitivity = exp_base
            # At far edge (distance=2.5): sensitivity = exp_base^2.5
            exp_base = 2.5  # Exponential base - higher = more aggressive scaling
            exponential_sensitivity = math.pow(exp_base, ellipse_normalized_distance)
            
            # Vertical-specific exponential boost (especially sensitive vertically)
            # Vertical movements need much more sensitivity
            vertical_component = abs(normalized_y)
            vertical_exp_boost = math.pow(3.0, vertical_component)  # Exponential boost for vertical (base 3.0)
            
            # Edge-specific exponential boost (extremely sensitive at edges)
            # Edge proximity: 0 at center, 1.0 at edge
            edge_proximity_factor = min(ellipse_normalized_distance / 1.0, 1.0)
            edge_exp_boost = math.pow(2.8, edge_proximity_factor)  # Exponential boost for edges (base 2.8)
            
            # Combine exponential sensitivities
            # Vertical gets highest priority, then edge proximity, then general distance
            distance_sensitivity = exponential_sensitivity * vertical_exp_boost * edge_exp_boost
        else:
            distance_sensitivity = 1.0
        
        quat_w = depth_scale * distance_sensitivity
        
        # x, y: encode elliptically-normalized gaze direction
        # These are already normalized to ellipse space, so use directly
        quat_x = normalized_x
        quat_y = normalized_y
        
        # z: encodes edge-reaching and corner enhancement
        # Corner detection: diagonal movements get boost
        corner_angles = [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]
        min_corner_dist = min([min(abs(movement_angle - ca), abs(2*math.pi - abs(movement_angle - ca))) 
                               for ca in corner_angles])
        corner_factor = math.cos(min_corner_dist * 2.0)  # 1.0 at corner, 0.0 at axis
        
        # Edge factor: further from center = more edge enhancement
        # Use ellipse_normalized_distance instead of normalized_magnitude
        edge_factor = min(ellipse_normalized_distance, 1.0)  # 0.0 at center, 1.0 at edge
        
        # Combine corner and edge factors
        quat_z = corner_factor * 0.6 + edge_factor * 0.4
        
        # Quaternion normalization (preserves relative scaling)
        quat_mag = math.sqrt(quat_w*quat_w + quat_x*quat_x + quat_y*quat_y + quat_z*quat_z)
        if quat_mag > 1e-6:
            quat_w_norm = quat_w / quat_mag
            quat_x_norm = quat_x / quat_mag
            quat_y_norm = quat_y / quat_mag
            quat_z_norm = quat_z / quat_mag
        else:
            quat_w_norm = quat_w
            quat_x_norm = quat_x
            quat_y_norm = quat_y
            quat_z_norm = quat_z
        
        # Quaternion-based projection: apply rotation and scaling
        # Unwrapping ellipse to rectangle (screen): corners and vertical edges need high sensitivity
        # When unwrapping an ellipse to a rectangular screen, the geometric transformation
        # requires much higher sensitivity at corners and vertical edges to reach screen boundaries
        
        # Calculate position in normalized ellipse space for unwrapping sensitivity
        ellipse_pos_x = normalized_x
        ellipse_pos_y = normalized_y
        ellipse_dist = ellipse_normalized_distance
        
        # Recalculate corner factor for unwrapping (same as quaternion calculation)
        corner_angles = [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]
        min_corner_dist_unwrap = min([min(abs(movement_angle - ca), abs(2*math.pi - abs(movement_angle - ca))) 
                                     for ca in corner_angles])
        corner_factor_unwrap = math.cos(min_corner_dist_unwrap * 2.0)  # 1.0 at corner, 0.0 at axis
        
        # Unwrapping sensitivity: EXTREMELY high at edges, exponential scaling
        # The ellipse model unwraps to rectangular screen - edges need extreme sensitivity
        # Exponential sensitivity increases dramatically as pupil moves away from center
        
        # Detect if we're approaching ellipse edge (which maps to screen edge)
        # Higher boost when ellipse_normalized_distance is large (near ellipse edge)
        edge_proximity = min(ellipse_normalized_distance / 1.5, 1.0)  # 0 at center, 1.0 at edge
        
        # Exponential unwrapping boost: extremely sensitive at edges
        # Base exponential scaling for unwrapping
        unwrap_exp_base = 3.2  # High exponential base for extreme edge sensitivity
        unwrap_exponential = math.pow(unwrap_exp_base, edge_proximity)  # Exponential scaling
        
        # Corners (diagonal): EXTREME sensitivity boost (ellipse corners map to screen corners)
        # Exponential boost for corners
        corner_exp_boost = math.pow(4.0, corner_factor_unwrap)  # Up to 4.0^1.0 = 4.0x at corners
        corner_boost = corner_factor_unwrap * 3.5  # Additional linear boost
        
        # Vertical edges: EXTREME sensitivity (ellipse top/bottom map to screen top/bottom)
        # Vertical movement is naturally smaller, needs MUCH more boost
        # Exponential vertical boost
        vertical_exp_boost = math.pow(3.5, abs(ellipse_pos_y))  # Exponential: up to 3.5^1.0 = 3.5x
        vertical_edge_boost = abs(ellipse_pos_y) * 3.0  # Additional linear boost (up to 3.0x)
        
        # Horizontal edges: high boost
        horizontal_edge_boost = abs(ellipse_pos_x) * 2.0  # Up to 2.0x at horizontal edges
        
        # Combine all exponential and linear boosts
        # Exponential scaling dominates at edges
        unwrapping_boost_base = 1.0 + corner_boost + vertical_edge_boost + horizontal_edge_boost * 0.5
        unwrapping_boost_raw = unwrapping_boost_base * unwrap_exponential * corner_exp_boost * vertical_exp_boost
        
        # Normalize unwrapping boost to prevent bias from exponential scaling
        # The exponential boosts can cause directional bias, so we normalize based on ellipse geometry
        # Ellipse unwrapping bias: exponential boosts favor certain directions (corners, vertical)
        # We normalize to maintain consistent sensitivity across all directions
        
        # Calculate directional bias factor
        # Bias is strongest at corners and vertical edges
        # Normalize by expected boost at this angle
        angle_bias_factor = 1.0
        if abs(normalized_x) > 1e-6 or abs(normalized_y) > 1e-6:
            # Calculate what the boost would be for uniform scaling
            # This is the "expected" boost if we didn't have directional bias
            uniform_boost = 1.0 + edge_proximity * 1.2  # Moderate uniform boost
            
            # Actual boost with directional bias
            actual_boost = unwrapping_boost_raw
            
            # Normalize: if actual boost is too high relative to uniform, reduce it
            # This prevents excessive bias toward corners/edges
            # Increased max_bias_ratio to allow reaching screen edges (100% coverage)
            max_bias_ratio = 4.0  # Increased from 2.5 to 4.0 to reach full screen
            if actual_boost > uniform_boost * max_bias_ratio:
                # Normalize to prevent excessive bias
                normalization = uniform_boost * max_bias_ratio / actual_boost
                unwrapping_boost = unwrapping_boost_raw * normalization
            else:
                unwrapping_boost = unwrapping_boost_raw
        else:
            unwrapping_boost = unwrapping_boost_raw
        
        # Screen edge detection: if we have predicted screen position, detect edge proximity
        # and apply additional boost to help reach edges
        screen_edge_boost = 1.0
        if screen_width and screen_height and predicted_screen_x is not None and predicted_screen_y is not None:
            # Normalize screen position
            norm_x = predicted_screen_x / screen_width if screen_width > 0 else 0.5
            norm_y = predicted_screen_y / screen_height if screen_height > 0 else 0.5
            
            # Calculate distance to nearest edge
            edge_margin = 0.2  # 20% margin from edges
            dist_left = norm_x
            dist_right = 1.0 - norm_x
            dist_top = norm_y
            dist_bottom = 1.0 - norm_y
            min_edge_dist = min(dist_left, dist_right, dist_top, dist_bottom)
            
            # Apply boost when approaching screen edges
            if min_edge_dist < edge_margin:
                # Linear boost: 1.0 at edge_margin, up to 1.5x at edge (min_edge_dist = 0)
                screen_edge_boost = 1.0 + (edge_margin - min_edge_dist) / edge_margin * 0.5
                
                # Extra boost for corners
                if dist_left < edge_margin and dist_top < edge_margin or \
                   dist_left < edge_margin and dist_bottom < edge_margin or \
                   dist_right < edge_margin and dist_top < edge_margin or \
                   dist_right < edge_margin and dist_bottom < edge_margin:
                    screen_edge_boost *= 1.2  # 20% extra for corners
        
        # Combine unwrapping boosts: prioritize corners and vertical, with screen edge detection
        # All exponential boosts are already included in unwrapping_boost calculation above
        unwrapping_boost = unwrapping_boost * screen_edge_boost
        
        # Edge enhancement for quaternion projection
        # Exponential enhancement at edges for extreme sensitivity
        edge_enhancement_base = 1.0 + quat_z_norm * 1.5  # Base enhancement (up to 2.5x)
        # Additional exponential boost for edge regions
        edge_exp_enhancement = math.pow(1.8, quat_z_norm)  # Exponential: up to 1.8x
        edge_enhancement = edge_enhancement_base * edge_exp_enhancement
        
        # Project elliptically-normalized gaze direction with unwrapping boost
        # quat_x and quat_y are already in normalized ellipse space, so scale back to physical space
        # Apply unwrapping boost with directional normalization to prevent bias
        projected_x_raw = quat_x_norm * quat_w_norm * edge_enhancement * unwrapping_boost * ellipse_a
        projected_y_raw = quat_y_norm * quat_w_norm * edge_enhancement * unwrapping_boost * ellipse_b
        
        # Normalize projection to prevent bias from exponential unwrapping
        # The exponential unwrapping can cause systematic bias in certain directions
        # We normalize based on ellipse geometry to maintain consistent behavior
        
        # Calculate projection magnitude
        projection_magnitude = math.sqrt(projected_x_raw * projected_x_raw + projected_y_raw * projected_y_raw)
        
        # Expected projection magnitude based on normalized ellipse position
        # This accounts for the natural ellipse shape (wider horizontal, narrower vertical)
        # The expected magnitude should scale with ellipse_normalized_distance
        # But account for ellipse aspect ratio (a vs b)
        ellipse_aspect_ratio = ellipse_b / ellipse_a if abs(ellipse_a) > 1e-6 else 1.0
        # Expected magnitude in ellipse-normalized space, scaled by ellipse axes
        # Account for exponential boosts that will be applied - expect higher magnitude at edges
        expected_mag_x = abs(normalized_x) * ellipse_a
        expected_mag_y = abs(normalized_y) * ellipse_b
        expected_projection_mag = math.sqrt(expected_mag_x * expected_mag_x + expected_mag_y * expected_mag_y)
        
        # Apply unwrapping boost to expected magnitude
        # The unwrapping boost already accounts for exponential scaling, so use it directly
        # But also account for exponential sensitivity at edges - expected should be higher
        edge_sensitivity_factor = 1.0 + (ellipse_normalized_distance / 3.0) * 1.5  # Up to 2.5x at edges
        expected_projection_mag_with_boost = expected_projection_mag * unwrapping_boost * edge_sensitivity_factor
        
        # Normalize actual projection to expected (with boost) to prevent bias
        # This ensures the exponential boosts don't cause systematic directional bias
        # Increased max_variance to allow reaching full screen edges (100% coverage)
        if projection_magnitude > 1e-6 and expected_projection_mag_with_boost > 1e-6:
            # Calculate normalization factor
            # Allow more variance (up to 3.0x expected) to reach screen edges
            max_variance = 3.0  # Increased from 1.5 to 3.0 to reach full screen
            if projection_magnitude > expected_projection_mag_with_boost * max_variance:
                # Normalize to prevent excessive bias
                normalization = expected_projection_mag_with_boost * max_variance / projection_magnitude
                projected_x = projected_x_raw * normalization
                projected_y = projected_y_raw * normalization
            else:
                # Within acceptable range
                projected_x = projected_x_raw
                projected_y = projected_y_raw
        else:
            projected_x = projected_x_raw
            projected_y = projected_y_raw
        
        # Convert to gaze angles with EXTREME sensitivity, especially vertically
        # Exponential sensitivity scaling based on position in ellipse
        # Vertical gets exponential boost, edges get exponential boost
        
        # Base sensitivity (higher for extreme sensitivity to reach full screen)
        base_sensitivity = 2.2  # Increased from 1.8 to 2.2 to reach 100% of screen
        
        # Vertical exponential boost: extremely sensitive vertically
        # Vertical component gets exponential scaling
        vertical_exp_factor = math.pow(2.2, abs(normalized_y))  # Exponential: up to 2.2^1.0 = 2.2x
        vertical_extra_boost = 1.0 + abs(normalized_y) * 1.5  # Additional linear boost
        
        # Horizontal scaling (moderate exponential boost)
        horizontal_exp_factor = math.pow(1.5, abs(normalized_x))  # Exponential: up to 1.5x
        
        # Apply exponential scaling to DEG values with normalization to prevent bias
        # Vertical gets much higher sensitivity due to exponential boost
        horizontal_scale_raw = self.DEG_X * base_sensitivity * horizontal_exp_factor
        vertical_scale_raw = self.DEG_Y * base_sensitivity * vertical_exp_factor * vertical_extra_boost
        
        # Normalize exponential scales to prevent bias from exponential unwrapping
        # The exponential boosts can cause vertical bias, so we normalize to maintain balance
        # Allow vertical to be higher (natural asymmetry), but prevent excessive bias
        
        # Calculate scale ratio (vertical/horizontal)
        scale_ratio = vertical_scale_raw / max(horizontal_scale_raw, 1e-6)
        
        # Maximum allowed vertical/horizontal ratio (prevents excessive vertical bias)
        # Natural ratio is ~2.5 (from DEG_Y/DEG_X), allow up to 5.5 with exponential boosts to reach full screen
        max_vertical_ratio = 5.5  # Increased from 4.0 to 5.5 to reach full screen vertically
        if scale_ratio > max_vertical_ratio:
            # Normalize vertical scale to prevent excessive bias
            vertical_scale = horizontal_scale_raw * max_vertical_ratio
        else:
            vertical_scale = vertical_scale_raw
        
        horizontal_scale = horizontal_scale_raw
        
        # Calculate angles
        angle_x_raw = projected_x * horizontal_scale
        angle_y_raw = projected_y * vertical_scale
        
        # Apply depth-based normalization for distance independence
        # Extract depth from tvec if available, or use plane_depth
        face_depth = 50.0  # Default reference depth
        if tvec is not None:
            tvec_flat = tvec.flatten()
            if len(tvec_flat) > 2:
                face_depth = float(abs(tvec_flat[2]))
                face_depth = max(20.0, min(150.0, face_depth))
        elif plane_depth is not None:
            face_depth = plane_depth
            face_depth = max(20.0, min(150.0, face_depth))
        
        # Reference depth for normalization (50cm typical viewing distance)
        reference_depth = 50.0
        depth_scale = reference_depth / face_depth  # < 1.0 when closer, > 1.0 when farther
        
        # Apply depth-based scaling: closer = more sensitive, farther = less sensitive
        # But we want to compensate for distance: farther faces need more angle for same screen movement
        # So we use inverse depth scale (farther = more movement needed, so scale up angles)
        if apply_normalization:
            depth_sensitivity_scale = 1.0 / depth_scale  # Inverse: compensates for distance
            # Clamp depth scaling to reasonable range (0.7x to 1.5x)
            depth_sensitivity_scale = max(0.7, min(1.5, depth_sensitivity_scale))
            angle_x_raw *= depth_sensitivity_scale
            angle_y_raw *= depth_sensitivity_scale
        
        # Apply head angle and position normalization to fix downward bias
        # Calculate viewing angle from depth for head angle normalization
        viewing_angle = 0.0
        if landmarks:
            try:
                viewing_angle = self.calculate_viewing_angle_from_depth(landmarks)
            except:
                pass
        
        # Calculate head position normalization (vertical and horizontal offset from screen center)
        # This accounts for where the head is positioned relative to the screen
        head_position_offset_y = 0.0
        head_position_offset_x = 0.0
        head_position_pitch_offset = 0.0
        head_position_yaw_offset = 0.0
        if landmarks:
            try:
                # Use nose tip as reference for head center
                nose_tip_idx = 1
                if nose_tip_idx < len(landmarks):
                    nose_x = landmarks[nose_tip_idx]['x']  # Normalized X position (0-1, 0 = left)
                    nose_y = landmarks[nose_tip_idx]['y']  # Normalized Y position (0-1, 0 = top)
                    
                    # Head position normalization: compensate for head position in camera frame
                    # This ensures neutral gaze (looking straight) maps to screen center regardless of head position
                    
                    # Vertical position: frame center is at 0.5, screen center should be at screen_height/2
                    # If head is above frame center (nose_y < 0.5), we need positive pitch offset to look down to center
                    # If head is below frame center (nose_y > 0.5), we need negative pitch offset to look up to center
                    head_position_offset_y = (0.5 - nose_y)  # Range: -0.5 to 0.5 (0.5 when head at top, -0.5 at bottom)
                    # Convert to screen-space offset and then to angle
                    # Scale factor accounts for projection geometry
                    frame_relative_y = head_position_offset_y  # Already normalized [-0.5, 0.5]
                    # Convert to angle offset (degrees): frame offset maps to screen offset
                    # Increased scale factor for better head position compensation
                    head_position_pitch_offset = frame_relative_y * 35.0  # Increased from 25.0 (degrees)
                    
                    # Horizontal position: frame center is at 0.5
                    # If head is left of frame center (nose_x < 0.5), we need positive yaw offset to look right to center
                    # If head is right of frame center (nose_x > 0.5), we need negative yaw offset to look left to center
                    head_position_offset_x = (0.5 - nose_x)  # Range: -0.5 to 0.5 (0.5 when head at left, -0.5 at right)
                    frame_relative_x = head_position_offset_x  # Already normalized [-0.5, 0.5]
                    # Convert to angle offset (degrees)
                    # Increased scale factor for better head position compensation
                    head_position_yaw_offset = frame_relative_x * 30.0  # Increased from 20.0 (degrees)
            except:
                pass
        
        # Apply head angle normalization: compensate for viewing angle
        if apply_normalization:
            # Viewing angle: positive = looking up, negative = looking down
            # When viewing angle is positive (head tilted up to look at screen), we need to compensate down
            # This ensures neutral head pose corresponds to center screen gaze
            # Increased compensation for better head angle normalization
            viewing_angle_compensation = -math.degrees(viewing_angle) * 0.85  # Increased from 0.75 (85%)
            angle_y_raw += viewing_angle_compensation
            
            # Apply head position normalization: compensate for vertical and horizontal head position
            angle_y_raw += head_position_pitch_offset
            angle_x_raw += head_position_yaw_offset
        
        # Final normalization: prevent bias from exponential unwrapping
        # Normalize based on ellipse-normalized distance to maintain consistent scaling
        # The exponential boosts should enhance sensitivity but not introduce systematic bias
        
        # Expected angle magnitude based on normalized ellipse position
        # This accounts for the ellipse geometry and normalized scaling (after bias correction)
        # Use the normalized scales (not raw) to calculate expected
        # Account for exponential boosts - expected should be higher at edges
        expected_angle_x = abs(normalized_x) * horizontal_scale
        expected_angle_y = abs(normalized_y) * vertical_scale
        expected_angle_mag_base = math.sqrt(expected_angle_x * expected_angle_x + expected_angle_y * expected_angle_y)
        # Apply edge sensitivity factor to expected magnitude (exponential boosts increase expected)
        edge_angle_factor = 1.0 + (ellipse_normalized_distance / 3.0) * 1.8  # Up to 2.8x at edges
        expected_angle_mag = expected_angle_mag_base * edge_angle_factor
        
        # Actual angle magnitude
        angle_magnitude = math.sqrt(angle_x_raw * angle_x_raw + angle_y_raw * angle_y_raw)
        
        # Normalize to prevent bias: if actual is too far from expected, normalize
        # Increased max_boost_ratio to allow reaching full screen edges (100% coverage)
        max_boost_ratio = 4.0  # Increased from 2.5 to 4.0 to reach full screen
        if angle_magnitude > 1e-6 and expected_angle_mag > 1e-6:
            if angle_magnitude > expected_angle_mag * max_boost_ratio:
                # Normalize to prevent excessive bias
                normalization = expected_angle_mag * max_boost_ratio / angle_magnitude
                angle_x = angle_x_raw * normalization
                angle_y = angle_y_raw * normalization
            else:
                # Within acceptable range
                angle_x = angle_x_raw
                angle_y = angle_y_raw
        else:
            angle_x = angle_x_raw
            angle_y = angle_y_raw
        
        # Enhanced lighting compensation for quaternion-based gaze tracking
        # Lighting affects detection quality and requires adaptive compensation
        # More aggressive reduction for bright light sources to prevent bias
        lighting_compensation = 1.0
        
        if brightness < 0.35:
            # Very low light: moderate reduction but maintain responsiveness
            # Scale from 0.85x at 0.2 brightness to 1.0x at 0.35 brightness
            lighting_compensation = 0.85 + ((brightness - 0.2) / 0.15) * 0.15 if brightness > 0.2 else 0.85
            # Additional compensation: apply small boost to compensate for reduced noise in very low light
            lighting_compensation *= 1.1  # 10% boost to maintain sensitivity
        elif brightness < 0.45:
            # Low light: slight reduction
            lighting_compensation = 0.95 + (brightness - 0.35) / 0.1 * 0.05
        elif brightness > 0.75:
            # Bright light/glare: much more aggressive reduction to prevent bias from light sources
            # Exceptional brightness (like lamp in dark room) needs very strong compensation
            # Scale from 0.5x at 0.75 brightness to 0.3x at 1.0 brightness (was 0.6x to 0.4x)
            lighting_compensation = 0.5 - ((brightness - 0.75) / 0.25) * 0.2
            # Apply additional reduction for stability and bias prevention
            lighting_compensation *= 0.80  # Additional 20% reduction (was 0.85 = 15%) to prevent bias
            
            # Apply even more reduction for extreme brightness (> 0.9)
            if brightness > 0.9:
                lighting_compensation *= 0.75  # Additional 25% reduction for extreme brightness
        elif brightness > 0.65:
            # Moderately bright: more reduction to prevent bias
            lighting_compensation = 0.80 - ((brightness - 0.65) / 0.1) * 0.15  # 0.80 to 0.65 range (was 0.9-0.8)
        
        angle_x *= lighting_compensation
        angle_y *= lighting_compensation
        
        # Detect and correct light source bias
        # Bright light sources can cause systematic bias in gaze direction
        # Track persistent bias in bright conditions and compensate
        if brightness > 0.7:
            # In bright light, detect if there's a persistent directional bias
            # This would be stored in a class variable, but for now we apply immediate correction
            # Reduce sensitivity more aggressively to prevent bias accumulation
            bias_reduction = 0.85  # Additional 15% reduction in bright light
            angle_x *= bias_reduction
            angle_y *= bias_reduction
        
        # Apply damping to prevent overshoot and bias accumulation
        # Damping factor reduces sensitivity for large movements
        movement_magnitude = math.sqrt(angle_x * angle_x + angle_y * angle_y)
        if movement_magnitude > 5.0:  # If movement is large (degrees)
            # Apply progressive damping: larger movements get more damping
            damping_factor = 1.0 - min((movement_magnitude - 5.0) / 10.0, 0.3)  # Up to 30% damping
            angle_x *= damping_factor
            angle_y *= damping_factor
        
        # Blend with PNP-based gaze if head pose is available
        # PNP component gradually takes over at edges
        if rot_mat is not None and tvec is not None:
            try:
                # Calculate PNP-based gaze (with lighting compensation and normalization)
                # Use ellipse-normalized distance to determine blending (not predicted screen position)
                # This ensures center uses ellipse, edges use PNP
                pnp_result = self.calculate_pnp_gaze(
                    landmarks, eye_indices, rot_mat, tvec, brightness,
                    ellipse_normalized_distance, apply_normalization
                )
                if pnp_result is None or not isinstance(pnp_result, tuple) or len(pnp_result) < 3:
                    # If PNP calculation fails, skip blending and use ellipse only
                    pnp_result = None
                else:
                    pnp_angle_x, pnp_angle_y, edge_factor = pnp_result
            except Exception as e:
                # If PNP calculation fails, skip blending and use ellipse only
                pnp_result = None
            
            if pnp_result is not None:
                # Blend ellipse and PNP based on edge proximity
                if blend_with_pnp:
                    # At center (edge_factor = 0.0): 100% ellipse, 0% PNP
                    # At edges (edge_factor = 1.0): 0% ellipse, 100% PNP
                    # Smooth transition using exponential curve
                    pnp_weight = math.pow(edge_factor, 1.5)  # Exponential transition (1.5 = smooth)
                    ellipse_weight = 1.0 - pnp_weight
                    
                    # Blend the angles
                    angle_x_blended = angle_x * ellipse_weight + pnp_angle_x * pnp_weight
                    angle_y_blended = angle_y * ellipse_weight + pnp_angle_y * pnp_weight
                    
                    # Apply Mahalanobis-Domain Mapping and differential geometry for corner precision
                    # This improves accuracy at screen corners using statistical domain mapping and curvature modeling
                    if screen_width and screen_height and predicted_screen_x is not None and predicted_screen_y is not None:
                        try:
                            angle_x_corrected, angle_y_corrected = self.apply_mahalanobis_corner_mapping(
                                angle_x_blended, angle_y_blended,
                                predicted_screen_x, predicted_screen_y,
                                screen_width, screen_height,
                                ellipse_normalized_distance
                            )
                            return angle_x_corrected, angle_y_corrected
                        except Exception:
                            # If corner mapping fails, return blended result
                            return angle_x_blended, angle_y_blended
                    else:
                        return angle_x_blended, angle_y_blended
        
        # If PNP blending failed or wasn't requested, return ellipse-only result
        return angle_x, angle_y
    
    def apply_mahalanobis_corner_mapping(self, angle_x: float, angle_y: float,
                                        screen_x: float, screen_y: float,
                                        screen_width: int, screen_height: int,
                                        ellipse_normalized_distance: float) -> Tuple[float, float]:
        """Apply Mahalanobis-Domain Mapping and differential geometry for corner precision
        
        Uses statistical domain mapping (Mahalanobis distance) and differential geometry
        to account for screen curvature at corners, improving accuracy.
        
        Args:
            angle_x, angle_y: Blended gaze angles
            screen_x, screen_y: Predicted screen position
            screen_width, screen_height: Screen dimensions
            ellipse_normalized_distance: Normalized distance in ellipse space (for corner detection)
        
        Returns:
            Corrected (angle_x, angle_y) with corner precision enhancements
        """
        # Normalize screen coordinates to [0, 1]
        norm_x = screen_x / screen_width if screen_width > 0 else 0.5
        norm_y = screen_y / screen_height if screen_height > 0 else 0.5
        
        # Calculate corner proximity using differential geometry
        # Corners are modeled as curved surfaces with higher curvature
        # Distance to each corner
        dist_top_left = math.sqrt(norm_x * norm_x + norm_y * norm_y)
        dist_top_right = math.sqrt((1.0 - norm_x) * (1.0 - norm_x) + norm_y * norm_y)
        dist_bottom_left = math.sqrt(norm_x * norm_x + (1.0 - norm_y) * (1.0 - norm_y))
        dist_bottom_right = math.sqrt((1.0 - norm_x) * (1.0 - norm_x) + (1.0 - norm_y) * (1.0 - norm_y))
        
        min_corner_dist = min(dist_top_left, dist_top_right, dist_bottom_left, dist_bottom_right)
        
        # Corner region: within 30% of screen from any corner
        corner_threshold = 0.3
        is_in_corner = min_corner_dist < corner_threshold
        
        if not is_in_corner or ellipse_normalized_distance < 0.7:
            # Not in corner region or too close to center: minimal correction
            return angle_x, angle_y
        
        # Calculate corner strength (0.0 at threshold, 1.0 at corner)
        corner_strength = 1.0 - (min_corner_dist / corner_threshold)
        corner_strength = math.pow(corner_strength, 0.8)  # Smooth falloff
        
        # Mahalanobis-Domain Mapping: Account for covariance in angle-to-screen mapping
        # At corners, the mapping has different variance in different directions
        # Use Mahalanobis distance to normalize the domain transformation
        
        # Calculate expected covariance matrix based on corner position
        # Variance is higher in the direction away from the corner
        # This accounts for the fact that gaze angles map to screen positions with different precision at corners
        
        # Determine which corner we're closest to
        corner_angles = [
            (math.atan2(norm_y, norm_x), dist_top_left),  # Top-left
            (math.atan2(norm_y, 1.0 - norm_x), dist_top_right),  # Top-right
            (math.atan2(1.0 - norm_y, norm_x), dist_bottom_left),  # Bottom-left
            (math.atan2(1.0 - norm_y, 1.0 - norm_x), dist_bottom_right)  # Bottom-right
        ]
        corner_angles.sort(key=lambda x: x[1])  # Sort by distance
        closest_corner_angle = corner_angles[0][0]
        
        # Calculate angle direction relative to corner
        angle_direction = math.atan2(angle_y, angle_x)
        angle_to_corner = abs(angle_direction - closest_corner_angle)
        angle_to_corner = min(angle_to_corner, 2.0 * math.pi - angle_to_corner)
        
        # Mahalanobis distance: variance is higher perpendicular to corner direction
        # The mapping from angles to screen positions has anisotropic covariance at corners
        angle_magnitude = math.sqrt(angle_x * angle_x + angle_y * angle_y)
        
        if angle_magnitude > 1e-6:
            # Calculate covariance matrix eigenvalues (variance in principal directions)
            # Variance along corner direction: lower (more precise)
            # Variance perpendicular to corner: higher (less precise)
            angle_to_corner_normalized = angle_to_corner / (math.pi / 2.0)  # Normalize to [0, 1]
            
            # Principal variance along corner direction (smaller)
            variance_along = 0.5 + angle_to_corner_normalized * 0.5  # 0.5 to 1.0
            # Principal variance perpendicular to corner (larger at corners)
            variance_perp = 1.5 - angle_to_corner_normalized * 0.5  # 1.5 to 1.0
            
            # Mahalanobis distance accounts for this covariance
            # Scale correction: reduce variance in high-variance direction
            mahalanobis_scale = math.sqrt(variance_along / variance_perp)
            
            # Apply correction based on corner strength and Mahalanobis scaling
            # At corners, we need to amplify angles more in the corner direction
            correction_factor = 1.0 + corner_strength * (mahalanobis_scale - 1.0) * 0.3  # Up to 15% correction
            
            # Apply correction to angle magnitude
            angle_x_corrected = angle_x * correction_factor
            angle_y_corrected = angle_y * correction_factor
            
            # Differential geometry: Account for screen surface curvature at corners
            # The screen is flat, but the mapping from gaze angles to screen positions
            # has curvature due to perspective projection
            # At corners, the effective curvature increases
            
            # Calculate curvature correction using second-order effects
            # Curvature is proportional to distance from center and corner proximity
            curvature_factor = 1.0 + corner_strength * 0.15  # Up to 15% curvature correction
            
            angle_x_corrected *= curvature_factor
            angle_y_corrected *= curvature_factor
            
            return angle_x_corrected, angle_y_corrected
        else:
            return angle_x, angle_y
    
    def calculate_edge_sensitivity_boost(self, x: float, y: float, 
                                        screen_width: int, screen_height: int) -> float:
        """Calculate sensitivity boost based on proximity to screen edges
        
        Detects when gaze is approaching screen edges and calculates necessary
        sensitivity boost to help ellipse model reach edges effectively.
        
        Args:
            x: Current gaze X coordinate
            y: Current gaze Y coordinate
            screen_width: Screen width
            screen_height: Screen height
        
        Returns:
            Sensitivity boost factor (1.0 = no boost, >1.0 = edge boost)
        """
        # Define edge regions (as fraction of screen dimension)
        edge_margin = 0.15  # 15% of screen from each edge is considered "edge region"
        
        # Calculate normalized position (0-1)
        norm_x = x / screen_width if screen_width > 0 else 0.5
        norm_y = y / screen_height if screen_height > 0 else 0.5
        
        # Calculate distance to nearest edge (normalized)
        # Distance from left/right edges
        dist_left = norm_x
        dist_right = 1.0 - norm_x
        dist_x = min(dist_left, dist_right)
        
        # Distance from top/bottom edges
        dist_top = norm_y
        dist_bottom = 1.0 - norm_y
        dist_y = min(dist_top, dist_bottom)
        
        # Minimum distance to any edge
        min_edge_dist = min(dist_x, dist_y)
        
        # Calculate boost factor based on edge proximity
        # More boost when closer to edges
        if min_edge_dist < edge_margin:
            # In edge region: calculate boost
            # Boost increases as we approach edge (min_edge_dist approaches 0)
            # Maximum boost at edge (when min_edge_dist = 0)
            # Linear interpolation: 1.0 at edge_margin, max_boost at 0
            max_boost = 1.8  # Up to 80% boost at edges
            boost_factor = 1.0 + (edge_margin - min_edge_dist) / edge_margin * (max_boost - 1.0)
            
            # Additional boost for corners (when both X and Y are near edges)
            corner_factor = 1.0
            if dist_x < edge_margin and dist_y < edge_margin:
                # In corner region
                corner_dist = max(dist_x, dist_y)
                corner_boost = 1.0 + (edge_margin - corner_dist) / edge_margin * 0.4  # Up to 40% extra for corners
                corner_factor = corner_boost
            
            # Additional boost for vertical edges (top/bottom)
            vertical_factor = 1.0
            if dist_y < dist_x:
                # Closer to vertical edge
                vertical_boost = 1.0 + (edge_margin - dist_y) / edge_margin * 0.3  # Up to 30% extra for vertical
                vertical_factor = vertical_boost
            
            return boost_factor * corner_factor * vertical_factor
        else:
            # Not in edge region: no boost
            return 1.0

    def project_gaze(self, angle_x: float, angle_y: float,
                     rot_mat: np.ndarray, tvec: np.ndarray,
                     is_left: bool, distance: float,
                     screen_width: int, screen_height: int) -> Tuple[float, float]:
        """Project gaze to frame coordinates (u, v) - matches JavaScript implementation exactly"""
        # Eye position in face coordinates (cm) - matches JavaScript: ey = 2.9 (not 3.5!)
        ex = -3.0 if is_left else 3.0
        ey = 2.9  # JavaScript uses 2.9, not 3.5
        ez = -2.7
        eye_pos = np.array([ex, ey, ez])
        
        # Transform eye to camera coordinates
        eye_cam = rot_mat @ eye_pos + tvec.flatten()
        ecx, ecy, ecz = eye_cam[0], eye_cam[1], eye_cam[2]
        
        # Gaze angles to radians - NO VERTICAL_BIAS in JavaScript version
        pax = angle_x * self.DEG_RAD
        pay = angle_y * self.DEG_RAD  # No bias added
        
        # Gaze direction in camera space - matches JavaScript exactly
        R = rot_mat
        gx = R[0, 2] + pax * R[0, 0] - pay * R[0, 1]
        gy = R[1, 2] + pax * R[1, 0] - pay * R[1, 1]
        gz = R[2, 2] + pax * R[2, 0] - pay * R[2, 1]
        
        # Normalize
        norm = np.sqrt(gx*gx + gy*gy + gz*gz)
        gx /= norm
        gy /= norm
        gz /= norm
        
        # Intersect with screen plane at distance
        dz = gz
        if abs(dz) < 1e-6:
            dz = 1e-6
        
        s = (distance - ecz) / dz
        if s <= 0:
            s = distance / max(1e-6, abs(dz))
        
        # Calculate intersection point
        iz = ecz + s * gz
        
        # Project to frame coordinates (u, v) - matches JavaScript exactly
        # JavaScript returns frame coordinates, not screen coordinates
        focal = self.camera_matrix[0, 0]
        if abs(iz) > 1e-9:
            # JavaScript: u = -((ecx + s*gx) / iz) * focal + this.FW*0.5
            u = -((ecx + s * gx) / iz) * focal + self.FW * 0.5
            v = ((ecy + s * gy) / iz) * focal + self.FH * 0.5
        else:
            u = self.FW * 0.5
            v = self.FH * 0.5
        
        # Return frame coordinates (u, v) - JavaScript maps to screen in calculateGaze
        return u, v

    def calculate_gaze(self, landmarks: List[Dict], screen_width: int, 
                      screen_height: int, distance: float = 50.0, 
                      smoothing: int = 5, brightness: float = 0.5) -> Optional[Tuple[int, int, Dict]]:
        """Calculate gaze - returns tuple (x, y, blink_info) where blink_info contains blink detection results"""
        if not landmarks or len(landmarks) < 478:
            return None
        
        # Detect blinking
        blink_info = self.detect_blink(landmarks, time.time())
        
        # Check if OpenCV is available
        if not HAS_OPENCV:
            print("OpenCV not available - cannot calculate gaze")
            return None
        
        try:
            # Get head pose with depth-based viewing angle compensation (standard ITERATIVE solver for gaze tracking)
            image_points = [[landmarks[i]['x'] * self.FW, landmarks[i]['y'] * self.FH] 
                           for i in self.HEAD_INDICES]
            # Pass landmarks for depth-based viewing angle calculation
            try:
                rvec, tvec, rot_mat = self.solve_pnp(image_points, landmarks=landmarks)
            except (ValueError, TypeError, Exception) as e:
                # If solve_pnp fails, return None
                print(f"PnP solve failed: {e}")
                return None
            
            # Get plane depth from IPPE for ellipse-to-rectangle projection in pupil tracking
            # IPPE provides more accurate depth for planar face model (better for ellipse projection)
            plane_depth = None
            try:
                ippe_result = self.solve_pnp_ippe(image_points)
                if ippe_result is not None and isinstance(ippe_result, tuple) and len(ippe_result) >= 1:
                    plane_depth, _ = ippe_result
                else:
                    plane_depth = None
            except Exception as e:
                # Fallback to None if IPPE fails
                plane_depth = None
            
            # First pass: calculate ellipse-based gaze for prediction
            # (needed for edge detection in eye_gaze)
            lax_pred, lay_pred = self.eye_gaze(landmarks, self.L_EYE, distance, brightness, plane_depth,
                                              screen_width, screen_height, None, None)
            rax_pred, ray_pred = self.eye_gaze(landmarks, self.R_EYE, distance, brightness, plane_depth,
                                              screen_width, screen_height, None, None)
            
            # Project predicted gaze to get screen position for edge detection
            lx_pred, ly_pred = self.project_gaze(lax_pred, lay_pred, rot_mat, tvec, True, distance,
                                                screen_width, screen_height)
            rx_pred, ry_pred = self.project_gaze(rax_pred, ray_pred, rot_mat, tvec, False, distance,
                                                screen_width, screen_height)
            sx_pred = ((lx_pred + rx_pred) * 0.5 / self.FW) * screen_width
            sy_pred = ((ly_pred + ry_pred) * 0.5 / self.FH) * screen_height
            
            # Calculate all gaze variations for debugging/visualization
            variations = {}
            
            # Helper function to project and convert to screen coordinates
            def project_to_screen(angle_x_l, angle_y_l, angle_x_r, angle_y_r):
                lx, ly = self.project_gaze(angle_x_l, angle_y_l, rot_mat, tvec, True, distance,
                                          screen_width, screen_height)
                rx, ry = self.project_gaze(angle_x_r, angle_y_r, rot_mat, tvec, False, distance,
                                          screen_width, screen_height)
                sx = ((lx + rx) * 0.5 / self.FW) * screen_width
                sy = ((ly + ry) * 0.5 / self.FH) * screen_height
                return max(0, min(screen_width - 1, sx)), max(0, min(screen_height - 1, sy))
            
            # 1. PNP Ellipse blended (with normalization) - this is the default
            lax, lay = self.eye_gaze(landmarks, self.L_EYE, distance, brightness, plane_depth,
                                    screen_width, screen_height, sx_pred, sy_pred,
                                    rot_mat, tvec, True, True)  # normalize=True, blend_with_pnp=True
            rax, ray = self.eye_gaze(landmarks, self.R_EYE, distance, brightness, plane_depth,
                                    screen_width, screen_height, sx_pred, sy_pred,
                                    rot_mat, tvec, True, True)  # normalize=True, blend_with_pnp=True
            variations['pnp_ellipse_norm'] = project_to_screen(lax, lay, rax, ray)
            
            # 2. PNP Ellipse blended (without normalization)
            try:
                pnp_ellipse_no_norm_l_x, pnp_ellipse_no_norm_l_y = self.eye_gaze(
                    landmarks, self.L_EYE, distance, brightness, plane_depth,
                    screen_width, screen_height, sx_pred, sy_pred,
                    rot_mat, tvec, False, True  # normalize=False, blend_with_pnp=True
                )
                pnp_ellipse_no_norm_r_x, pnp_ellipse_no_norm_r_y = self.eye_gaze(
                    landmarks, self.R_EYE, distance, brightness, plane_depth,
                    screen_width, screen_height, sx_pred, sy_pred,
                    rot_mat, tvec, False, True  # normalize=False, blend_with_pnp=True
                )
                variations['pnp_ellipse_no_norm'] = project_to_screen(pnp_ellipse_no_norm_l_x, pnp_ellipse_no_norm_l_y, pnp_ellipse_no_norm_r_x, pnp_ellipse_no_norm_r_y)
            except:
                variations['pnp_ellipse_no_norm'] = (sx_pred, sy_pred)
            
            # Project gaze to frame coordinates (u, v) - matches JavaScript
            # JavaScript projects to frame coordinates first, then maps to screen
            lx, ly = self.project_gaze(lax, lay, rot_mat, tvec, True, distance,
                                      screen_width, screen_height)
            rx, ry = self.project_gaze(rax, ray, rot_mat, tvec, False, distance,
                                      screen_width, screen_height)
            
            # Average both eyes - matches JavaScript: sx = (lx + rx) * 0.5
            sx = (lx + rx) * 0.5
            sy = (ly + ry) * 0.5
            
            # Map from frame coordinates to screen coordinates - matches JavaScript
            # JavaScript: sx = (sx / this.FW) * screenWidth
            sx = (sx / self.FW) * screen_width
            sy = (sy / self.FH) * screen_height
            
            # Clamp to screen bounds - matches JavaScript
            sx = max(0, min(screen_width - 1, sx))
            sy = max(0, min(screen_height - 1, sy))
            
            # Update smoothing buffer
            self.history_index = (self.history_index + 1) % self.max_history_size
            self.history_x[self.history_index] = sx
            self.history_y[self.history_index] = sy
            if self.history_size < self.max_history_size:
                self.history_size += 1
            
            # Apply smoothing
            if self.history_size < 2:
                # Calculate PNP gaze for client calibration
                pnp_data = None
                try:
                    # Calculate PNP gaze for client data (use default edge_factor = 0.5 for moderate PNP)
                    pnp_angle_x_l, pnp_angle_y_l, _ = self.calculate_pnp_gaze(
                        landmarks, self.L_EYE, rot_mat, tvec, brightness, 0.5, True
                    )
                    pnp_angle_x_r, pnp_angle_y_r, _ = self.calculate_pnp_gaze(
                        landmarks, self.R_EYE, rot_mat, tvec, brightness, 0.5, True
                    )
                    
                    # Project PNP gaze to screen coordinates
                    pnp_lx, pnp_ly = self.project_gaze(pnp_angle_x_l, pnp_angle_y_l, rot_mat, tvec, True, distance,
                                                      screen_width, screen_height)
                    pnp_rx, pnp_ry = self.project_gaze(pnp_angle_x_r, pnp_angle_y_r, rot_mat, tvec, False, distance,
                                                      screen_width, screen_height)
                    
                    # Average and convert to screen coordinates
                    pnp_sx = ((pnp_lx + pnp_rx) * 0.5 / self.FW) * screen_width
                    pnp_sy = ((pnp_ly + pnp_ry) * 0.5 / self.FH) * screen_height
                    
                    pnp_data = {
                        'left': {'angle_x': pnp_angle_x_l, 'angle_y': pnp_angle_y_l},
                        'right': {'angle_x': pnp_angle_x_r, 'angle_y': pnp_angle_y_r},
                        'screen': {'x': pnp_sx, 'y': pnp_sy}
                    }
                except Exception:
                    pass
                
                # Calculate variations for early frames too (only PNP ellipse)
                variations = {}
                try:
                    variations['pnp_ellipse_norm'] = (int(sx), int(sy))
                    variations['pnp_ellipse_no_norm'] = (int(sx), int(sy))
                except:
                    pass
                
                variations_dict = {}
                for key, (vx, vy) in variations.items():
                    variations_dict[key] = {'x': int(vx), 'y': int(vy)}
                
                return (int(sx), int(sy), pnp_data, variations_dict, blink_info)
            
            sum_x = sum_y = total_weight = 0.0
            decay = 0.5
            samples = min(self.history_size, smoothing)
            
            for i in range(samples):
                weight = math.exp(-i * decay)
                idx = (self.history_index - i) % self.max_history_size
                sum_x += weight * self.history_x[idx]
                sum_y += weight * self.history_y[idx]
                total_weight += weight
            
            final_x = int(sum_x / total_weight)
            final_y = int(sum_y / total_weight)
            
            # Calculate PNP gaze separately for client calibration
            # This will be used by the client as an offset for its own PNP calculation
            pnp_gaze_left = None
            pnp_gaze_right = None
            try:
                # Calculate PNP gaze for client data (use default edge_factor = 0.5 for moderate PNP)
                pnp_angle_x_l, pnp_angle_y_l, _ = self.calculate_pnp_gaze(
                    landmarks, self.L_EYE, rot_mat, tvec, brightness, 0.5, True
                )
                pnp_angle_x_r, pnp_angle_y_r, _ = self.calculate_pnp_gaze(
                    landmarks, self.R_EYE, rot_mat, tvec, brightness, 0.5, True
                )
                
                # Project PNP gaze to screen coordinates
                pnp_lx, pnp_ly = self.project_gaze(pnp_angle_x_l, pnp_angle_y_l, rot_mat, tvec, True, distance,
                                                  screen_width, screen_height)
                pnp_rx, pnp_ry = self.project_gaze(pnp_angle_x_r, pnp_angle_y_r, rot_mat, tvec, False, distance,
                                                  screen_width, screen_height)
                
                # Average and convert to screen coordinates
                pnp_sx = ((pnp_lx + pnp_rx) * 0.5 / self.FW) * screen_width
                pnp_sy = ((pnp_ly + pnp_ry) * 0.5 / self.FH) * screen_height
                
                pnp_gaze_left = (pnp_angle_x_l, pnp_angle_y_l)
                pnp_gaze_right = (pnp_angle_x_r, pnp_angle_y_r)
                pnp_gaze_screen = (pnp_sx, pnp_sy)
            except Exception:
                # If PNP calculation fails, continue without it
                pass
            
            # Return gaze coordinates with PNP data for client calibration
            pnp_data = None
            if pnp_gaze_left and pnp_gaze_right:
                pnp_data = {
                    'left': {'angle_x': pnp_gaze_left[0], 'angle_y': pnp_gaze_left[1]},
                    'right': {'angle_x': pnp_gaze_right[0], 'angle_y': pnp_gaze_right[1]},
                    'screen': {'x': pnp_gaze_screen[0], 'y': pnp_gaze_screen[1]}
                }
            
            # Convert variations to dict with x, y keys
            variations_dict = {}
            for key, (vx, vy) in variations.items():
                variations_dict[key] = {'x': int(vx), 'y': int(vy)}
            
            return (final_x, final_y, pnp_data, variations_dict, blink_info)
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            # Check if it's the unpacking error we're seeing
            if "cannot unpack" in error_msg or "NoneType" in error_msg:
                print(f"Gaze calc unpacking error: {e}")
                print("Traceback:")
                traceback.print_exc()
            else:
                print(f"Gaze calc error: {e}")
            return None


def decode_frame_from_base64(frame_data: str) -> Optional[np.ndarray]:
    """Decode base64 JPEG frame data to OpenCV frame
    
    Args:
        frame_data: Base64 encoded JPEG image (with or without data URL prefix)
    
    Returns:
        OpenCV frame (BGR format) or None if decoding fails
    """
    if not HAS_OPENCV:
        return None
    
    try:
        # Remove data URL prefix if present
        if ',' in frame_data:
            frame_data = frame_data.split(',')[1]
        
        image_bytes = base64.b64decode(frame_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return None
        
        return frame
    except Exception as e:
        print(f"Error decoding frame: {e}")
        return None


def get_client_face_mesh(client):
    """Get or create MediaPipe FaceMesh instance for a specific client (per-client instances prevent crashes)"""
    if not HAS_MEDIAPIPE:
        return None
    
    # Create per-client instance to avoid thread-safety issues
    if not hasattr(client, '_face_mesh_instance'):
        try:
            # Use static_image_mode=True to avoid timestamp tracking issues
            # This processes each frame independently without temporal tracking
            # Since we're processing frames on-demand from a webcam stream,
            # static mode is actually more appropriate and avoids timestamp warnings
            client._face_mesh_instance = mp_face_mesh.FaceMesh(
                static_image_mode=True,  # Changed to True to avoid timestamp tracking issues
                max_num_faces=1,
                refine_landmarks=True,  # CRITICAL: Enables iris landmarks (468, 473) for accurate gaze
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        except Exception as e:
            print(f"Failed to create MediaPipe instance: {e}")
            return None
    
    return client._face_mesh_instance


def normalize_lighting(frame: np.ndarray) -> Tuple[np.ndarray, float]:
    """Normalize lighting conditions in frame to reduce glare and improve low-light detection
    
    Args:
        frame: OpenCV frame (BGR format)
    
    Returns:
        Tuple of (normalized_frame, brightness_score) where brightness_score is 0-1
    """
    if not HAS_OPENCV:
        return frame, 0.5
    
    try:
        # Convert to LAB color space for better lighting normalization
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_frame)
        
        # Calculate average brightness for adaptive compensation
        brightness = np.mean(l_channel) / 255.0  # Normalize to 0-1
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        # This normalizes lighting while preventing over-amplification
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel_normalized = clahe.apply(l_channel)
        
        # Adaptive brightness adjustment
        # If too dark (< 0.3), brighten moderately
        # If too bright (> 0.7), darken moderately
        # This helps with glare from strong light sources
        if brightness < 0.3:
            # Low light: brighten by up to 30%
            gamma = 1.0 + (0.3 - brightness) * 0.5  # 1.0 to 1.15
            l_channel_normalized = np.power(l_channel_normalized / 255.0, 1.0 / gamma) * 255.0
            l_channel_normalized = l_channel_normalized.astype(np.uint8)
        elif brightness > 0.7:
            # High light (glare): darken by up to 20%
            gamma = 1.0 + (brightness - 0.7) * 0.4  # 1.0 to 1.12
            l_channel_normalized = np.power(l_channel_normalized / 255.0, gamma) * 255.0
            l_channel_normalized = l_channel_normalized.astype(np.uint8)
        
        # Merge channels back
        lab_normalized = cv2.merge([l_channel_normalized, a_channel, b_channel])
        
        # Convert back to BGR
        normalized_frame = cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2BGR)
        
        return normalized_frame, brightness
        
    except Exception as e:
        print(f"Lighting normalization error: {e}")
        return frame, 0.5


def extract_landmarks_from_frame(frame: np.ndarray, client=None) -> Optional[List[Dict]]:
    """Extract face landmarks from video frame using MediaPipe with lighting normalization
    
    Args:
        frame: OpenCV frame (BGR format)
        client: Client object (required for per-client MediaPipe instance)
    
    Returns:
        List of landmark dictionaries with x, y, z keys, or None if detection fails
    """
    if not HAS_OPENCV:
        return None
    
    if not client:
        return None
    
    if HAS_MEDIAPIPE:
        try:
            face_mesh = get_client_face_mesh(client)
            if not face_mesh:
                return None
            
            # Validate frame
            if frame is None or frame.size == 0:
                return None
            
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                return None
            
            # Normalize lighting conditions to reduce glare and improve low-light detection
            normalized_frame, brightness = normalize_lighting(frame)
            
            # Store brightness score in client for adaptive gaze compensation
            client._last_brightness = brightness
            
            # Convert BGR to RGB (MediaPipe expects RGB)
            rgb_frame = cv2.cvtColor(normalized_frame, cv2.COLOR_BGR2RGB)
            
            # Resize frame to match GazeCalculator's expected dimensions (FW=480, FH=360)
            target_width = 480
            target_height = 360
            if rgb_frame.shape[1] != target_width or rgb_frame.shape[0] != target_height:
                rgb_frame = cv2.resize(rgb_frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
            
            # Process frame with MediaPipe
            # Note: MediaPipe Python API handles timestamps internally for video mode
            # The "Packet timestamp mismatch" warning can occur if frames arrive out of order
            # or if there are timing inconsistencies. Using per-client instances helps prevent this.
            results = face_mesh.process(rgb_frame)
            
            if results and results.multi_face_landmarks and len(results.multi_face_landmarks) > 0:
                # Get first face landmarks
                landmarks = results.multi_face_landmarks[0]
                
                # Convert to format expected by GazeCalculator
                landmarks_list = []
                for landmark in landmarks.landmark:
                    landmarks_list.append({
                        'x': float(landmark.x),
                        'y': float(landmark.y),
                        'z': float(landmark.z)
                    })
                
                return landmarks_list
        except Exception as e:
            print(f"MediaPipe processing error: {e}")
            return None
    
    return None

