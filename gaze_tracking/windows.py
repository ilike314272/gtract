import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from datetime import datetime
import tkinter as tk
from PIL import Image, ImageTk
import threading
import mss
import time

# --- Normalized Gaze Control Parameters ---
SMOOTHING_WINDOW = 5
EYE_SMOOTHING_WINDOW = 8

class GazeTracker:
    def __init__(self, screen_width=1920, screen_height=1080):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.screen_width = screen_width
        self.screen_height = screen_height

        self.gaze_history = deque(maxlen=SMOOTHING_WINDOW)
        self.left_eye_history = deque(maxlen=EYE_SMOOTHING_WINDOW)
        self.right_eye_history = deque(maxlen=EYE_SMOOTHING_WINDOW)

        self.debug_info = {}

        self.heatmap_resolution = (int(screen_width / 10), int(screen_height / 10))
        self.gaze_heatmap = np.zeros((self.heatmap_resolution[1], self.heatmap_resolution[0]), dtype=np.float32)
        self.heatmap_enabled = True

        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1))

    def add_gaze_to_heatmap(self, gaze_x, gaze_y):
        hm_x = int((gaze_x / self.screen_width) * (self.heatmap_resolution[0] - 1))
        hm_y = int((gaze_y / self.screen_height) * (self.heatmap_resolution[1] - 1))

        hm_x = np.clip(hm_x, 0, self.heatmap_resolution[0] - 1)
        hm_y = np.clip(hm_y, 0, self.heatmap_resolution[1] - 1)

        sigma = 3
        kernel_size = 11
        y_grid, x_grid = np.ogrid[-kernel_size//2:kernel_size//2+1, -kernel_size//2:kernel_size//2+1]
        kernel = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))

        y_start = max(0, hm_y - kernel_size//2)
        y_end = min(self.heatmap_resolution[1], hm_y + kernel_size//2 + 1)
        x_start = max(0, hm_x - kernel_size//2)
        x_end = min(self.heatmap_resolution[0], hm_x + kernel_size//2 + 1)

        k_y_start = kernel_size//2 - (hm_y - y_start)
        k_y_end = k_y_start + (y_end - y_start)
        k_x_start = kernel_size//2 - (hm_x - x_start)
        k_x_end = k_x_start + (x_end - x_start)

        kernel_slice = kernel[k_y_start:k_y_end, k_x_start:k_x_end]
        heatmap_slice = self.gaze_heatmap[y_start:y_end, x_start:x_end]
        kh, kw = heatmap_slice.shape
        self.gaze_heatmap[y_start:y_end, x_start:x_end] += kernel_slice[:kh, :kw]

    def export_heatmap(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gaze_heatmap_{timestamp}.png"

        if self.gaze_heatmap.max() > 0:
            normalized = (self.gaze_heatmap / self.gaze_heatmap.max() * 255).astype(np.uint8)
        else:
            normalized = self.gaze_heatmap.astype(np.uint8)

        heatmap_colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        heatmap_full = cv2.resize(heatmap_colored, (self.screen_width, self.screen_height))

        cv2.imwrite(filename, heatmap_full)
        print(f"Heatmap exported to {filename}")

        np.save(f"gaze_heatmap_{timestamp}.npy", self.gaze_heatmap)
        print(f"Raw data exported to gaze_heatmap_{timestamp}.npy")

    def clear_heatmap(self):
        self.gaze_heatmap = np.zeros((self.heatmap_resolution[1], self.heatmap_resolution[0]), dtype=np.float32)
        print("Heatmap cleared")

    def setup_camera_matrix(self, frame_width, frame_height):
        focal_length = frame_width
        self.camera_matrix = np.array([
            [focal_length, 0, frame_width / 2],
            [0, focal_length, frame_height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

    def get_head_pose_angles(self, landmarks, frame_shape):
        """
        Estimate head pose using PnP.
        Returns: (pitch_deg, yaw_deg, roll_deg, rotation_mat, translation_vec)
        - rotation_mat: 3x3 rotation (camera coordinate frame)
        - translation_vec: 3x1 translation (camera coords)
        """
        if self.camera_matrix is None:
            self.setup_camera_matrix(frame_shape[1], frame_shape[0])

        # Key landmarks (nose tip, chin, left eye corner, right eye corner, left mouth, right mouth)
        idx = [1, 152, 33, 263, 61, 291]
        points_2d = np.array([[landmarks[i].x * frame_shape[1], landmarks[i].y * frame_shape[0]] for i in idx], dtype=np.float64)

        # 3D head model points in centimeters (rough anthropometric)
        model_points = np.array([
            (0.0, 0.0, 0.0),        # nose tip (origin)
            (0.0, -6.3, -3.75),     # chin
            (-4.3, 3.2, -2.5),      # left eye corner (subject's left)
            (4.3, 3.2, -2.5),       # right eye corner
            (-2.85, -2.5, -2.5),    # left mouth corner
            (2.85, -2.5, -2.5),     # right mouth corner
        ], dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            model_points, points_2d, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        rotation_mat, _ = cv2.Rodrigues(rvec)

        # Compute Euler angles from rotation matrix (camera coord convention)
        sy = np.sqrt(rotation_mat[0, 0]**2 + rotation_mat[1, 0]**2)
        # Correct pitch sign to align with image y-down convention
        pitch = np.arctan2(-rotation_mat[2, 1], rotation_mat[2, 2])
        yaw = np.arctan2(rotation_mat[2, 0], sy)
        roll = np.arctan2(rotation_mat[1, 0], rotation_mat[0, 0])

        pitch_deg = np.degrees(pitch)
        yaw_deg = np.degrees(yaw)
        roll_deg = np.degrees(roll)

        return pitch_deg, yaw_deg, roll_deg, rotation_mat, tvec

    def get_eye_gaze_pnp(self, landmarks, eye_indices, is_left_eye, frame_shape):
        """
        Returns:
        - eye_center_cam (3D)
        - pupil_offset_local (2D, pixels in eye space)
        - pupil_angle_x_deg / pupil_angle_y_deg (approx angular offset)
        This version uses true pupil movement relative to eye landmarks,
        not normalized-to-one values.
        """
        # Compute head pose
        _, _, _, R, t = self.get_head_pose_angles(landmarks, frame_shape)

        if is_left_eye:
            eye_center_model = np.array([-3.0, 2.9, -2.7], dtype=np.float64)
        else:
            eye_center_model = np.array([3.0, 2.9, -2.7], dtype=np.float64)

        eye_center_cam = (R @ eye_center_model.reshape(3, 1) + t).flatten()

        # Landmarks
        inner = np.array([landmarks[eye_indices['inner']].x * frame_shape[1],
                        landmarks[eye_indices['inner']].y * frame_shape[0]])
        outer = np.array([landmarks[eye_indices['outer']].x * frame_shape[1],
                        landmarks[eye_indices['outer']].y * frame_shape[0]])
        top = np.array([landmarks[eye_indices['top']].x * frame_shape[1],
                        landmarks[eye_indices['top']].y * frame_shape[0]])
        bottom = np.array([landmarks[eye_indices['bottom']].x * frame_shape[1],
                        landmarks[eye_indices['bottom']].y * frame_shape[0]])
        iris = np.array([landmarks[eye_indices['iris_center']].x * frame_shape[1],
                        landmarks[eye_indices['iris_center']].y * frame_shape[0]])

        # Local eye basis vectors (image plane)
        horiz_axis = outer - inner
        vert_axis = bottom - top
        horiz_axis /= np.linalg.norm(horiz_axis) + 1e-6
        vert_axis /= np.linalg.norm(vert_axis) + 1e-6

        # Eye center (average of main bounds)
        eye_center_2d = (inner + outer + top + bottom) / 4.0

        # Pupil offset in local eye coordinate system (pixels)
        pupil_offset_vec = iris - eye_center_2d
        pupil_local_x = np.dot(pupil_offset_vec, horiz_axis)
        pupil_local_y = np.dot(pupil_offset_vec, vert_axis)

        # Approx angular deflection (degrees per pixel in eye space)
        # Assume eye radius ~12 mm ⇒ ~300 px wide ⇒ 25° ≈ 150 px horizontally
        DEG_PER_PX_X = 25.0 / 150.0
        DEG_PER_PX_Y = 15.0 / 100.0

        pupil_angle_x_deg = pupil_local_x * DEG_PER_PX_X
        pupil_angle_y_deg = pupil_local_y * DEG_PER_PX_Y

        return eye_center_cam, pupil_local_x, pupil_local_y, pupil_angle_x_deg, pupil_angle_y_deg

    def project_gaze_to_screen(self, landmarks, frame_shape):
        """
        Combine head pose (nose) projection with pupil-derived angular offsets to produce a screen (x,y).
        Procedure (per eye):
            - compute eye center in camera coords (get_eye_gaze_pnp)
            - compute gaze direction in camera coords:
                 dir_cam = forward_vector_cam + x_offset * right_vector_cam + y_offset * down_vector_cam
              where forward_vector_cam is the head's forward axis (R @ [0,0,1])
            - rotate small angles from pupil (yaw, pitch) into camera coords by combining local basis
            - intersect ray with frontal screen plane at a fixed distance in front of camera
            - project intersection to image pixels and scale to actual screen resolution
        Returns averaged left+right, smoothed final (x,y).
        """

        # Ensure camera matrix is set
        if self.camera_matrix is None:
            # we don't know frame width/height here, user passes frame_shape in; keep safe default
            self.setup_camera_matrix(frame_shape[1], frame_shape[0])

        frame_h, frame_w = frame_shape[0], frame_shape[1]

        # Get rotation matrix and translation via head pose call
        head_pitch, head_yaw, head_roll, R, t = self.get_head_pose_angles(landmarks, frame_shape)

        # Basis vectors of head in camera coords: columns of R are model axes in camera coords
        right_vec_cam = R[:, 0]   # head model +X -> camera
        up_vec_cam = R[:, 1]      # head model +Y -> camera
        forward_vec_cam = R[:, 2] # head model +Z -> camera (points roughly out of face)

        # Per-eye indices
        left_idx = {'inner': 133, 'outer': 33, 'top': 159, 'bottom': 145, 'iris_center': 468}
        right_idx = {'inner': 362, 'outer': 263, 'top': 386, 'bottom': 374, 'iris_center': 473}

        # For each eye compute intersection with screen plane
        def eye_intersection(eye_indices, is_left):
            eye_center_cam, pupil_local_x_px, pupil_local_y_px, pax_deg, pay_deg = \
                self.get_eye_gaze_pnp(landmarks, eye_indices, is_left, frame_shape)

            # Convert degrees -> radians before using them
            pax = np.radians(pax_deg)   # horizontal angular offset in radians
            pay = np.radians(pay_deg)   # vertical angular offset in radians

            # Use head forward vector as base (R's third column)
            base_dir = forward_vec_cam.astype(np.float64)

            # Instead of tan(degrees) being applied to basis vectors (wrong units),
            # use the small-angle additive approximation (stable for typical pupil offsets)
            # or, if you prefer exact, use np.tan(pax) with pax in radians.
            # Here we use additive (pax, pay are small, in radians):
            dir_cam = base_dir + pax * right_vec_cam - pay * up_vec_cam
            dir_cam = dir_cam / np.linalg.norm(dir_cam)

            # rest of function unchanged ...
            SCREEN_DISTANCE_CM = 60.0
            z_eye = float(eye_center_cam[2])
            dz = dir_cam[2] if abs(dir_cam[2]) > 1e-6 else 1e-6

            s = (SCREEN_DISTANCE_CM - z_eye) / dz
            if s <= 0:
                s = SCREEN_DISTANCE_CM / max(1e-6, dz)

            intersect = eye_center_cam + s * dir_cam  # 3-vector

            proj = (self.camera_matrix @ intersect.reshape(3, 1)).flatten()
            if abs(proj[2]) < 1e-9:
                u = frame_w / 2.0
                v = frame_h / 2.0
            else:
                u = proj[0] / proj[2]
                v = proj[1] / proj[2]

            screen_x = (u / frame_w) * self.screen_width
            screen_y = (v / frame_h) * self.screen_height

            screen_x = float(np.clip(screen_x, 0.0, self.screen_width - 1.0))
            screen_y = float(np.clip(screen_y, 0.0, self.screen_height - 1.0))

            return screen_x, screen_y, {
                'eye_center_cam': eye_center_cam.tolist(),
                'pupil_local_x_px': pupil_local_x_px,
                'pupil_local_y_px': pupil_local_y_px,
                'pupil_ang_x_rad': float(pax),
                'pupil_ang_y_rad': float(pay)
            }

        lx, ly, ldbg = eye_intersection(left_idx, True)
        rx, ry, rdbg = eye_intersection(right_idx, False)

        # Average the two eye projections (weight equally)
        screen_x = (lx + rx) / 2.0
        screen_y = (ly + ry) / 2.0

        # Safety clamp (redundant)
        screen_x = float(np.clip(screen_x, 0.0, self.screen_width - 1.0))
        screen_y = float(np.clip(screen_y, 0.0, self.screen_height - 1.0))

        # Smooth final gaze position using gaze_history deque
        self.gaze_history.append((screen_x, screen_y))
        if len(self.gaze_history) >= 2:
            # exponential weighting favoring newest samples
            n = len(self.gaze_history)
            raw = np.exp(np.linspace(0.0, -1.0, n))
            weights = raw / raw.sum()
            gh = list(self.gaze_history)
            weighted_x = sum(w * p[0] for w, p in zip(weights[::-1], gh[::-1]))
            weighted_y = sum(w * p[1] for w, p in zip(weights[::-1], gh[::-1]))
            final_x = int(round(weighted_x))
            final_y = int(round(weighted_y))
        else:
            final_x = int(round(screen_x))
            final_y = int(round(screen_y))

        # Add heatmap
        if self.heatmap_enabled:
            self.add_gaze_to_heatmap(final_x, final_y)

        # Debug info
        dbg = {
            'fx_px': float(self.camera_matrix[0,0]),
            'left_eye_depth_cm': float(ldbg['eye_center_cam'][2]) if 'left_eye_debug' in self.debug_info else None,
            'right_eye_depth_cm': float(rdbg['eye_center_cam'][2]) if 'right_eye_debug' in self.debug_info else None,
            'left_pupil_px': float(ldbg.get('pupil_local_x_px', 0)),
            'right_pupil_px': float(rdbg.get('pupil_local_x_px', 0)),
            'left_angle_deg': float(np.degrees(ldbg.get('pupil_ang_x_rad', 0))),
            'right_angle_deg': float(np.degrees(rdbg.get('pupil_ang_x_rad', 0))),
            'final_screen': (screen_x, screen_y)
        }
        self.debug_info.update(dbg)


        return final_x, final_y


class GazeTrackerOverlay:
    def __init__(self):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception as e:
            print(f"Warning: Could not set DPI awareness. {e}")

        self.root = tk.Tk()
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()

        self.root.overrideredirect(True)
        self.root.geometry(f"{self.screen_width}x{self.screen_height}+0+0")
        self.root.attributes('-topmost', True)
        self.root.attributes('-transparentcolor', 'black')
        self.root.attributes("-disabled", True)
        self.root.attributes("-alpha", 0.99)
        self.root.configure(bg='black')

        self.canvas = tk.Canvas(self.root, width=self.screen_width,
                                height=self.screen_height, bg='black',
                                highlightthickness=0)
        self.canvas.pack()

        self.tracker = GazeTracker(screen_width=self.screen_width, screen_height=self.screen_height)

        self.heatmap_enabled = self.tracker.heatmap_enabled
        self.current_gaze = (self.screen_width // 2, self.screen_height // 2)

        self.cam_frame_size = 200
        self.cam_frame_x = 20
        self.cam_frame_y = 20

        self.heatmap_display_height = 180
        self.heatmap_display_width = int((self.screen_width / self.screen_height) * self.heatmap_display_height)
        self.heatmap_x = 20
        self.heatmap_y = self.screen_height - self.heatmap_display_height - 70

        self.running = True
        self.camera_thread = None
        self.current_frame_data = None
        self.current_camera_frame = None
        self.frame_lock = threading.Lock()

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def export_heatmap(self):
        self.tracker.export_heatmap()

    def reset_heatmap(self, event=None):
        self.tracker.clear_heatmap()

    def on_click(self, event):
        # Export button check
        button_x = self.heatmap_x + self.heatmap_display_width - 80
        button_y = self.heatmap_y + self.heatmap_display_height + 10

        if (button_x <= event.x <= button_x + 70 and
            button_y <= event.y <= button_y + 25):
            self.root.attributes("-disabled", False)
            self.export_heatmap()
            self.root.attributes("-disabled", True)
            return

    def process_camera(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.033)
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = self.tracker.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark

                # Get gaze using PnP for head and eyes
                gaze = self.tracker.project_gaze_to_screen(face_landmarks, frame.shape)

                if gaze:
                    self.current_gaze = gaze

                with self.frame_lock:
                    self.current_camera_frame = cv2.resize(frame, (self.cam_frame_size, self.cam_frame_size))
            else:
                with self.frame_lock:
                    self.current_camera_frame = cv2.resize(frame, (self.cam_frame_size, self.cam_frame_size))

            time.sleep(0.033)

    def draw_overlay(self):
        self.canvas.delete("all")

        # Draw camera feed
        with self.frame_lock:
            if self.current_camera_frame is not None:
                cam_rgb = cv2.cvtColor(self.current_camera_frame, cv2.COLOR_BGR2RGB)
                cam_pil = Image.fromarray(cam_rgb)
                cam_tk = ImageTk.PhotoImage(image=cam_pil)

                self.canvas.create_rectangle(
                    self.cam_frame_x - 2, self.cam_frame_y - 2,
                    self.cam_frame_x + self.cam_frame_size + 2,
                    self.cam_frame_y + self.cam_frame_size + 2,
                    outline="cyan", width=2
                )

                self.canvas.create_image(
                    self.cam_frame_x, self.cam_frame_y,
                    image=cam_tk, anchor=tk.NW
                )
                self.canvas.cam_image = cam_tk

        # Draw heatmap
        self.canvas.create_rectangle(
            self.heatmap_x - 2, self.heatmap_y - 25,
            self.heatmap_x + self.heatmap_display_width + 2,
            self.heatmap_y + self.heatmap_display_height + 42,
            fill="gray20", outline="cyan", width=2
        )

        self.canvas.create_text(
            self.heatmap_x + self.heatmap_display_width // 2, self.heatmap_y - 10,
            text="Gaze Heatmap", fill="white", font=("Arial", 10, "bold")
        )

        if self.tracker.gaze_heatmap.max() > 0:
            normalized = (self.tracker.gaze_heatmap / self.tracker.gaze_heatmap.max() * 255).astype(np.uint8)
            heatmap_colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
            heatmap_resized = cv2.resize(heatmap_colored, (self.heatmap_display_width, self.heatmap_display_height))
            heatmap_rgb = cv2.cvtColor(heatmap_resized, cv2.COLOR_BGR2RGB)
            heatmap_pil = Image.fromarray(heatmap_rgb)
            heatmap_tk = ImageTk.PhotoImage(image=heatmap_pil)

            self.canvas.create_image(
                self.heatmap_x, self.heatmap_y,
                image=heatmap_tk, anchor=tk.NW
            )
            self.canvas.heatmap_image = heatmap_tk
        else:
            self.canvas.create_rectangle(
                self.heatmap_x, self.heatmap_y,
                self.heatmap_x + self.heatmap_display_width,
                self.heatmap_y + self.heatmap_display_height,
                fill="gray10", outline=""
            )
            self.canvas.create_text(
                self.heatmap_x + self.heatmap_display_width // 2,
                self.heatmap_y + self.heatmap_display_height // 2,
                text="No data yet", fill="gray50", font=("Arial", 12)
            )

        # Export button
        button_x = self.heatmap_x + self.heatmap_display_width - 80
        button_y = self.heatmap_y + self.heatmap_display_height + 10

        self.canvas.create_rectangle(
            button_x, button_y, button_x + 70, button_y + 25,
            fill="green", outline="white", width=2
        )
        self.canvas.create_text(
            button_x + 35, button_y + 12,
            text="EXPORT", fill="white", font=("Arial", 9, "bold")
        )

        # Heatmap status
        status = "ON" if self.heatmap_enabled else "OFF"
        status_color = "lime" if self.heatmap_enabled else "red"
        self.canvas.create_text(
            self.heatmap_x + 40, button_y + 12,
            text=f"Rec: {status}", fill=status_color, font=("Arial", 8, "bold")
        )

        # Draw gaze cursor
        x, y = self.current_gaze
        cursor_size = 25

        self.canvas.create_oval(
            x - cursor_size, y - cursor_size,
            x + cursor_size, y + cursor_size,
            outline="white", width=3
        )

        # Draw debug info
        if self.tracker.debug_info:
            # --- Debug Info (Fixed Formatting) ---
            debug_y = 260
            self.canvas.create_text(
                20, debug_y - 20, anchor=tk.NW,
                text="Debug Info", fill="cyan", font=("Consolas", 10, "bold")
            )

            for i, (key, value) in enumerate(self.tracker.debug_info.items()):
                if isinstance(value, dict):
                    # Nested dictionary — print subfields indented
                    self.canvas.create_text(
                        20, debug_y + i * 15, anchor=tk.NW,
                        text=f"{key}:", fill="white", font=("Consolas", 9)
                    )
                    offset = 1
                    for j, (subkey, subval) in enumerate(value.items()):
                        if isinstance(subval, (int, float)):
                            formatted = f"{subval:.2f}"
                        else:
                            formatted = str(subval)
                        self.canvas.create_text(
                            40, debug_y + (i + offset + j) * 15, anchor=tk.NW,
                            text=f"  {subkey}: {formatted}",
                            fill="gray80", font=("Consolas", 8)
                        )
                    i += len(value)
                else:
                    if isinstance(value, (int, float)):
                        formatted = f"{value:.2f}"
                    else:
                        formatted = str(value)

                    self.canvas.create_text(
                        20, debug_y + i * 15, anchor=tk.NW,
                        text=f"{key}: {formatted}",
                        fill="white", font=("Consolas", 9)
                    )


        # Show tracking mode
        mode_text = "Mode: GEOMETRIC"
        self.canvas.create_text(
            self.screen_width - 20, 20, 
            text=mode_text, fill="cyan", 
            font=("Arial", 12, "bold"), anchor=tk.NE
        )

        # Gaze position display
        gaze_text = f"Gaze: ({x}, {y})"
        self.canvas.create_text(
            self.screen_width - 20, 50,
            text=gaze_text, fill="white",
            font=("Arial", 10), anchor=tk.NE
        )

        if self.running:
            self.root.after(33, self.draw_overlay)

    def run(self):
        self.camera_thread = threading.Thread(target=self.process_camera)
        self.camera_thread.daemon = True
        self.camera_thread.start()

        self.canvas.bind('<Button-1>', self.on_click)

        self.draw_overlay()
        self.root.mainloop()


def main():
    tracker = GazeTrackerOverlay()
    tracker.run()


if __name__ == "__main__":
    main()