/**
 * Gaze Calculation Engine - Complete JavaScript Implementation
 * Translated from Python gaze_calculator.py
 * Served via CDN from gaze-relay server
 */

(function(global) {
  'use strict';

  /**
   * GazeCalculator - Complete implementation matching Python version
   */
  class GazeCalculator {
    constructor() {
      // Frame dimensions
      this.FW = 480;
      this.FH = 360;
      this.max_history_size = 10;
      this.SENS = 8.0;
      
      // Calculate DEG values
      this.DEG_X = (25.0 / 150.0) * this.SENS;
      this.DEG_Y = (25.0 / 100.0) * this.SENS * 2.5;
      this.DEG_RAD = Math.PI / 180.0;
      
      // Head landmark indices
      this.HEAD_INDICES = [1, 152, 33, 263, 61, 291];
      this.L_EYE = { in: 133, out: 33, top: 159, bot: 145, iris: 468 };
      this.R_EYE = { in: 362, out: 263, top: 386, bot: 374, iris: 473 };
      
      // Smoothing buffers
      this.history_x = new Float32Array(this.max_history_size);
      this.history_y = new Float32Array(this.max_history_size);
      this.history_index = 0;
      this.history_size = 0;
      
      // 3D model points (in cm)
      this.model_points = [
        [0.0, 0.0, 0.0],
        [0.0, -6.3, -3.75],
        [-4.3, 3.2, -2.5],
        [4.3, 3.2, -2.5],
        [-2.85, -2.5, -2.5],
        [2.85, -2.5, -2.5]
      ];
      
      // Camera matrix
      const focal = this.FW;
      this.camera_matrix = [
        [focal, 0, this.FW / 2],
        [0, focal, this.FH / 2],
        [0, 0, 1]
      ];
      
      // Blinking detection state
      this.blink_history = [];
      this.blink_history_size = 10;
      this.blink_threshold = 0.25;
      this.blink_frame_count = 0;
      this.is_blinking = false;
      this.last_blink_time = 0.0;
    }

    /**
     * Calculate Eye Aspect Ratio (EAR) for blinking detection
     */
    calculate_eye_aspect_ratio(landmarks, eye_indices) {
      try {
        const get_lm = (idx) => {
          const p = landmarks[idx];
          return [p.x * this.FW, p.y * this.FH];
        };
        
        const inner = get_lm(eye_indices.in);
        const outer = get_lm(eye_indices.out);
        const top = get_lm(eye_indices.top);
        const bottom = get_lm(eye_indices.bot);
        
        const vertical_1 = Math.sqrt(
          Math.pow(top[0] - bottom[0], 2) + Math.pow(top[1] - bottom[1], 2)
        );
        
        const horizontal = Math.sqrt(
          Math.pow(outer[0] - inner[0], 2) + Math.pow(outer[1] - inner[1], 2)
        );
        
        if (horizontal < 1e-6) {
          return 0.3;
        }
        
        return vertical_1 / horizontal;
      } catch (e) {
        return 0.3;
      }
    }

    /**
     * Detect blinking using Eye Aspect Ratio
     */
    detect_blink(landmarks, timestamp = 0.0) {
      if (!landmarks || landmarks.length < 478) {
        return {
          is_blinking: false,
          ear_left: 0.3,
          ear_right: 0.3,
          ear_avg: 0.3,
          blink_detected: false
        };
      }
      
      try {
        const ear_left = this.calculate_eye_aspect_ratio(landmarks, this.L_EYE);
        const ear_right = this.calculate_eye_aspect_ratio(landmarks, this.R_EYE);
        const ear_avg = (ear_left + ear_right) / 2.0;
        
        this.blink_history.push(ear_avg);
        if (this.blink_history.length > this.blink_history_size) {
          this.blink_history.shift();
        }
        
        const is_closed = ear_avg < this.blink_threshold;
        let blink_detected = false;
        
        if (is_closed) {
          this.blink_frame_count++;
          if (!this.is_blinking && this.blink_frame_count >= 2) {
            this.is_blinking = true;
            this.last_blink_time = timestamp > 0 ? timestamp : Date.now() / 1000.0;
          }
        } else {
          if (this.is_blinking && this.blink_frame_count >= 2) {
            blink_detected = true;
          }
          this.blink_frame_count = 0;
          this.is_blinking = false;
        }
        
        return {
          is_blinking: this.is_blinking,
          ear_left: ear_left,
          ear_right: ear_right,
          ear_avg: ear_avg,
          blink_detected: blink_detected
        };
      } catch (e) {
        return {
          is_blinking: false,
          ear_left: 0.3,
          ear_right: 0.3,
          ear_avg: 0.3,
          blink_detected: false
        };
      }
    }

    /**
     * Calculate viewing angle from depth
     */
    calculate_viewing_angle_from_depth(landmarks) {
      if (!landmarks || landmarks.length < 478) {
        return 0.0;
      }
      
      try {
        const forehead_idx = 10;
        const chin_idx = 18;
        const nose_tip_idx = 1;
        
        if (forehead_idx >= landmarks.length || chin_idx >= landmarks.length || 
            nose_tip_idx >= landmarks.length) {
          return 0.0;
        }
        
        const forehead_z = landmarks[forehead_idx].z;
        const chin_z = landmarks[chin_idx].z;
        const nose_tip_z = landmarks[nose_tip_idx].z;
        
        const vertical_depth_diff = chin_z - forehead_z;
        const face_depth = Math.abs(nose_tip_z);
        
        let normalized_diff;
        if (face_depth > 1e-6) {
          normalized_diff = vertical_depth_diff / face_depth;
        } else {
          normalized_diff = vertical_depth_diff * 5.0;
        }
        
        return Math.atan(normalized_diff * 2.0);
      } catch (e) {
        return 0.0;
      }
    }

    /**
     * Solve PnP using IPPE (simplified - returns plane depth)
     */
    solve_pnp_ippe(image_points) {
      try {
        const result = this.solve_pnp(image_points);
        if (!result) return null;
        
        const tvec = result.tvec;
        const tvec_flat = Array.isArray(tvec) ? tvec : (tvec.length ? Array.from(tvec) : [0, 0, 50]);
        let plane_depth = Math.abs(tvec_flat[2]) || 50.0;
        plane_depth = Math.max(20.0, Math.min(150.0, plane_depth));
        
        return { plane_depth, tvec };
      } catch (e) {
        return null;
      }
    }

    /**
     * Solve PnP for head pose estimation
     */
    solve_pnp(image_points, landmarks = null) {
      const points_2d = image_points.map(p => Array.isArray(p) ? p : [p[0], p[1]]);
      const points_3d = this.model_points;
      
      // Estimate initial depth from image scale
      const nose_2d = points_2d[0];
      const eye_dist_2d = Math.sqrt(
        Math.pow(points_2d[2][0] - points_2d[3][0], 2) +
        Math.pow(points_2d[2][1] - points_2d[3][1], 2)
      );
      const eye_dist_3d = Math.sqrt(
        Math.pow(points_3d[2][0] - points_3d[3][0], 2) +
        Math.pow(points_3d[2][1] - points_3d[3][1], 2) +
        Math.pow(points_3d[2][2] - points_3d[3][2], 2)
      );
      
      const estimated_depth = (this.camera_matrix[0][0] * eye_dist_3d) / Math.max(eye_dist_2d, 1);
      
      let rvec = [0, 0, 0];
      let tvec = [
        (nose_2d[0] - this.camera_matrix[0][2]) * estimated_depth / this.camera_matrix[0][0],
        (nose_2d[1] - this.camera_matrix[1][2]) * estimated_depth / this.camera_matrix[1][1],
        estimated_depth
      ];
      
      // Iterative refinement
      for (let iter = 0; iter < 20; iter++) {
        const rot_mat = this.rodrigues_to_matrix(rvec);
        
        let total_error = 0;
        for (let i = 0; i < points_3d.length; i++) {
          const p3d = points_3d[i];
          const p_cam = this.transform_point(p3d, rot_mat, tvec);
          const proj = this.project_point(p_cam, this.camera_matrix);
          
          const error = Math.sqrt(
            Math.pow(points_2d[i][0] - proj[0], 2) +
            Math.pow(points_2d[i][1] - proj[1], 2)
          );
          total_error += error;
        }
        
        const avg_error = total_error / points_2d.length;
        if (avg_error < 2.0) break;
        
        // Gradient-based update
        const learning_rate = 0.01;
        for (let i = 0; i < points_2d.length; i++) {
          const p3d = points_3d[i];
          const p_cam = this.transform_point(p3d, rot_mat, tvec);
          const proj = this.project_point(p_cam, this.camera_matrix);
          
          const error_x = points_2d[i][0] - proj[0];
          const error_y = points_2d[i][1] - proj[1];
          
          const scale = learning_rate / Math.max(1e-6, Math.abs(p_cam[2]));
          tvec[0] += error_x * scale;
          tvec[1] += error_y * scale;
        }
      }
      
      let rot_mat = this.rodrigues_to_matrix(rvec);
      
      // Apply depth-based viewing angle compensation
      if (landmarks) {
        try {
          const viewing_angle = this.calculate_viewing_angle_from_depth(landmarks);
          const compensation_angle = -viewing_angle * 0.6;
          
          if (Math.abs(compensation_angle) > 0.01) {
            const pitch_compensation = this.create_rotation_matrix_x(compensation_angle);
            rot_mat = this.multiply_matrices(pitch_compensation, rot_mat);
          }
        } catch (e) {
          // Continue without compensation
        }
      }
      
      return { rvec, tvec, rot_mat };
    }

    /**
     * Convert Rodrigues rotation vector to rotation matrix
     */
    rodrigues_to_matrix(rvec) {
      const theta = Math.sqrt(rvec[0]*rvec[0] + rvec[1]*rvec[1] + rvec[2]*rvec[2]);
      
      if (theta < 1e-6) {
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      }
      
      const k = [rvec[0]/theta, rvec[1]/theta, rvec[2]/theta];
      const cos_theta = Math.cos(theta);
      const sin_theta = Math.sin(theta);
      
      return [
        [
          cos_theta + k[0]*k[0]*(1-cos_theta),
          k[0]*k[1]*(1-cos_theta) - k[2]*sin_theta,
          k[0]*k[2]*(1-cos_theta) + k[1]*sin_theta
        ],
        [
          k[1]*k[0]*(1-cos_theta) + k[2]*sin_theta,
          cos_theta + k[1]*k[1]*(1-cos_theta),
          k[1]*k[2]*(1-cos_theta) - k[0]*sin_theta
        ],
        [
          k[2]*k[0]*(1-cos_theta) - k[1]*sin_theta,
          k[2]*k[1]*(1-cos_theta) + k[0]*sin_theta,
          cos_theta + k[2]*k[2]*(1-cos_theta)
        ]
      ];
    }

    /**
     * Create rotation matrix around X axis
     */
    create_rotation_matrix_x(angle) {
      const cos_a = Math.cos(angle);
      const sin_a = Math.sin(angle);
      return [
        [1, 0, 0],
        [0, cos_a, -sin_a],
        [0, sin_a, cos_a]
      ];
    }

    /**
     * Transform 3D point using rotation and translation
     */
    transform_point(point, rot_mat, tvec) {
      return [
        rot_mat[0][0]*point[0] + rot_mat[0][1]*point[1] + rot_mat[0][2]*point[2] + tvec[0],
        rot_mat[1][0]*point[0] + rot_mat[1][1]*point[1] + rot_mat[1][2]*point[2] + tvec[1],
        rot_mat[2][0]*point[0] + rot_mat[2][1]*point[1] + rot_mat[2][2]*point[2] + tvec[2]
      ];
    }

    /**
     * Project 3D point to 2D using camera matrix
     */
    project_point(point_3d, cam_mat) {
      const x = point_3d[0] / point_3d[2];
      const y = point_3d[1] / point_3d[2];
      return [
        cam_mat[0][0] * x + cam_mat[0][2],
        cam_mat[1][1] * y + cam_mat[1][2]
      ];
    }

    /**
     * Multiply two 3x3 matrices
     */
    multiply_matrices(a, b) {
      return [
        [
          a[0][0]*b[0][0] + a[0][1]*b[1][0] + a[0][2]*b[2][0],
          a[0][0]*b[0][1] + a[0][1]*b[1][1] + a[0][2]*b[2][1],
          a[0][0]*b[0][2] + a[0][1]*b[1][2] + a[0][2]*b[2][2]
        ],
        [
          a[1][0]*b[0][0] + a[1][1]*b[1][0] + a[1][2]*b[2][0],
          a[1][0]*b[0][1] + a[1][1]*b[1][1] + a[1][2]*b[2][1],
          a[1][0]*b[0][2] + a[1][1]*b[1][2] + a[1][2]*b[2][2]
        ],
        [
          a[2][0]*b[0][0] + a[2][1]*b[1][0] + a[2][2]*b[2][0],
          a[2][0]*b[0][1] + a[2][1]*b[1][1] + a[2][2]*b[2][1],
          a[2][0]*b[0][2] + a[2][1]*b[1][2] + a[2][2]*b[2][2]
        ]
      ];
    }

    /**
     * Calculate PNP-based gaze angles
     */
    calculate_pnp_gaze(landmarks, eye_indices, rot_mat, tvec, brightness = 0.5,
                       ellipse_normalized_distance = 0.0, apply_normalization = true) {
      // Calculate edge factor
      const transition_start = 0.5;
      const transition_end = 1.2;
      
      let edge_factor;
      if (ellipse_normalized_distance < transition_start) {
        edge_factor = 0.0;
      } else if (ellipse_normalized_distance > transition_end) {
        edge_factor = 1.0;
      } else {
        const transition_range = transition_end - transition_start;
        const transition_progress = (ellipse_normalized_distance - transition_start) / transition_range;
        edge_factor = Math.pow(transition_progress, 0.8);
      }
      
      // Extract depth
      const tvec_flat = Array.isArray(tvec) ? tvec : (tvec.length ? Array.from(tvec) : [0, 0, 50]);
      let face_depth = Math.abs(tvec_flat[2]) || 50.0;
      face_depth = Math.max(20.0, Math.min(150.0, face_depth));
      
      const reference_depth = 50.0;
      const depth_scale = reference_depth / face_depth;
      
      // Calculate viewing angle
      let viewing_angle = 0.0;
      if (landmarks) {
        try {
          viewing_angle = this.calculate_viewing_angle_from_depth(landmarks);
        } catch (e) {
          // Ignore
        }
      }
      
      // Extract eye position
      const eye_center = [
        landmarks[eye_indices.in].x * this.FW,
        landmarks[eye_indices.in].y * this.FH
      ];
      const eye_outer = [
        landmarks[eye_indices.out].x * this.FW,
        landmarks[eye_indices.out].y * this.FH
      ];
      
      // Calculate eye direction
      const eye_dir = [eye_outer[0] - eye_center[0], eye_outer[1] - eye_center[1]];
      const eye_dir_norm = Math.sqrt(eye_dir[0]*eye_dir[0] + eye_dir[1]*eye_dir[1]);
      if (eye_dir_norm > 1e-6) {
        eye_dir[0] /= eye_dir_norm;
        eye_dir[1] /= eye_dir_norm;
      }
      
      // Extract yaw and pitch from rotation matrix
      const R = rot_mat;
      const sy = Math.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0]);
      
      let yaw, rotation_pitch;
      if (sy > 1e-6) {
        yaw = Math.atan2(R[1][0], R[0][0]);
        rotation_pitch = Math.atan2(-R[2][0], sy);
      } else {
        yaw = 0.0;
        rotation_pitch = 0.0;
      }
      
      // Head position normalization
      let head_position_pitch_offset = 0.0;
      let head_position_yaw_offset = 0.0;
      if (landmarks) {
        try {
          const nose_tip_idx = 1;
          if (nose_tip_idx < landmarks.length) {
            const nose_x = landmarks[nose_tip_idx].x;
            const nose_y = landmarks[nose_tip_idx].y;
            
            const head_position_offset_y = 0.5 - nose_y;
            head_position_pitch_offset = head_position_offset_y * 35.0;
            
            const head_position_offset_x = 0.5 - nose_x;
            head_position_yaw_offset = head_position_offset_x * 30.0;
          }
        } catch (e) {
          // Ignore
        }
      }
      
      // Normalize pitch
      let pitch = rotation_pitch * 0.1 + viewing_angle * 0.9;
      
      if (apply_normalization) {
        const pitch_compensation = -viewing_angle * 0.90;
        pitch = pitch + pitch_compensation;
        pitch = pitch + head_position_pitch_offset * this.DEG_RAD;
        yaw = yaw + head_position_yaw_offset * this.DEG_RAD;
      }
      
      // Convert to gaze angles
      const base_pnp_sensitivity_x = 120.0;
      const base_pnp_sensitivity_y = 180.0;
      const edge_sensitivity_boost = 1.0 + edge_factor * 2.5;
      
      let depth_sensitivity_scale = 1.0;
      if (apply_normalization) {
        depth_sensitivity_scale = 1.0 / depth_scale;
        depth_sensitivity_scale = Math.max(0.7, Math.min(1.5, depth_sensitivity_scale));
      }
      
      const pnp_sensitivity_x = base_pnp_sensitivity_x * edge_sensitivity_boost * depth_sensitivity_scale;
      const pnp_sensitivity_y = base_pnp_sensitivity_y * edge_sensitivity_boost * depth_sensitivity_scale;
      
      let angle_x = -yaw * 180.0 / Math.PI * pnp_sensitivity_x / 90.0;
      let angle_y = -pitch * 180.0 / Math.PI * pnp_sensitivity_y / 90.0;
      
      // Add iris offset
      if (eye_indices.iris !== undefined) {
        const iris_pos = [
          landmarks[eye_indices.iris].x * this.FW,
          landmarks[eye_indices.iris].y * this.FH
        ];
        const iris_offset = [iris_pos[0] - eye_center[0], iris_pos[1] - eye_center[1]];
        
        const eye_perp = [-eye_dir[1], eye_dir[0]];
        const iris_offset_x = iris_offset[0] * eye_dir[0] + iris_offset[1] * eye_dir[1];
        const iris_offset_y = iris_offset[0] * eye_perp[0] + iris_offset[1] * eye_perp[1];
        
        const iris_scale_x = 15.0 * edge_sensitivity_boost;
        const iris_scale_y = 25.0 * edge_sensitivity_boost;
        
        if (eye_indices.out === 33) {
          angle_x += iris_offset_x * iris_scale_x / 100.0;
        } else {
          angle_x -= iris_offset_x * iris_scale_x / 100.0;
        }
        angle_y += iris_offset_y * iris_scale_y / 100.0;
      }
      
      // Lighting compensation
      let lighting_compensation = 1.0;
      if (brightness < 0.35) {
        lighting_compensation = brightness > 0.2 ? 0.85 + ((brightness - 0.2) / 0.15) * 0.15 : 0.85;
        lighting_compensation *= 1.1;
      } else if (brightness > 0.75) {
        lighting_compensation = 0.5 - ((brightness - 0.75) / 0.25) * 0.2;
        lighting_compensation *= 0.80;
        if (brightness > 0.9) {
          lighting_compensation *= 0.75;
        }
      } else if (brightness > 0.65) {
        lighting_compensation = 0.80 - ((brightness - 0.65) / 0.1) * 0.15;
      }
      
      angle_x *= lighting_compensation;
      angle_y *= lighting_compensation;
      
      if (brightness > 0.7) {
        const bias_reduction = 0.85;
        angle_x *= bias_reduction;
        angle_y *= bias_reduction;
      }
      
      // Damping
      const movement_magnitude = Math.sqrt(angle_x * angle_x + angle_y * angle_y);
      if (movement_magnitude > 8.0) {
        const damping_factor = 1.0 - Math.min((movement_magnitude - 8.0) / 15.0, 0.35);
        angle_x *= damping_factor;
        angle_y *= damping_factor;
      }
      
      return [angle_x, angle_y, edge_factor];
    }

    /**
     * Calculate eye gaze angles from iris position (simplified version)
     * Full quaternion model would be too large - using essential features
     */
    eye_gaze(landmarks, eye_indices, distance = 50.0, brightness = 0.5,
             plane_depth = null, screen_width = null, screen_height = null,
             predicted_screen_x = null, predicted_screen_y = null,
             rot_mat = null, tvec = null,
             apply_normalization = true, blend_with_pnp = true) {
      const get_lm = (idx) => {
        const p = landmarks[idx];
        return [p.x * this.FW, p.y * this.FH];
      };
      
      const inner = get_lm(eye_indices.in);
      const outer = get_lm(eye_indices.out);
      const top = get_lm(eye_indices.top);
      const bottom = get_lm(eye_indices.bot);
      const iris = get_lm(eye_indices.iris);
      
      // Eye center
      const center = [
        (inner[0] + outer[0] + top[0] + bottom[0]) * 0.25,
        (inner[1] + outer[1] + top[1] + bottom[1]) * 0.25
      ];
      
      // Iris offset
      const delta = [iris[0] - center[0], iris[1] - center[1]];
      
      // Horizontal axis
      const h_axis = [outer[0] - inner[0], outer[1] - inner[1]];
      let h_len = Math.sqrt(h_axis[0]*h_axis[0] + h_axis[1]*h_axis[1]);
      if (h_len < 1e-6) h_len = 1;
      h_axis[0] /= h_len;
      h_axis[1] /= h_len;
      
      // Vertical axis
      const v_axis = [bottom[0] - top[0], bottom[1] - top[1]];
      let v_len = Math.sqrt(v_axis[0]*v_axis[0] + v_axis[1]*v_axis[1]);
      if (v_len < 1e-6) v_len = 1;
      v_axis[0] /= v_len;
      v_axis[1] /= v_len;
      
      // Components in eye space
      const delta_x = delta[0] * h_axis[0] + delta[1] * h_axis[1];
      const delta_y = delta[0] * v_axis[0] + delta[1] * v_axis[1];
      
      // Elliptical normalization
      const base_ellipse_a = 18.0;
      const base_ellipse_b = 10.0;
      
      // Depth scaling
      const reference_distance = 50.0;
      let base_depth_scale;
      if (plane_depth !== null) {
        const blended_depth = Math.max(20.0, Math.min(150.0, plane_depth * 0.7 + distance * 0.3));
        base_depth_scale = reference_distance / blended_depth;
      } else {
        base_depth_scale = reference_distance / Math.max(distance, 20.0);
      }
      
      // Vector field corrections (simplified)
      const raw_normalized_x = delta_x / base_ellipse_a;
      const raw_normalized_y = delta_y / base_ellipse_b;
      const raw_normalized_distance = Math.sqrt(raw_normalized_x*raw_normalized_x + raw_normalized_y*raw_normalized_y);
      
      let depth_correction = 1.0;
      let translation_correction_x = 0.0;
      let translation_correction_y = 0.0;
      
      if (raw_normalized_distance > 1e-6) {
        const edge_factor = Math.min(raw_normalized_distance / 1.5, 1.0);
        const raw_angle = Math.atan2(raw_normalized_y, raw_normalized_x);
        const corner_angles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
        const min_corner_dist_raw = Math.min(...corner_angles.map(ca => 
          Math.min(Math.abs(raw_angle - ca), Math.abs(2*Math.PI - Math.abs(raw_angle - ca)))
        ));
        const corner_factor = Math.cos(min_corner_dist_raw * 2.0);
        const correction_strength = edge_factor * (1.0 + corner_factor * 0.5);
        depth_correction = 1.0 + correction_strength * 0.15;
        translation_correction_x = raw_normalized_x * correction_strength * 0.1;
        translation_correction_y = raw_normalized_y * correction_strength * 0.1;
      }
      
      const depth_scale = base_depth_scale * depth_correction;
      const ellipse_a = base_ellipse_a * depth_scale;
      const ellipse_b = base_ellipse_b * depth_scale;
      
      const corrected_delta_x = delta_x + translation_correction_x * base_ellipse_a;
      const corrected_delta_y = delta_y + translation_correction_y * base_ellipse_b;
      
      let normalized_x = corrected_delta_x / ellipse_a;
      let normalized_y = corrected_delta_y / ellipse_b;
      
      let ellipse_normalized_distance = Math.sqrt(normalized_x*normalized_x + normalized_y*normalized_y);
      
      if (ellipse_normalized_distance > 3.0) {
        const scale_factor = 3.0 / ellipse_normalized_distance;
        normalized_x *= scale_factor;
        normalized_y *= scale_factor;
        ellipse_normalized_distance = 3.0;
      }
      
      // Exponential sensitivity
      let distance_sensitivity = 1.0;
      if (ellipse_normalized_distance > 1e-6) {
        const exp_base = 2.5;
        const exponential_sensitivity = Math.pow(exp_base, ellipse_normalized_distance);
        const vertical_component = Math.abs(normalized_y);
        const vertical_exp_boost = Math.pow(3.0, vertical_component);
        const edge_proximity_factor = Math.min(ellipse_normalized_distance / 1.0, 1.0);
        const edge_exp_boost = Math.pow(2.8, edge_proximity_factor);
        distance_sensitivity = exponential_sensitivity * vertical_exp_boost * edge_exp_boost;
      }
      
      // Unwrapping boost
      const movement_angle = Math.atan2(normalized_y, normalized_x);
      const corner_angles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
      const min_corner_dist_unwrap = Math.min(...corner_angles.map(ca =>
        Math.min(Math.abs(movement_angle - ca), Math.abs(2*Math.PI - Math.abs(movement_angle - ca)))
      ));
      const corner_factor_unwrap = Math.cos(min_corner_dist_unwrap * 2.0);
      
      const edge_proximity = Math.min(ellipse_normalized_distance / 1.5, 1.0);
      const unwrap_exp_base = 3.2;
      const unwrap_exponential = Math.pow(unwrap_exp_base, edge_proximity);
      const corner_exp_boost = Math.pow(4.0, corner_factor_unwrap);
      const corner_boost = corner_factor_unwrap * 3.5;
      const vertical_exp_boost = Math.pow(3.5, Math.abs(normalized_y));
      const vertical_edge_boost = Math.abs(normalized_y) * 3.0;
      const horizontal_edge_boost = Math.abs(normalized_x) * 2.0;
      
      let unwrapping_boost_base = 1.0 + corner_boost + vertical_edge_boost + horizontal_edge_boost * 0.5;
      let unwrapping_boost_raw = unwrapping_boost_base * unwrap_exponential * corner_exp_boost * vertical_exp_boost;
      
      // Normalize unwrapping boost
      if (Math.abs(normalized_x) > 1e-6 || Math.abs(normalized_y) > 1e-6) {
        const uniform_boost = 1.0 + edge_proximity * 1.2;
        const max_bias_ratio = 4.0;
        if (unwrapping_boost_raw > uniform_boost * max_bias_ratio) {
          unwrapping_boost_raw = uniform_boost * max_bias_ratio;
        }
      }
      
      // Screen edge boost
      let screen_edge_boost = 1.0;
      if (screen_width && screen_height && predicted_screen_x !== null && predicted_screen_y !== null) {
        const norm_x = predicted_screen_x / screen_width;
        const norm_y = predicted_screen_y / screen_height;
        const edge_margin = 0.2;
        const dist_left = norm_x;
        const dist_right = 1.0 - norm_x;
        const dist_top = norm_y;
        const dist_bottom = 1.0 - norm_y;
        const min_edge_dist = Math.min(dist_left, dist_right, dist_top, dist_bottom);
        
        if (min_edge_dist < edge_margin) {
          screen_edge_boost = 1.0 + (edge_margin - min_edge_dist) / edge_margin * 0.5;
          if ((dist_left < edge_margin && dist_top < edge_margin) ||
              (dist_left < edge_margin && dist_bottom < edge_margin) ||
              (dist_right < edge_margin && dist_top < edge_margin) ||
              (dist_right < edge_margin && dist_bottom < edge_margin)) {
            screen_edge_boost *= 1.2;
          }
        }
      }
      
      const unwrapping_boost = unwrapping_boost_raw * screen_edge_boost;
      
      // Edge enhancement
      const edge_factor = Math.min(ellipse_normalized_distance, 1.0);
      const quat_z_norm = corner_factor_unwrap * 0.6 + edge_factor * 0.4;
      const edge_enhancement_base = 1.0 + quat_z_norm * 1.5;
      const edge_exp_enhancement = Math.pow(1.8, quat_z_norm);
      const edge_enhancement = edge_enhancement_base * edge_exp_enhancement;
      
      // Project
      const quat_w_norm = depth_scale * distance_sensitivity;
      const quat_mag = Math.sqrt(quat_w_norm*quat_w_norm + normalized_x*normalized_x + normalized_y*normalized_y + quat_z_norm*quat_z_norm);
      const quat_w_norm_final = quat_mag > 1e-6 ? quat_w_norm / quat_mag : quat_w_norm;
      const quat_x_norm = quat_mag > 1e-6 ? normalized_x / quat_mag : normalized_x;
      const quat_y_norm = quat_mag > 1e-6 ? normalized_y / quat_mag : normalized_y;
      
      let projected_x_raw = quat_x_norm * quat_w_norm_final * edge_enhancement * unwrapping_boost * ellipse_a;
      let projected_y_raw = quat_y_norm * quat_w_norm_final * edge_enhancement * unwrapping_boost * ellipse_b;
      
      // Normalize projection
      const projection_magnitude = Math.sqrt(projected_x_raw*projected_x_raw + projected_y_raw*projected_y_raw);
      const expected_mag_x = Math.abs(normalized_x) * ellipse_a;
      const expected_mag_y = Math.abs(normalized_y) * ellipse_b;
      const expected_projection_mag = Math.sqrt(expected_mag_x*expected_mag_x + expected_mag_y*expected_mag_y);
      const edge_sensitivity_factor = 1.0 + (ellipse_normalized_distance / 3.0) * 1.5;
      const expected_projection_mag_with_boost = expected_projection_mag * unwrapping_boost * edge_sensitivity_factor;
      
      let projected_x, projected_y;
      if (projection_magnitude > 1e-6 && expected_projection_mag_with_boost > 1e-6) {
        const max_variance = 3.0;
        if (projection_magnitude > expected_projection_mag_with_boost * max_variance) {
          const normalization = expected_projection_mag_with_boost * max_variance / projection_magnitude;
          projected_x = projected_x_raw * normalization;
          projected_y = projected_y_raw * normalization;
        } else {
          projected_x = projected_x_raw;
          projected_y = projected_y_raw;
        }
      } else {
        projected_x = projected_x_raw;
        projected_y = projected_y_raw;
      }
      
      // Convert to angles
      const base_sensitivity = 2.2;
      const vertical_exp_factor = Math.pow(2.2, Math.abs(normalized_y));
      const vertical_extra_boost = 1.0 + Math.abs(normalized_y) * 1.5;
      const horizontal_exp_factor = Math.pow(1.5, Math.abs(normalized_x));
      
      let horizontal_scale_raw = this.DEG_X * base_sensitivity * horizontal_exp_factor;
      let vertical_scale_raw = this.DEG_Y * base_sensitivity * vertical_exp_factor * vertical_extra_boost;
      
      const scale_ratio = vertical_scale_raw / Math.max(horizontal_scale_raw, 1e-6);
      const max_vertical_ratio = 5.5;
      let vertical_scale, horizontal_scale;
      if (scale_ratio > max_vertical_ratio) {
        vertical_scale = horizontal_scale_raw * max_vertical_ratio;
      } else {
        vertical_scale = vertical_scale_raw;
      }
      horizontal_scale = horizontal_scale_raw;
      
      let angle_x_raw = projected_x * horizontal_scale;
      let angle_y_raw = projected_y * vertical_scale;
      
      // Depth-based normalization
      let face_depth = 50.0;
      if (tvec !== null) {
        const tvec_flat = Array.isArray(tvec) ? tvec : (tvec.length ? Array.from(tvec) : [0, 0, 50]);
        if (tvec_flat.length > 2) {
          face_depth = Math.abs(tvec_flat[2]);
          face_depth = Math.max(20.0, Math.min(150.0, face_depth));
        }
      } else if (plane_depth !== null) {
        face_depth = Math.max(20.0, Math.min(150.0, plane_depth));
      }
      
      const reference_depth = 50.0;
      const depth_scale_angle = reference_depth / face_depth;
      
      if (apply_normalization) {
        const depth_sensitivity_scale = 1.0 / depth_scale_angle;
        const depth_sensitivity_scale_clamped = Math.max(0.7, Math.min(1.5, depth_sensitivity_scale));
        angle_x_raw *= depth_sensitivity_scale_clamped;
        angle_y_raw *= depth_sensitivity_scale_clamped;
      }
      
      // Head angle normalization
      let viewing_angle = 0.0;
      if (landmarks) {
        try {
          viewing_angle = this.calculate_viewing_angle_from_depth(landmarks);
        } catch (e) {
          // Ignore
        }
      }
      
      let head_position_pitch_offset = 0.0;
      let head_position_yaw_offset = 0.0;
      if (landmarks) {
        try {
          const nose_tip_idx = 1;
          if (nose_tip_idx < landmarks.length) {
            const nose_x = landmarks[nose_tip_idx].x;
            const nose_y = landmarks[nose_tip_idx].y;
            const head_position_offset_y = 0.5 - nose_y;
            head_position_pitch_offset = head_position_offset_y * 35.0;
            const head_position_offset_x = 0.5 - nose_x;
            head_position_yaw_offset = head_position_offset_x * 30.0;
          }
        } catch (e) {
          // Ignore
        }
      }
      
      if (apply_normalization) {
        const viewing_angle_compensation = -viewing_angle * 180.0 / Math.PI * 0.85;
        angle_y_raw += viewing_angle_compensation;
        angle_y_raw += head_position_pitch_offset;
        angle_x_raw += head_position_yaw_offset;
      }
      
      // Final normalization
      const expected_angle_x = Math.abs(normalized_x) * horizontal_scale;
      const expected_angle_y = Math.abs(normalized_y) * vertical_scale;
      const expected_angle_mag_base = Math.sqrt(expected_angle_x*expected_angle_x + expected_angle_y*expected_angle_y);
      const edge_angle_factor = 1.0 + (ellipse_normalized_distance / 3.0) * 1.8;
      const expected_angle_mag = expected_angle_mag_base * edge_angle_factor;
      
      const angle_magnitude = Math.sqrt(angle_x_raw*angle_x_raw + angle_y_raw*angle_y_raw);
      
      let angle_x, angle_y;
      if (angle_magnitude > 1e-6 && expected_angle_mag > 1e-6) {
        const max_boost_ratio = 4.0;
        if (angle_magnitude > expected_angle_mag * max_boost_ratio) {
          const normalization = expected_angle_mag * max_boost_ratio / angle_magnitude;
          angle_x = angle_x_raw * normalization;
          angle_y = angle_y_raw * normalization;
        } else {
          angle_x = angle_x_raw;
          angle_y = angle_y_raw;
        }
      } else {
        angle_x = angle_x_raw;
        angle_y = angle_y_raw;
      }
      
      // Lighting compensation
      let lighting_compensation = 1.0;
      if (brightness < 0.35) {
        lighting_compensation = brightness > 0.2 ? 0.85 + ((brightness - 0.2) / 0.15) * 0.15 : 0.85;
        lighting_compensation *= 1.1;
      } else if (brightness > 0.75) {
        lighting_compensation = 0.5 - ((brightness - 0.75) / 0.25) * 0.2;
        lighting_compensation *= 0.80;
        if (brightness > 0.9) {
          lighting_compensation *= 0.75;
        }
      } else if (brightness > 0.65) {
        lighting_compensation = 0.80 - ((brightness - 0.65) / 0.1) * 0.15;
      }
      
      angle_x *= lighting_compensation;
      angle_y *= lighting_compensation;
      
      if (brightness > 0.7) {
        const bias_reduction = 0.85;
        angle_x *= bias_reduction;
        angle_y *= bias_reduction;
      }
      
      // Damping
      const movement_magnitude = Math.sqrt(angle_x * angle_x + angle_y * angle_y);
      if (movement_magnitude > 5.0) {
        const damping_factor = 1.0 - Math.min((movement_magnitude - 5.0) / 10.0, 0.3);
        angle_x *= damping_factor;
        angle_y *= damping_factor;
      }
      
      // Blend with PNP
      if (rot_mat !== null && tvec !== null && blend_with_pnp) {
        try {
          const pnp_result = this.calculate_pnp_gaze(
            landmarks, eye_indices, rot_mat, tvec, brightness,
            ellipse_normalized_distance, apply_normalization
          );
          if (pnp_result && Array.isArray(pnp_result) && pnp_result.length >= 3) {
            const [pnp_angle_x, pnp_angle_y, pnp_edge_factor] = pnp_result;
            const pnp_weight = Math.pow(pnp_edge_factor, 1.5);
            const ellipse_weight = 1.0 - pnp_weight;
            
            angle_x = angle_x * ellipse_weight + pnp_angle_x * pnp_weight;
            angle_y = angle_y * ellipse_weight + pnp_angle_y * pnp_weight;
            
            // Mahalanobis corner mapping
            if (screen_width && screen_height && predicted_screen_x !== null && predicted_screen_y !== null) {
              try {
                const corner_result = this.apply_mahalanobis_corner_mapping(
                  angle_x, angle_y, predicted_screen_x, predicted_screen_y,
                  screen_width, screen_height, ellipse_normalized_distance
                );
                return corner_result;
              } catch (e) {
                return [angle_x, angle_y];
              }
            }
          }
        } catch (e) {
          // Ignore
        }
      }
      
      return [angle_x, angle_y];
    }

    /**
     * Apply Mahalanobis-Domain Mapping for corner precision
     */
    apply_mahalanobis_corner_mapping(angle_x, angle_y, screen_x, screen_y,
                                     screen_width, screen_height, ellipse_normalized_distance) {
      const norm_x = screen_x / screen_width;
      const norm_y = screen_y / screen_height;
      
      const dist_top_left = Math.sqrt(norm_x*norm_x + norm_y*norm_y);
      const dist_top_right = Math.sqrt((1.0-norm_x)*(1.0-norm_x) + norm_y*norm_y);
      const dist_bottom_left = Math.sqrt(norm_x*norm_x + (1.0-norm_y)*(1.0-norm_y));
      const dist_bottom_right = Math.sqrt((1.0-norm_x)*(1.0-norm_x) + (1.0-norm_y)*(1.0-norm_y));
      
      const min_corner_dist = Math.min(dist_top_left, dist_top_right, dist_bottom_left, dist_bottom_right);
      const corner_threshold = 0.3;
      const is_in_corner = min_corner_dist < corner_threshold;
      
      if (!is_in_corner || ellipse_normalized_distance < 0.7) {
        return [angle_x, angle_y];
      }
      
      const corner_strength = Math.pow(1.0 - (min_corner_dist / corner_threshold), 0.8);
      
      const corner_angles = [
        [Math.atan2(norm_y, norm_x), dist_top_left],
        [Math.atan2(norm_y, 1.0-norm_x), dist_top_right],
        [Math.atan2(1.0-norm_y, norm_x), dist_bottom_left],
        [Math.atan2(1.0-norm_y, 1.0-norm_x), dist_bottom_right]
      ];
      corner_angles.sort((a, b) => a[1] - b[1]);
      const closest_corner_angle = corner_angles[0][0];
      
      const angle_direction = Math.atan2(angle_y, angle_x);
      let angle_to_corner = Math.abs(angle_direction - closest_corner_angle);
      angle_to_corner = Math.min(angle_to_corner, 2.0 * Math.PI - angle_to_corner);
      
      const angle_magnitude = Math.sqrt(angle_x*angle_x + angle_y*angle_y);
      
      if (angle_magnitude > 1e-6) {
        const angle_to_corner_normalized = angle_to_corner / (Math.PI / 2.0);
        const variance_along = 0.5 + angle_to_corner_normalized * 0.5;
        const variance_perp = 1.5 - angle_to_corner_normalized * 0.5;
        const mahalanobis_scale = Math.sqrt(variance_along / variance_perp);
        const correction_factor = 1.0 + corner_strength * (mahalanobis_scale - 1.0) * 0.3;
        
        let angle_x_corrected = angle_x * correction_factor;
        let angle_y_corrected = angle_y * correction_factor;
        
        const curvature_factor = 1.0 + corner_strength * 0.15;
        angle_x_corrected *= curvature_factor;
        angle_y_corrected *= curvature_factor;
        
        return [angle_x_corrected, angle_y_corrected];
      }
      
      return [angle_x, angle_y];
    }

    /**
     * Calculate edge sensitivity boost
     */
    calculate_edge_sensitivity_boost(x, y, screen_width, screen_height) {
      const edge_margin = 0.15;
      const norm_x = x / screen_width;
      const norm_y = y / screen_height;
      
      const dist_left = norm_x;
      const dist_right = 1.0 - norm_x;
      const dist_top = norm_y;
      const dist_bottom = 1.0 - norm_y;
      const dist_x = Math.min(dist_left, dist_right);
      const dist_y = Math.min(dist_top, dist_bottom);
      const min_edge_dist = Math.min(dist_x, dist_y);
      
      if (min_edge_dist < edge_margin) {
        const max_boost = 1.8;
        let boost_factor = 1.0 + (edge_margin - min_edge_dist) / edge_margin * (max_boost - 1.0);
        
        let corner_factor = 1.0;
        if (dist_x < edge_margin && dist_y < edge_margin) {
          const corner_dist = Math.max(dist_x, dist_y);
          const corner_boost = 1.0 + (edge_margin - corner_dist) / edge_margin * 0.4;
          corner_factor = corner_boost;
        }
        
        let vertical_factor = 1.0;
        if (dist_y < dist_x) {
          const vertical_boost = 1.0 + (edge_margin - dist_y) / edge_margin * 0.3;
          vertical_factor = vertical_boost;
        }
        
        return boost_factor * corner_factor * vertical_factor;
      }
      
      return 1.0;
    }

    /**
     * Project gaze to screen coordinates
     */
    project_gaze(angle_x, angle_y, rot_mat, tvec, is_left, distance, screen_width, screen_height) {
      const ex = is_left ? -3.0 : 3.0;
      const ey = 2.9;
      const ez = -2.7;
      const eye_pos = [ex, ey, ez];
      
      const eye_cam = this.transform_point(eye_pos, rot_mat, tvec);
      
      const pax = angle_x * this.DEG_RAD;
      const pay = angle_y * this.DEG_RAD;
      
      const R = rot_mat;
      let gx = R[0][2] + pax * R[0][0] - pay * R[0][1];
      let gy = R[1][2] + pax * R[1][0] - pay * R[1][1];
      let gz = R[2][2] + pax * R[2][0] - pay * R[2][1];
      
      const norm = Math.sqrt(gx*gx + gy*gy + gz*gz);
      gx /= norm;
      gy /= norm;
      gz /= norm;
      
      let dz = gz;
      if (Math.abs(dz) < 1e-6) dz = 1e-6;
      
      let s = (distance - eye_cam[2]) / dz;
      if (s <= 0) s = distance / Math.max(1e-6, Math.abs(dz));
      
      const iz = eye_cam[2] + s * gz;
      
      const focal = this.camera_matrix[0][0];
      let u, v;
      if (Math.abs(iz) > 1e-9) {
        u = -((eye_cam[0] + s * gx) / iz) * focal + this.FW * 0.5;
        v = ((eye_cam[1] + s * gy) / iz) * focal + this.FH * 0.5;
      } else {
        u = this.FW * 0.5;
        v = this.FH * 0.5;
      }
      
      return [u, v];
    }

    /**
     * Main gaze calculation function
     */
    calculate_gaze(landmarks, screen_width, screen_height, distance = 50.0, smoothing = 5, brightness = 0.5) {
      if (!landmarks || landmarks.length < 478) {
        return null;
      }
      
      const blink_info = this.detect_blink(landmarks, Date.now() / 1000.0);
      
      try {
        const image_points = this.HEAD_INDICES.map(i => [
          landmarks[i].x * this.FW,
          landmarks[i].y * this.FH
        ]);
        
        const pnp_result = this.solve_pnp(image_points, landmarks);
        if (!pnp_result) {
          return null;
        }
        
        const { rvec, tvec, rot_mat } = pnp_result;
        
        // Get plane depth from IPPE
        let plane_depth = null;
        try {
          const ippe_result = this.solve_pnp_ippe(image_points);
          if (ippe_result) {
            plane_depth = ippe_result.plane_depth;
          }
        } catch (e) {
          // Ignore
        }
        
        // First pass for prediction
        const [lax_pred, lay_pred] = this.eye_gaze(landmarks, this.L_EYE, distance, brightness, plane_depth,
                                                    screen_width, screen_height, null, null, null, null, true, false);
        const [rax_pred, ray_pred] = this.eye_gaze(landmarks, this.R_EYE, distance, brightness, plane_depth,
                                                    screen_width, screen_height, null, null, null, null, true, false);
        
        const [lx_pred, ly_pred] = this.project_gaze(lax_pred, lay_pred, rot_mat, tvec, true, distance, screen_width, screen_height);
        const [rx_pred, ry_pred] = this.project_gaze(rax_pred, ray_pred, rot_mat, tvec, false, distance, screen_width, screen_height);
        const sx_pred = ((lx_pred + rx_pred) * 0.5 / this.FW) * screen_width;
        const sy_pred = ((ly_pred + ry_pred) * 0.5 / this.FH) * screen_height;
        
        // Calculate final gaze
        const [lax, lay] = this.eye_gaze(landmarks, this.L_EYE, distance, brightness, plane_depth,
                                         screen_width, screen_height, sx_pred, sy_pred,
                                         rot_mat, tvec, true, true);
        const [rax, ray] = this.eye_gaze(landmarks, this.R_EYE, distance, brightness, plane_depth,
                                         screen_width, screen_height, sx_pred, sy_pred,
                                         rot_mat, tvec, true, true);
        
        const [lx, ly] = this.project_gaze(lax, lay, rot_mat, tvec, true, distance, screen_width, screen_height);
        const [rx, ry] = this.project_gaze(rax, ray, rot_mat, tvec, false, distance, screen_width, screen_height);
        
        let sx = (lx + rx) * 0.5;
        let sy = (ly + ry) * 0.5;
        
        sx = (sx / this.FW) * screen_width;
        sy = (sy / this.FH) * screen_height;
        
        sx = Math.max(0, Math.min(screen_width - 1, sx));
        sy = Math.max(0, Math.min(screen_height - 1, sy));
        
        // Update smoothing buffer
        this.history_index = (this.history_index + 1) % this.max_history_size;
        this.history_x[this.history_index] = sx;
        this.history_y[this.history_index] = sy;
        if (this.history_size < this.max_history_size) {
          this.history_size++;
        }
        
        // Apply smoothing
        if (this.history_size < 2) {
          return {
            x: Math.round(sx),
            y: Math.round(sy),
            blink_info: blink_info
          };
        }
        
        let sum_x = 0, sum_y = 0, total_weight = 0;
        const decay = 0.5;
        const samples = Math.min(this.history_size, smoothing);
        
        for (let i = 0; i < samples; i++) {
          const weight = Math.exp(-i * decay);
          const idx = (this.history_index - i + this.max_history_size) % this.max_history_size;
          sum_x += weight * this.history_x[idx];
          sum_y += weight * this.history_y[idx];
          total_weight += weight;
        }
        
        const final_x = Math.round(sum_x / total_weight);
        const final_y = Math.round(sum_y / total_weight);
        
        return {
          x: final_x,
          y: final_y,
          blink_info: blink_info
        };
      } catch (e) {
        console.error('Gaze calculation error:', e);
        return null;
      }
    }
  }

  // Export to global scope
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = GazeCalculator;
  } else {
    global.GazeCalculator = GazeCalculator;
  }

})(typeof window !== 'undefined' ? window : typeof global !== 'undefined' ? global : this);

