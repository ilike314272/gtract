/**
 * Post-processing module for gaze tracking
 * Provides smoothing and pupil precision enhancement
 */

/**
 * Reading Detector - Detects reading patterns (horizontal back-and-forth movements with downward progression)
 */
class ReadingDetector {
    constructor() {
        this.historySize = 300; // Keep large window of bins (~10 seconds at 30fps)
        this.readingCooldown = 0.1; // Cooldown period - very short to allow frequent detection during reading
        
        this.gazeHistory = []; // List of {x, y, timestamp} objects
        this.binHistory = []; // Large queue of bins visited: [{bin, timestamp}]
        this.lastReadingDetection = 0.0;
        this.lastBin = null; // Track last bin for crossing detection
        this.binCrossings = []; // List of recent bin crossings for visualization
        this.BIN_COUNT = 40; // Coarse grid: ~2.5% of width per bin
        this.BIN_HISTORY_WINDOW = 10.0; // Keep 10 seconds of bin history for round trip detection
    }
    
    /**
     * Add a gaze point and check for reading pattern
     * @param {number} x - Gaze X coordinate
     * @param {number} y - Gaze Y coordinate
     * @param {number} screenWidth - Screen width
     * @param {number} screenHeight - Screen height
     * @returns {boolean} True if reading is detected
     */
    addGazePoint(x, y, screenWidth, screenHeight) {
        const currentTime = performance.now() / 1000.0; // Convert to seconds
        
        // Normalize coordinates to [0, 1]
        const xNorm = x / screenWidth;
        const yNorm = y / screenHeight;
        
        // Calculate current bin for crossing detection
        let currentBin = Math.floor(xNorm * this.BIN_COUNT);
        if (currentBin < 0) currentBin = 0;
        if (currentBin >= this.BIN_COUNT) currentBin = this.BIN_COUNT - 1;
        
        // Track bin crossings for visualization (only when bin actually changes)
        if (this.lastBin !== null && currentBin !== this.lastBin) {
            // Bin crossed! Calculate bin edge position (use the edge between bins)
            const binEdgeX = (Math.max(currentBin, this.lastBin) / this.BIN_COUNT) * screenWidth;
            this.binCrossings.push({
                x: binEdgeX,
                timestamp: currentTime
            });
            
            // Keep only recent crossings (last 1 second)
            this.binCrossings = this.binCrossings.filter(c => currentTime - c.timestamp <= 1.0);
            
            console.log(`Bin crossed: ${this.lastBin} -> ${currentBin}, edge at x=${binEdgeX.toFixed(0)}`);
        }
        this.lastBin = currentBin;
        
        // Add current bin to bin history queue (only when bin changes or first time)
        if (this.binHistory.length === 0 || this.binHistory[this.binHistory.length - 1].bin !== currentBin) {
            this.binHistory.push({ bin: currentBin, timestamp: currentTime });
        }
        
        // Maintain large window of bin history
        const cutoffTime = currentTime - this.BIN_HISTORY_WINDOW;
        this.binHistory = this.binHistory.filter(b => b.timestamp > cutoffTime);
        
        // Also keep gaze history for other purposes
        this.gazeHistory.push({ x: xNorm, y: yNorm, timestamp: currentTime });
        const gazeCutoffTime = currentTime - this.BIN_HISTORY_WINDOW;
        this.gazeHistory = this.gazeHistory.filter(p => p.timestamp > gazeCutoffTime);
        
        // Check if we have enough data
        if (this.binHistory.length < 3) {
            return false;
        }
        
        // Check cooldown
        if (currentTime - this.lastReadingDetection < this.readingCooldown) {
            return false;
        }
        
        // Detect reading pattern (round trips to same bins)
        const detected = this._detectReadingPattern(currentTime);
        if (detected) {
            console.log(`✅ READING DETECTED! Time: ${currentTime.toFixed(2)}, Bin history length: ${this.binHistory.length}`);
            this.lastReadingDetection = currentTime;
            return true;
        }
        
        return false;
    }
    
    /**
     * Detect reading pattern: detect round trips to the same bin (go to a bin, leave, come back)
     * Requires 2+ round trips to the same bin(s) to trigger reading detection.
     * @param {number} currentTime - Current time in seconds
     * @returns {boolean} True if reading pattern is detected
     */
    _detectReadingPattern(currentTime) {
        if (this.binHistory.length < 3) {
            return false;
        }
        
        // Track round trips: visit bin A, leave it (visit other bins), return to bin A
        // A round trip means: we visit a bin, then leave it (go to different bins), then return to it
        
        const binVisitCount = new Map(); // Map bin -> number of round trips (returns) to this bin
        let visitedBins = new Set(); // Bins we've visited at least once
        let previousBin = null;
        
        // Go through bin history sequentially
        for (let i = 0; i < this.binHistory.length; i++) {
            const entry = this.binHistory[i];
            const bin = entry.bin;
            
            // Skip if we're still in the same bin (no change)
            if (previousBin === bin) {
                continue;
            }
            
            // If we're entering a bin we've visited before (after having left it), it's a round trip
            if (previousBin !== null && visitedBins.has(bin) && previousBin !== bin) {
                // Round trip! We left previousBin, and now we're returning to bin
                binVisitCount.set(bin, (binVisitCount.get(bin) || 0) + 1);
                console.log(`  Round trip detected: ${previousBin} -> ${bin} (bin ${bin} now has ${binVisitCount.get(bin)} round trips)`);
            }
            
            // Mark that we've visited this bin
            visitedBins.add(bin);
            previousBin = bin;
        }
        
        // Check if any bin has 2+ round trips (we've returned to the same bin at least twice)
        let maxRoundTripsForAnyBin = 0;
        for (const count of binVisitCount.values()) {
            maxRoundTripsForAnyBin = Math.max(maxRoundTripsForAnyBin, count);
        }
        
        // Also count total round trips across all bins
        let totalRoundTrips = 0;
        for (const count of binVisitCount.values()) {
            totalRoundTrips += count;
        }
        
        // Trigger reading detection if we have 2+ round trips to the same bin, or 3+ total round trips
        const hasReadingPattern = maxRoundTripsForAnyBin >= 2 || totalRoundTrips >= 3;
        
        // Debug logging - always log when we have enough history
        if (this.binHistory.length >= 3) {
            console.log(`Reading detection: maxRoundTripsForAnyBin=${maxRoundTripsForAnyBin}, totalRoundTrips=${totalRoundTrips}, binHistory.length=${this.binHistory.length}, pattern=${hasReadingPattern}`);
            if (binVisitCount.size > 0) {
                const roundTripDetails = Object.fromEntries(binVisitCount);
                console.log(`  Round trips by bin:`, roundTripDetails);
            }
            // Also log the bin sequence for debugging (only unique consecutive bins)
            const binSequence = [];
            let lastBinInSeq = null;
            for (const entry of this.binHistory) {
                if (entry.bin !== lastBinInSeq) {
                    binSequence.push(entry.bin);
                    lastBinInSeq = entry.bin;
                }
            }
            console.log(`  Bin sequence: ${binSequence.join('->')}`);
        }
        
        return hasReadingPattern;
    }
    
    /**
     * Get recent bin crossings for visualization
     * @returns {Array} Array of {x, timestamp} objects for bin crossings
     */
    getBinCrossings() {
        return this.binCrossings;
    }
}

class GazePostProcessor {
    constructor(options = {}) {
        // Smoothing configuration
        this.smoothingEnabled = options.smoothingEnabled !== false;
        this.smoothingWindow = options.smoothingWindow || 10;
        this.smoothingAlpha = options.smoothingAlpha || 0.3; // EMA alpha (0-1, lower = more smoothing)
        
        // Pupil precision configuration
        this.pupilPrecisionEnabled = options.pupilPrecisionEnabled !== false;
        this.pupilWeight = options.pupilWeight || 0.6; // Weight of pupil correction (0-1) - increased from 0.3 to 0.6
        
        // History buffers for statistical smoothing
        this.history = [];
        this.maxHistorySize = Math.max(this.smoothingWindow, 20);
        
        // Exponential Moving Average state (statistical smoothing)
        this.emaX = null;
        this.emaY = null;
        this.emaInitialized = false;
        
        // Bias correction state (prevents drift/overshoot accumulation)
        this.biasX = 0;
        this.biasY = 0;
        this.biasDecay = 0.95; // Bias decays by 5% per frame
        this.biasThreshold = 0.5; // Minimum movement to accumulate bias
        
        // Simple ellipse model parameters
        this.baseEllipseA = 18.0; // Horizontal semi-axis (cm)
        this.baseEllipseB = 10.0; // Vertical semi-axis (cm)
        
        // Eye indices for ellipse model
        this.L_EYE = { in: 133, out: 33, top: 159, bot: 145, iris: 468 };
        this.R_EYE = { in: 362, out: 263, top: 386, bot: 374, iris: 473 };
        
        // Screen dimensions
        this.screenWidth = options.screenWidth || window.screen.width;
        this.screenHeight = options.screenHeight || window.screen.height;
        
        // Frame dimensions (for pupil calculation)
        this.frameWidth = options.frameWidth || 480;
        this.frameHeight = options.frameHeight || 360;
        
        // Distance from screen (for depth-aware ellipse scaling)
        this.distance = options.distance || 50.0;
        
        // Face mesh instance (will be set externally)
        this.faceMesh = null;
        this.landmarks = null;
        
        // Eye landmark indices (MediaPipe Face Mesh)
        this.LEFT_EYE_INDICES = [
            33, 7, 163, 144, 145, 153, 154, 155, 133,
            173, 157, 158, 159, 160, 161, 246
        ];
        this.RIGHT_EYE_INDICES = [
            263, 249, 390, 373, 374, 380, 381, 382,
            362, 398, 384, 385, 386, 387, 388, 466
        ];
        this.LEFT_IRIS = 468;
        this.RIGHT_IRIS = 473;
        
        // Reading detector
        this.readingDetector = new ReadingDetector();
    }
    
    /**
     * Check if reading pattern is detected and return the result
     * @param {number} x - Gaze X coordinate
     * @param {number} y - Gaze Y coordinate
     * @returns {boolean} True if reading is detected
     */
    checkReading(x, y) {
        if (!this.readingDetector) {
            return false;
        }
        return this.readingDetector.addGazePoint(x, y, this.screenWidth, this.screenHeight);
    }
    
    /**
     * Get recent bin crossings for visualization
     * @returns {Array} Array of {x, timestamp} objects for bin crossings
     */
    getBinCrossings() {
        if (!this.readingDetector) {
            return [];
        }
        return this.readingDetector.getBinCrossings();
    }
    
    /**
     * Set the MediaPipe FaceMesh instance for pupil precision
     */
    setFaceMesh(faceMesh) {
        this.faceMesh = faceMesh;
    }
    
    /**
     * Update landmarks from MediaPipe results
     */
    updateLandmarks(landmarks) {
        this.landmarks = landmarks;
    }
    
    /**
     * REMOVED: PNP solver - client only uses ellipse and statistics
     */
    _removed_solvePNP(imagePoints, modelPoints) {
        if (imagePoints.length !== modelPoints.length || imagePoints.length < 4) {
            return null;
        }
        
        try {
            // Build measurement matrix
            const n = imagePoints.length;
            const A = [];
            
            for (let i = 0; i < n; i++) {
                const X = modelPoints[i][0];
                const Y = modelPoints[i][1];
                const Z = modelPoints[i][2];
                const u = imagePoints[i][0];
                const v = imagePoints[i][1];
                
                const fx = this.cameraMatrix[0][0];
                const fy = this.cameraMatrix[1][1];
                const cx = this.cameraMatrix[0][2];
                const cy = this.cameraMatrix[1][2];
                
                // Normalize coordinates
                const xn = (u - cx) / fx;
                const yn = (v - cy) / fy;
                
                // DLT equations
                A.push([X, Y, Z, 1, 0, 0, 0, 0, -xn * X, -xn * Y, -xn * Z, -xn]);
                A.push([0, 0, 0, 0, X, Y, Z, 1, -yn * X, -yn * Y, -yn * Z, -yn]);
            }
            
            // Solve using SVD (simplified - using pseudo-inverse)
            // In practice, we'll use a simpler approach: estimate pose using geometric relationships
            return this.estimatePoseFromLandmarks(imagePoints, modelPoints);
        } catch (e) {
            return null;
        }
    }
    
    /**
     * REMOVED: Pose estimation - client only uses ellipse and statistics
     */
    _removed_estimatePoseFromLandmarks(imagePoints, modelPoints) {
        try {
            // Use geometric relationships to estimate rotation and translation
            // This is a simplified approach that works well for face tracking
            
            // Estimate scale from distances
            let totalImageDist = 0;
            let totalModelDist = 0;
            for (let i = 0; i < imagePoints.length - 1; i++) {
                const dxImg = imagePoints[i+1][0] - imagePoints[i][0];
                const dyImg = imagePoints[i+1][1] - imagePoints[i][1];
                totalImageDist += Math.sqrt(dxImg * dxImg + dyImg * dyImg);
                
                const dxMod = modelPoints[i+1][0] - modelPoints[i][0];
                const dyMod = modelPoints[i+1][1] - modelPoints[i][1];
                const dzMod = modelPoints[i+1][2] - modelPoints[i][2];
                totalModelDist += Math.sqrt(dxMod * dxMod + dyMod * dyMod + dzMod * dzMod);
            }
            
            const scale = totalModelDist > 0 ? totalImageDist / totalModelDist : 1.0;
            
            // Estimate translation (face center)
            const centerImage = [0, 0];
            const centerModel = [0, 0, 0];
            for (let i = 0; i < imagePoints.length; i++) {
                centerImage[0] += imagePoints[i][0];
                centerImage[1] += imagePoints[i][1];
                centerModel[0] += modelPoints[i][0];
                centerModel[1] += modelPoints[i][1];
                centerModel[2] += modelPoints[i][2];
            }
            centerImage[0] /= imagePoints.length;
            centerImage[1] /= imagePoints.length;
            centerModel[0] /= modelPoints.length;
            centerModel[1] /= modelPoints.length;
            centerModel[2] /= modelPoints.length;
            
            // Estimate depth from scale
            const fx = this.cameraMatrix[0][0];
            const tz = (fx * scale) || 50.0; // Default depth
            
            // Simple rotation estimate (identity for now, can be improved)
            const rotMat = [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1]
            ];
            
            const tvec = [
                (centerImage[0] - this.cameraMatrix[0][2]) * tz / fx,
                (centerImage[1] - this.cameraMatrix[1][2]) * tz / fy,
                tz
            ];
            
            return { rotMat, tvec, scale };
        } catch (e) {
            return null;
        }
    }
    
    /**
     * REMOVED: Complex ellipse estimation - client uses simple iris position only
     */
    _removed_estimateGazeWithEllipse(landmarks, eyeIndices, distance = 50.0) {
        if (!landmarks || landmarks.length < 478) {
            return { angleX: 0, angleY: 0 };
        }
        
        try {
            // Get eye corner landmarks
            const eyeInner = landmarks[eyeIndices.in];
            const eyeOuter = landmarks[eyeIndices.out];
            const eyeTop = landmarks[eyeIndices.top];
            const eyeBot = landmarks[eyeIndices.bot];
            const iris = landmarks[eyeIndices.iris];
            
            if (!eyeInner || !eyeOuter || !eyeTop || !eyeBot || !iris) {
                return { angleX: 0, angleY: 0 };
            }
            
            // Convert to pixel coordinates
            const innerX = eyeInner.x * this.frameWidth;
            const innerY = eyeInner.y * this.frameHeight;
            const outerX = eyeOuter.x * this.frameWidth;
            const outerY = eyeOuter.y * this.frameHeight;
            const topX = eyeTop.x * this.frameWidth;
            const topY = eyeTop.y * this.frameHeight;
            const botX = eyeBot.x * this.frameWidth;
            const botY = eyeBot.y * this.frameHeight;
            const irisX = iris.x * this.frameWidth;
            const irisY = iris.y * this.frameHeight;
            
            // Calculate eye center (matches server: average of all 4 corners)
            const eyeCenterX = (innerX + outerX + topX + botX) * 0.25;
            const eyeCenterY = (innerY + outerY + topY + botY) * 0.25;
            
            // Calculate horizontal and vertical axes (normalized)
            const hAxisX = outerX - innerX;
            const hAxisY = outerY - innerY;
            const hLen = Math.sqrt(hAxisX * hAxisX + hAxisY * hAxisY);
            const hAxisNormX = hLen > 1e-6 ? hAxisX / hLen : 1;
            const hAxisNormY = hLen > 1e-6 ? hAxisY / hLen : 0;
            
            const vAxisX = botX - topX;
            const vAxisY = botY - topY;
            const vLen = Math.sqrt(vAxisX * vAxisX + vAxisY * vAxisY);
            const vAxisNormX = vLen > 1e-6 ? vAxisX / vLen : 0;
            const vAxisNormY = vLen > 1e-6 ? vAxisY / vLen : 1;
            
            // Calculate iris offset from center
            const deltaX = irisX - eyeCenterX;
            const deltaY = irisY - eyeCenterY;
            
            // Project onto eye axes (matches server implementation)
            const deltaX_proj = deltaX * hAxisNormX + deltaY * hAxisNormY; // Horizontal component
            const deltaY_proj = deltaX * vAxisNormX + deltaY * vAxisNormY; // Vertical component
            
            // Depth scaling
            const referenceDistance = 50.0;
            const depthScale = referenceDistance / Math.max(distance, 20.0);
            
            // Apply calibrated ellipse parameters
            const ellipseA = this.calibratedEllipseA * depthScale;
            const ellipseB = this.calibratedEllipseB * depthScale;
            
            // Normalize to ellipse space
            const normalizedX = Math.abs(ellipseA) > 1e-6 ? deltaX_proj / ellipseA : 0.0;
            const normalizedY = Math.abs(ellipseB) > 1e-6 ? deltaY_proj / ellipseB : 0.0;
            
            // Calculate distance in ellipse space
            const ellipseDistance = Math.sqrt(normalizedX * normalizedX + normalizedY * normalizedY);
            
            // Clamp for stability
            if (ellipseDistance > 2.5) {
                const scale = 2.5 / ellipseDistance;
                normalizedX *= scale;
                normalizedY *= scale;
            }
            
            // Convert to angles using calibrated sensitivity
            const angleX = normalizedX * this.calibratedDEG_X;
            const angleY = normalizedY * this.calibratedDEG_Y;
            
            return { angleX, angleY };
        } catch (e) {
            return { angleX: 0, angleY: 0 };
        }
    }
    
    /**
     * REMOVED: PNP projection - client only uses ellipse and statistics
     */
    _removed_projectGazeToScreen(angleX, angleY, rotMat, tvec, isLeft, distance) {
        try {
            // Eye position in face coordinates (cm) - same as server
            const ex = isLeft ? -3.0 : 3.0;
            const ey = 2.9;
            const ez = -2.7;
            
            // Transform eye to camera coordinates
            const eyeCamX = ex * rotMat[0][0] + ey * rotMat[0][1] + ez * rotMat[0][2] + tvec[0];
            const eyeCamY = ex * rotMat[1][0] + ey * rotMat[1][1] + ez * rotMat[1][2] + tvec[1];
            const eyeCamZ = ex * rotMat[2][0] + ey * rotMat[2][1] + ez * rotMat[2][2] + tvec[2];
            
            // Convert angles to radians
            const pax = angleX * this.DEG_RAD;
            const pay = angleY * this.DEG_RAD;
            
            // Gaze direction in camera space (matches server)
            // Angles are relative to head orientation, need to transform by head rotation
            const cosX = Math.cos(pax);
            const sinX = Math.sin(pax);
            const cosY = Math.cos(pay);
            const sinY = Math.sin(pay);
            
            // Local gaze direction (in head coordinate system)
            const gx_local = cosY * sinX;
            const gy_local = -sinY;
            const gz_local = -cosY * cosX;
            
            // Transform to camera space using head rotation matrix
            const gx = gx_local * rotMat[0][0] + gy_local * rotMat[0][1] + gz_local * rotMat[0][2];
            const gy = gx_local * rotMat[1][0] + gy_local * rotMat[1][1] + gz_local * rotMat[1][2];
            const gz = gx_local * rotMat[2][0] + gy_local * rotMat[2][1] + gz_local * rotMat[2][2];
            
            // Calculate intersection with screen plane
            // Screen is at distance 'distance' from camera
            const t = (distance - eyeCamZ) / gz;
            const screenX = eyeCamX + gx * t;
            const screenY = eyeCamY + gy * t;
            
            // Project to screen coordinates (matches server implementation)
            const fx = this.cameraMatrix[0][0];
            const fy = this.cameraMatrix[1][1];
            const u = (screenX * fx / distance) + this.cameraMatrix[0][2];
            const v = (screenY * fy / distance) + this.cameraMatrix[1][2];
            
            // Scale to screen dimensions
            const screenU = (u / this.frameWidth) * this.screenWidth;
            const screenV = (v / this.frameHeight) * this.screenHeight;
            
            return { x: screenU, y: screenV };
        } catch (e) {
            return { x: this.screenWidth / 2, y: this.screenHeight / 2 };
        }
    }
    
    /**
     * REMOVED: Complex client gaze estimation - client only uses ellipse and statistics
     */
    _removed_estimateClientGaze(landmarks) {
        if (!landmarks || landmarks.length < 478) {
            return { x: this.screenWidth / 2, y: this.screenHeight / 2 };
        }
        
        try {
            // Estimate PNP head pose (same as server)
            const imagePoints = this.HEAD_INDICES.map(idx => [
                landmarks[idx].x * this.frameWidth,
                landmarks[idx].y * this.frameHeight
            ]);
            
            const pnpResult = this.solvePNP(imagePoints, this.modelPoints);
            if (!pnpResult) {
                // Fallback to simple iris-based estimation
                return this.estimateClientGazeSimple(landmarks);
            }
            
            const { rotMat, tvec } = pnpResult;
            
            // Calculate client PNP gaze angles (similar to server's calculate_pnp_gaze)
            const leftEyeIndices = { inner: 133, outer: 33, iris: 468 };
            const rightEyeIndices = { inner: 362, outer: 263, iris: 473 };
            
            // Estimate gaze angles from head pose and iris position
            const leftGaze = this.estimateEyeGazeFromPnp(landmarks, leftEyeIndices, rotMat, tvec, true);
            const rightGaze = this.estimateEyeGazeFromPnp(landmarks, rightEyeIndices, rotMat, tvec, false);
            
            // Average both eyes
            const avgAngleX = (leftGaze.angleX + rightGaze.angleX) / 2.0;
            const avgAngleY = (leftGaze.angleY + rightGaze.angleY) / 2.0;
            
            // Project to screen using PNP (similar to server's project_gaze)
            const leftScreen = this.projectGazeToScreen(avgAngleX, avgAngleY, rotMat, tvec, true, this.distance || 50.0);
            const rightScreen = this.projectGazeToScreen(avgAngleX, avgAngleY, rotMat, tvec, false, this.distance || 50.0);
            
            const clientPnpScreen = {
                x: (leftScreen.x + rightScreen.x) / 2.0,
                y: (leftScreen.y + rightScreen.y) / 2.0
            };
            
            // Apply server PNP offset if available
            // Client PNP is an offset of server PNP
            if (this.serverPnpScreen && this.serverPnpOffset) {
                // Calculate offset from server PNP
                const offsetX = this.serverPnpScreen.x - clientPnpScreen.x;
                const offsetY = this.serverPnpScreen.y - clientPnpScreen.y;
                
                // Apply offset to client PNP (client follows server with offset)
                clientPnpScreen.x += offsetX;
                clientPnpScreen.y += offsetY;
            }
            
            return {
                x: Math.max(0, Math.min(this.screenWidth - 1, clientPnpScreen.x)),
                y: Math.max(0, Math.min(this.screenHeight - 1, clientPnpScreen.y))
            };
        } catch (e) {
            // Fallback to simple estimation
            return this.estimateClientGazeSimple(landmarks);
        }
    }
    
    /**
     * Simple ellipse-based gaze estimation using iris position relative to eye corners
     * This is the only gaze estimation method on the client - simple and statistical
     */
    estimateGazeFromIris(landmarks) {
        const leftEyeInner = landmarks[133];
        const leftEyeOuter = landmarks[33];
        const rightEyeInner = landmarks[362];
        const rightEyeOuter = landmarks[263];
        const leftIris = landmarks[468];
        const rightIris = landmarks[473];
        
        const leftEyeWidth = Math.abs(leftEyeOuter.x - leftEyeInner.x);
        const leftIrisOffsetX = leftEyeWidth > 0.001 ? 
            (leftIris.x - leftEyeInner.x) / leftEyeWidth : 0.5;
        const leftIrisOffsetY = leftIris.y - ((leftEyeInner.y + leftEyeOuter.y) / 2);
        
        const rightEyeWidth = Math.abs(rightEyeInner.x - rightEyeOuter.x);
        const rightIrisOffsetX = rightEyeWidth > 0.001 ?
            (rightIris.x - rightEyeOuter.x) / rightEyeWidth : 0.5;
        const rightIrisOffsetY = rightIris.y - ((rightEyeInner.y + rightEyeOuter.y) / 2);
        
        const avgIrisOffsetX = (leftIrisOffsetX + (1.0 - rightIrisOffsetX)) / 2.0;
        const avgIrisOffsetY = (leftIrisOffsetY + rightIrisOffsetY) / 2.0;
        
        const rawX = avgIrisOffsetX * this.screenWidth;
        const rawY = (0.5 + avgIrisOffsetY * 2.0) * this.screenHeight;
        
        if (this.isCalibrated) {
            const calibratedX = (rawX - this.calibrationOffsetX) * this.calibrationScaleX;
            const calibratedY = (rawY - this.calibrationOffsetY) * this.calibrationScaleY;
            return {
                x: Math.max(0, Math.min(this.screenWidth - 1, calibratedX)),
                y: Math.max(0, Math.min(this.screenHeight - 1, calibratedY))
            };
        }
        
        return { x: rawX, y: rawY };
    }
    
    /**
     * REMOVED: PNP-based eye gaze estimation - client only uses ellipse and statistics
     */
    _removed_estimateEyeGazeFromPnp(landmarks, eyeIndices, rotMat, tvec, isLeft) {
        // Extract eye center position
        const eyeCenter = {
            x: landmarks[eyeIndices.inner].x * this.frameWidth,
            y: landmarks[eyeIndices.inner].y * this.frameHeight
        };
        const eyeOuter = {
            x: landmarks[eyeIndices.outer].x * this.frameWidth,
            y: landmarks[eyeIndices.outer].y * this.frameHeight
        };
        
        // Calculate eye direction vector
        const eyeDir = {
            x: eyeOuter.x - eyeCenter.x,
            y: eyeOuter.y - eyeCenter.y
        };
        const eyeDirLen = Math.sqrt(eyeDir.x * eyeDir.x + eyeDir.y * eyeDir.y);
        if (eyeDirLen > 1e-6) {
            eyeDir.x /= eyeDirLen;
            eyeDir.y /= eyeDirLen;
        }
        
        // Extract yaw and pitch from rotation matrix
        const R = rotMat;
        const sy = Math.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0]);
        
        let yaw = 0, pitch = 0;
        if (sy > 1e-6) {
            yaw = Math.atan2(R[1][0], R[0][0]);
            pitch = Math.atan2(-R[2][0], sy);
        }
        
        // Convert to gaze angles (degrees)
        const baseSensitivityX = 120.0;
        const baseSensitivityY = 180.0;
        let angleX = (yaw * 180.0 / Math.PI) * baseSensitivityX / 90.0;
        let angleY = (pitch * 180.0 / Math.PI) * baseSensitivityY / 90.0;
        
        // Add iris offset for fine gaze adjustment
        if (eyeIndices.iris !== undefined) {
            const irisPos = {
                x: landmarks[eyeIndices.iris].x * this.frameWidth,
                y: landmarks[eyeIndices.iris].y * this.frameHeight
            };
            const irisOffset = {
                x: irisPos.x - eyeCenter.x,
                y: irisPos.y - eyeCenter.y
            };
            
            const eyePerp = { x: -eyeDir.y, y: eyeDir.x };
            const irisOffsetX = irisOffset.x * eyeDir.x + irisOffset.y * eyeDir.y;
            const irisOffsetY = irisOffset.x * eyePerp.x + irisOffset.y * eyePerp.y;
            
            angleX += irisOffsetX * 15.0 / 100.0;
            angleY += irisOffsetY * 25.0 / 100.0;
        }
        
        // Normalize PNP angles to prevent wild movements
        // Calculate angle magnitude and normalize based on expected range
        const angleMagnitude = Math.sqrt(angleX * angleX + angleY * angleY);
        
        // Expected magnitude based on head pose angles (yaw, pitch)
        const expectedMagnitude = Math.sqrt(
            Math.pow((Math.abs(yaw) * 180.0 / Math.PI) * baseSensitivityX / 90.0, 2) +
            Math.pow((Math.abs(pitch) * 180.0 / Math.PI) * baseSensitivityY / 90.0, 2)
        );
        
        // Apply normalization: clamp to maximum expected range
        const maxAllowedRatio = 2.5; // Allow up to 2.5x expected for edge sensitivity
        if (angleMagnitude > 1e-6 && expectedMagnitude > 1e-6) {
            if (angleMagnitude > expectedMagnitude * maxAllowedRatio) {
                // Normalize to prevent excessive wild movements
                const normalization = expectedMagnitude * maxAllowedRatio / angleMagnitude;
                angleX *= normalization;
                angleY *= normalization;
            }
        }
        
        // Apply damping to prevent overshoot and wild movements
        const movementMagnitude = Math.sqrt(angleX * angleX + angleY * angleY);
        if (movementMagnitude > 8.0) {
            // Apply progressive damping: larger movements get more damping
            const dampingFactor = 1.0 - Math.min((movementMagnitude - 8.0) / 15.0, 0.35); // Up to 35% damping
            angleX *= dampingFactor;
            angleY *= dampingFactor;
        }
        
        return { angleX, angleY };
    }
    
    /**
     * REMOVED: Complex calibration - client only uses simple ellipse and statistics
     */
    _removed_calibrateWithServerData(serverX, serverY) {
        // Removed - client only uses ellipse and statistics
    }
    
    /**
     * REMOVED: Client gaze estimate - client only uses ellipse and statistics
     */
    _removed_getClientGazeEstimate() {
        return null;
    }
    
    /**
     * Calculate pupil center from eye landmarks
     */
    calculatePupilCenter(eyeIndices, irisIndex, frameWidth, frameHeight) {
        if (!this.landmarks || this.landmarks.length === 0) {
            return null;
        }
        
        try {
            // Get iris center (most accurate pupil position)
            if (irisIndex < this.landmarks.length && this.landmarks[irisIndex]) {
                const iris = this.landmarks[irisIndex];
                return {
                    x: iris.x * frameWidth,
                    y: iris.y * frameHeight
                };
            }
            
            // Fallback: calculate eye center from eye contour
            let sumX = 0, sumY = 0, count = 0;
            for (const idx of eyeIndices) {
                if (idx < this.landmarks.length && this.landmarks[idx]) {
                    const landmark = this.landmarks[idx];
                    sumX += landmark.x * frameWidth;
                    sumY += landmark.y * frameHeight;
                    count++;
                }
            }
            
            if (count > 0) {
                return {
                    x: sumX / count,
                    y: sumY / count
                };
            }
        } catch (e) {
            console.warn('Pupil calculation error:', e);
        }
        
        return null;
    }
    
    /**
     * Estimate brightness/lighting conditions and detect light source direction from landmarks
     * Uses landmark depth variance and visibility as a proxy for lighting quality
     * Also detects directional bias (which side is brighter) to compensate for asymmetric lighting
     * Returns {brightness: 0-1, direction: {x: -1 to 1, y: -1 to 1}} where direction indicates light source position
     */
    estimateBrightnessAndDirection(landmarks) {
        if (!landmarks || landmarks.length < 478) {
            return { brightness: 0.5, direction: { x: 0, y: 0 } }; // Default medium brightness, no direction
        }
        
        try {
            // Use eye landmark depths to estimate lighting
            // In bright light, landmarks are more stable (lower variance)
            // In dim light, landmark detection is noisier (higher variance)
            const leftEyeLandmarks = [
                landmarks[33], landmarks[133], // Left eye corners
                landmarks[468]  // Left iris
            ].filter(lm => lm !== undefined && lm.z !== undefined);
            
            const rightEyeLandmarks = [
                landmarks[263], landmarks[362], // Right eye corners
                landmarks[473]  // Right iris
            ].filter(lm => lm !== undefined && lm.z !== undefined);
            
            const topLandmarks = [
                landmarks[10], landmarks[151]  // Forehead points
            ].filter(lm => lm !== undefined && lm.z !== undefined);
            
            const bottomLandmarks = [
                landmarks[18], landmarks[200]  // Chin points
            ].filter(lm => lm !== undefined && lm.z !== undefined);
            
            if (leftEyeLandmarks.length < 2 || rightEyeLandmarks.length < 2) {
                return { brightness: 0.5, direction: { x: 0, y: 0 } };
            }
            
            // Calculate depth variance for each region
            const leftDepths = leftEyeLandmarks.map(lm => Math.abs(lm.z || 0));
            const rightDepths = rightEyeLandmarks.map(lm => Math.abs(lm.z || 0));
            const topDepths = topLandmarks.length > 0 ? topLandmarks.map(lm => Math.abs(lm.z || 0)) : [];
            const bottomDepths = bottomLandmarks.length > 0 ? bottomLandmarks.map(lm => Math.abs(lm.z || 0)) : [];
            
            // Overall brightness estimation from all eye landmarks
            const allEyeDepths = [...leftDepths, ...rightDepths];
            const avgDepth = allEyeDepths.reduce((sum, d) => sum + d, 0) / allEyeDepths.length;
            const depthVariance = allEyeDepths.reduce((sum, d) => sum + Math.pow(d - avgDepth, 2), 0) / allEyeDepths.length;
            
            // Convert variance to brightness estimate (inverse relationship)
            const normalizedVariance = Math.min(depthVariance / 0.01, 1.0);
            const brightness = 1.0 - normalizedVariance * 0.5; // 0.5 to 1.0 range
            const clampedBrightness = Math.max(0.3, Math.min(1.0, brightness));
            
            // Detect light source direction by comparing landmark stability between regions
            // Lower variance = brighter/more stable = light source from that direction
            const leftAvg = leftDepths.reduce((sum, d) => sum + d, 0) / leftDepths.length;
            const rightAvg = rightDepths.reduce((sum, d) => sum + d, 0) / rightDepths.length;
            const leftVariance = leftDepths.reduce((sum, d) => sum + Math.pow(d - leftAvg, 2), 0) / leftDepths.length;
            const rightVariance = rightDepths.reduce((sum, d) => sum + Math.pow(d - rightAvg, 2), 0) / rightDepths.length;
            
            // Horizontal direction: negative x = light from left, positive x = light from right
            // Lower variance means more stable = brighter side
            let directionX = 0;
            if (leftVariance > 0 && rightVariance > 0) {
                // Normalize variance difference to [-1, 1]
                const varianceDiff = (rightVariance - leftVariance) / Math.max(leftVariance, rightVariance);
                directionX = varianceDiff; // Negative = left brighter, positive = right brighter
            }
            
            // Vertical direction: negative y = light from top, positive y = light from bottom
            let directionY = 0;
            if (topDepths.length > 0 && bottomDepths.length > 0) {
                const topAvg = topDepths.reduce((sum, d) => sum + d, 0) / topDepths.length;
                const bottomAvg = bottomDepths.reduce((sum, d) => sum + d, 0) / bottomDepths.length;
                const topVariance = topDepths.reduce((sum, d) => sum + Math.pow(d - topAvg, 2), 0) / topDepths.length;
                const bottomVariance = bottomDepths.reduce((sum, d) => sum + Math.pow(d - bottomAvg, 2), 0) / bottomDepths.length;
                
                if (topVariance > 0 && bottomVariance > 0) {
                    const varianceDiff = (bottomVariance - topVariance) / Math.max(topVariance, bottomVariance);
                    directionY = varianceDiff; // Negative = top brighter, positive = bottom brighter
                }
            }
            
            // Clamp direction to [-1, 1]
            directionX = Math.max(-1, Math.min(1, directionX));
            directionY = Math.max(-1, Math.min(1, directionY));
            
            return {
                brightness: clampedBrightness,
                direction: { x: directionX, y: directionY }
            };
        } catch (e) {
            return { brightness: 0.5, direction: { x: 0, y: 0 } };
        }
    }
    
    /**
     * Apply lighting compensation to prevent bias from bright light sources
     * Compensates for both overall brightness and directional light source bias
     * A lamp in a dark room shouldn't mess up gaze tracking
     */
    applyLightingCompensation(value, brightness, lightDirection = { x: 0, y: 0 }, isX = true) {
        // Base compensation for overall brightness
        let compensation = 1.0;
        
        if (brightness < 0.35) {
            // Very low light: moderate reduction but maintain responsiveness
            compensation = 0.85 + brightness * 0.15; // 0.85 to 0.90 range
        } else if (brightness > 0.7) {
            // Bright light sources (glare): reduce sensitivity more aggressively to prevent bias
            // Exceptional brightness (like a lamp in dark room) needs very strong compensation
            const reductionFactor = 0.3 + (1.0 - brightness) * 0.3; // 0.3 to 0.6 range (was 0.4-0.8)
            compensation = reductionFactor;
            
            // Apply additional reduction for exceptional brightness (> 0.85)
            if (brightness > 0.85) {
                compensation *= 0.6; // Additional 40% reduction for very bright light (was 0.7 = 30%)
            }
            
            // Apply even more reduction for extreme brightness (> 0.9)
            if (brightness > 0.9) {
                compensation *= 0.7; // Additional 30% reduction for extreme brightness
            }
        } else if (brightness > 0.65) {
            // Moderately bright: more reduction to prevent bias
            compensation = 0.75 + (1.0 - brightness) / 0.35 * 0.2; // 0.75 to 0.95 range (was 0.85-1.0)
        }
        
        // Apply directional compensation: mitigate bias from asymmetric lighting
        // If light is coming from one side, it can cause systematic bias in gaze estimation
        if (brightness > 0.6) { // Only apply directional compensation in bright conditions
            let directionalCompensation = 1.0;
            
            if (isX) {
                // Horizontal compensation: if light from left (negative directionX), reduce left-side sensitivity
                // If light from right (positive directionX), reduce right-side sensitivity
                // The compensation should counteract the bias caused by asymmetric lighting
                const directionStrength = Math.abs(lightDirection.x);
                if (directionStrength > 0.3) { // Significant directional bias
                    // Reduce sensitivity in the direction of the light source to prevent bias
                    directionalCompensation = 1.0 - directionStrength * 0.3; // Up to 30% reduction
                }
            } else {
                // Vertical compensation: if light from top (negative directionY), reduce top-side sensitivity
                // If light from bottom (positive directionY), reduce bottom-side sensitivity
                const directionStrength = Math.abs(lightDirection.y);
                if (directionStrength > 0.3) { // Significant directional bias
                    directionalCompensation = 1.0 - directionStrength * 0.3; // Up to 30% reduction
                }
            }
            
            compensation *= directionalCompensation;
        }
        
        return value * compensation;
    }
    
    /**
     * Calculate head pose from landmarks for normalization
     * Returns approximate head rotation angles (pitch, yaw, roll)
     */
    calculateHeadPose(landmarks) {
        if (!landmarks || landmarks.length < 478) {
            return { pitch: 0, yaw: 0, roll: 0 };
        }
        
        try {
            // Use key facial landmarks to estimate head pose
            // Forehead, chin, nose, and eye corners
            const noseTip = landmarks[1] || { x: 0.5, y: 0.5, z: 0 };
            const forehead = landmarks[10] || { x: 0.5, y: 0.3, z: 0 };
            const chin = landmarks[18] || { x: 0.5, y: 0.7, z: 0 };
            const leftEye = landmarks[33] || { x: 0.4, y: 0.5, z: 0 };
            const rightEye = landmarks[263] || { x: 0.6, y: 0.5, z: 0 };
            
            // Pitch (vertical rotation - looking up/down)
            // Based on vertical position difference
            const pitch = Math.atan2((chin.y - forehead.y), Math.abs(chin.z - forehead.z) || 0.01);
            
            // Yaw (horizontal rotation - looking left/right)
            // Based on horizontal position difference
            const yaw = Math.atan2((rightEye.x - leftEye.x), Math.abs(rightEye.z - leftEye.z) || 0.01);
            
            // Roll (head tilt)
            // Based on eye vertical alignment
            const roll = Math.atan2((rightEye.y - leftEye.y), (rightEye.x - leftEye.x) || 0.01);
            
            return { pitch, yaw, roll };
        } catch (e) {
            return { pitch: 0, yaw: 0, roll: 0 };
        }
    }
    
    /**
     * Generate corneal vector field for ellipse model correction
     * Returns correction vectors for depth and translation based on position in ellipse
     * Vector field provides stronger corrections at edges where ellipse model struggles
     */
    generateCornealVectorField(normalizedX, normalizedY, corneaDistance) {
        // Corneal vector field: generates corrections that vary by position
        // At center (distance ~0): minimal correction (ellipse works well)
        // At edges (distance ~1+): stronger correction (ellipse needs help)
        
        // Calculate position-dependent correction factors
        // Edge factor: increases from 0 at center to 1 at edge
        const edgeFactor = Math.min(corneaDistance, 1.5) / 1.5;
        
        // Directional factor: stronger correction in diagonal directions (corners)
        const angle = Math.atan2(normalizedY, normalizedX);
        const cornerAngles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
        let minCornerDist = Infinity;
        for (const cornerAngle of cornerAngles) {
            const diff = Math.min(
                Math.abs(angle - cornerAngle),
                2*Math.PI - Math.abs(angle - cornerAngle)
            );
            minCornerDist = Math.min(minCornerDist, diff);
        }
        const cornerFactor = Math.cos(minCornerDist * 2.0); // 1.0 at corner, 0.0 at axis
        
        // Combined correction strength: stronger at edges and corners
        const correctionStrength = edgeFactor * (1.0 + cornerFactor * 0.5); // Up to 1.5x at edge corners
        
        // Depth correction: adjust depth based on position
        // At edges, depth estimation can be less accurate due to perspective
        // Provide correction vector that compensates for edge distortion
        const depthCorrection = 1.0 + correctionStrength * 0.15; // Up to 15% depth correction at edges
        
        // Translation correction: compensate for perspective distortion at edges
        // Translation vector needs adjustment when gaze is at edges
        const translationCorrectionX = normalizedX * correctionStrength * 0.1; // 10% max correction
        const translationCorrectionY = normalizedY * correctionStrength * 0.1;
        
        return {
            depthCorrection: depthCorrection,
            translationCorrectionX: translationCorrectionX,
            translationCorrectionY: translationCorrectionY,
            edgeFactor: edgeFactor,
            cornerFactor: cornerFactor
        };
    }
    
    /**
     * Apply pupil precision correction using statistical projection model
     * Uses position-based sensitivity calculations with geometric transformation:
     *   - Sensitivity scaling based on position and distance
     *   - Surface coordinate normalization
     *   - Projection angle enhancement for edge detection
     * Also generates vector field corrections based on position statistics
     */
    applyPupilPrecision(serverGazeX, serverGazeY, distance = 50.0) {
        if (!this.pupilPrecisionEnabled || !this.landmarks) {
            return { x: serverGazeX, y: serverGazeY };
        }
        
        try {
            // Calculate pupil centers
            const leftPupil = this.calculatePupilCenter(
                this.LEFT_EYE_INDICES,
                this.LEFT_IRIS,
                this.frameWidth,
                this.frameHeight
            );
            const rightPupil = this.calculatePupilCenter(
                this.RIGHT_EYE_INDICES,
                this.RIGHT_IRIS,
                this.frameWidth,
                this.frameHeight
            );
            
            if (!leftPupil || !rightPupil) {
                return { x: serverGazeX, y: serverGazeY };
            }
            
            // Calculate head pose for normalization (accounts for head angle)
            const headPose = this.calculateHeadPose(this.landmarks);
            
            // Estimate brightness/lighting conditions and light source direction for normalization
            const lighting = this.estimateBrightnessAndDirection(this.landmarks);
            const brightness = lighting.brightness;
            const lightDirection = lighting.direction;
            
            // Calculate head position normalization (compensate for where head is in frame)
            const headPositionNormalization = this.calculateHeadPositionNormalization(this.landmarks);
            
            // Calculate viewing angle normalization (compensate for head angle using depth)
            const viewingAngleCompensation = this.calculateViewingAngleCompensation(this.landmarks);
            
            // Apply head position normalization to pupil corrections
            // Head position normalization provides pitch/yaw offsets in degrees
            // Convert to pixel offsets and apply to corrections
            const headPosPitchOffsetDeg = headPositionNormalization.pitch;
            const headPosYawOffsetDeg = headPositionNormalization.yaw;
            
            // Convert degrees to pixel offsets based on screen dimensions
            // Approximate: 1 degree ≈ screen_height/90 pixels vertically, screen_width/90 pixels horizontally
            const pixelsPerDegreeY = this.screenHeight / 90.0;
            const pixelsPerDegreeX = this.screenWidth / 90.0;
            
            // Apply viewing angle compensation (head angle normalization using depth)
            // This compensates for downward bias and head tilt
            const viewingAngleCompensationDeg = viewingAngleCompensation;
            
            // Calculate average pupil position
            let avgPupilX = (leftPupil.x + rightPupil.x) / 2;
            let avgPupilY = (leftPupil.y + rightPupil.y) / 2;
            
            // Normalize pupil position to frame coordinates (0-1)
            const normalizedPupilX = avgPupilX / this.frameWidth;
            const normalizedPupilY = avgPupilY / this.frameHeight;
            
            // Head-angle normalization: compensate for head rotation
            // Rotate pupil position back to neutral head position
            // This ensures pupil tracking works regardless of head angle
            // Clamp head pose angles to reasonable range
            const maxAngle = 0.5; // ~30 degrees
            const pitch = Math.max(-maxAngle, Math.min(maxAngle, headPose.pitch));
            const yaw = Math.max(-maxAngle, Math.min(maxAngle, headPose.yaw));
            const roll = Math.max(-maxAngle, Math.min(maxAngle, headPose.roll));
            
            // Center the coordinates
            let centeredX = normalizedPupilX - 0.5;
            let centeredY = normalizedPupilY - 0.5;
            
            // Apply inverse rotation to normalize to neutral head pose
            // First roll (head tilt), then pitch (up/down), then yaw (left/right)
            const cosRoll = Math.cos(-roll);
            const sinRoll = Math.sin(-roll);
            const cosPitch = Math.cos(-pitch);
            const sinPitch = Math.sin(-pitch);
            const cosYaw = Math.cos(-yaw);
            const sinYaw = Math.sin(-yaw);
            
            // Apply rotations in sequence (inverse of head rotation)
            // Roll rotation
            let x1 = centeredX * cosRoll - centeredY * sinRoll;
            let y1 = centeredX * sinRoll + centeredY * cosRoll;
            
            // Pitch rotation
            let x2 = x1;
            let y2 = y1 * cosPitch;
            
            // Yaw rotation
            const normalizedX = x2 * cosYaw - y2 * sinYaw;
            const normalizedY = x2 * sinYaw + y2 * cosYaw;
            
            // Calculate depth from landmarks
            let pupilDepth = 50.0;
            try {
                const eyeDepthLandmarks = [
                    this.landmarks[33], this.landmarks[133],
                    this.landmarks[263], this.landmarks[362]
                ].filter(lm => lm !== undefined && lm.z !== undefined);
                
                if (eyeDepthLandmarks.length > 0) {
                    const avgZ = eyeDepthLandmarks.reduce((sum, lm) => sum + Math.abs(lm.z || 0), 0) / eyeDepthLandmarks.length;
                    pupilDepth = 40.0 + (avgZ / 0.05) * 40.0;
                    pupilDepth = Math.max(20.0, Math.min(150.0, pupilDepth));
                }
            } catch (e) {
                pupilDepth = distance;
            }
            
            // Statistical projection model for pupil tracking
            // Models surface geometry with position-dependent sensitivity scaling
            // Base surface dimensions (normalized for coordinate transformation)
            const baseCorneaA = 0.12; // Horizontal surface radius (normalized)
            const baseCorneaB = 0.07; // Vertical surface radius (normalized)
            
            // Depth scaling for corneal projection
            const referenceDepth = 50.0;
            const depthScale = referenceDepth / Math.max(pupilDepth, 20.0);
            
            // Corneal surface coordinates (normalized to corneal space)
            const corneaA = baseCorneaA * depthScale;
            const corneaB = baseCorneaB * depthScale;
            
            // Normalize to corneal surface space
            const corneaX = Math.abs(corneaA) > 1e-6 ? normalizedX / corneaA : 0.0;
            const corneaY = Math.abs(corneaB) > 1e-6 ? normalizedY / corneaB : 0.0;
            
            // Corneal distance (distance from center on corneal surface)
            let corneaDistance = Math.sqrt(corneaX * corneaX + corneaY * corneaY);
            
            // Clamp for stability
            if (corneaDistance > 2.5) {
                const scale = 2.5 / corneaDistance;
                corneaDistance = 2.5;
            }
            
            // Projection model components for statistical analysis
            // Weight: sensitivity and projection scale factor
            let sensitivity = 1.0 + Math.min(corneaDistance, 1.0) * 1.5; // Up to 2.5x at edge
            
            // Apply lighting compensation to prevent bias from bright light sources (with directional compensation)
            sensitivity = this.applyLightingCompensation(sensitivity, brightness, lightDirection, true);
            
            const proj_w = depthScale * sensitivity;
            
            // Surface coordinates (already normalized)
            const proj_x = corneaX;
            const proj_y = corneaY;
            
            // Enhancement factor: combines directional and distance-based scaling
            // Uses statistical analysis of angular position relative to corners
            const angle = Math.atan2(corneaY, corneaX);
            const cornerAngles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
            let minCornerDist = Infinity;
            for (const cornerAngle of cornerAngles) {
                const diff = Math.min(
                    Math.abs(angle - cornerAngle),
                    2*Math.PI - Math.abs(angle - cornerAngle)
                );
                minCornerDist = Math.min(minCornerDist, diff);
            }
            const cornerFactor = Math.cos(minCornerDist * 2.0);
            const edgeFactor = Math.min(corneaDistance, 1.0);
            const proj_z = cornerFactor * 0.6 + edgeFactor * 0.4;
            
            // Generate vector field corrections based on position statistics
            const vectorField = this.generateCornealVectorField(corneaX, corneaY, corneaDistance);
            
            // Store vector field corrections for position-dependent adjustments
            this._lastVectorField = vectorField;
            
            // Normalize projection components using vector magnitude
            const projMag = Math.sqrt(proj_w*proj_w + proj_x*proj_x + proj_y*proj_y + proj_z*proj_z);
            if (projMag > 1e-6) {
                const proj_w_norm = proj_w / projMag;
                const proj_x_norm = proj_x / projMag;
                const proj_y_norm = proj_y / projMag;
                const proj_z_norm = proj_z / projMag;
                
                // Apply vector field corrections to projection
                // Use depth correction to adjust projection scale
                const correctedProjW = proj_w_norm * vectorField.depthCorrection;
                
                // Apply translation corrections to compensate for edge distortion
                const correctedProjX = proj_x_norm + vectorField.translationCorrectionX * 0.1;
                const correctedProjY = proj_y_norm + vectorField.translationCorrectionY * 0.1;
                
                // Unwrapping ellipse to rectangle (screen): corners and vertical edges need high sensitivity
                // When unwrapping an ellipse to a rectangular screen, the geometric transformation
                // requires much higher sensitivity at corners and vertical edges to reach screen boundaries
                
                // Calculate unwrapping sensitivity boost
                const angle = Math.atan2(corneaY, corneaX);
                const cornerAngles = [Math.PI/4, 3*Math.PI/4, 5*Math.PI/4, 7*Math.PI/4];
                let minCornerDist = Infinity;
                for (const cornerAngle of cornerAngles) {
                    const diff = Math.min(
                        Math.abs(angle - cornerAngle),
                        2*Math.PI - Math.abs(angle - cornerAngle)
                    );
                    minCornerDist = Math.min(minCornerDist, diff);
                }
                const cornerFactor = Math.cos(minCornerDist * 2.0); // 1.0 at corner, 0.0 at axis
                
                // Corner boost: maximum sensitivity at corners (ellipse corners → screen corners)
                const cornerBoost = cornerFactor * 2.5; // Up to 2.5x at corners
                
                // Vertical edge boost: high sensitivity at top/bottom (ellipse top/bottom → screen top/bottom)
                const verticalEdgeBoost = Math.abs(corneaY) * 2.0; // Up to 2.0x at vertical edges
                
                // Horizontal edge boost: moderate boost at left/right
                const horizontalEdgeBoost = Math.abs(corneaX) * 1.3; // Up to 1.3x at horizontal edges
                
                // Combine unwrapping boosts: prioritize corners and vertical
                const unwrappingBoost = 1.0 + cornerBoost + verticalEdgeBoost + horizontalEdgeBoost * 0.3;
                
                // Edge enhancement based on projection enhancement factor
                const projectionEnhancement = 1.0 + proj_z_norm * 1.3; // Up to 2.3x
                
                // Project surface coordinates to screen space with unwrapping boost
                // Uses statistical sensitivity scaling for pupil corrections
                const baseSensitivity = 600; // Base sensitivity multiplier for corrections
                let pupilCorrectionX = correctedProjX * correctedProjW * projectionEnhancement * unwrappingBoost * corneaA * this.screenWidth * (baseSensitivity / 100);
                let pupilCorrectionY = correctedProjY * correctedProjW * projectionEnhancement * unwrappingBoost * corneaB * this.screenHeight * (baseSensitivity / 100);
                
                // Apply head position normalization: compensate for where head is in frame
                // This ensures neutral gaze maps to screen center regardless of head position
                // Convert degrees to pixel offsets: 1 degree ≈ screen_height/90 pixels vertically
                const pixelsPerDegreeY = this.screenHeight / 90.0;
                const pixelsPerDegreeX = this.screenWidth / 90.0;
                pupilCorrectionY -= headPositionNormalization.pitch * pixelsPerDegreeY * 0.85; // 85% compensation
                pupilCorrectionX -= headPositionNormalization.yaw * pixelsPerDegreeX * 0.85; // 85% compensation
                
                // Apply viewing angle compensation: compensate for head angle using depth
                // When head is tilted up to look at screen, compensate downward
                // Viewing angle compensation is already in degrees
                pupilCorrectionY -= viewingAngleCompensation * pixelsPerDegreeY * 0.85; // 85% compensation
                
                // Apply lighting compensation to pupil corrections (with directional compensation)
                pupilCorrectionX = this.applyLightingCompensation(pupilCorrectionX, brightness, lightDirection, true);
                pupilCorrectionY = this.applyLightingCompensation(pupilCorrectionY, brightness, lightDirection, false);
                
                // Apply damping to prevent pupil overshoot (similar to gaze tracking)
                let finalCorrectionX, finalCorrectionY;
                const pupilMovement = Math.sqrt(pupilCorrectionX * pupilCorrectionX + pupilCorrectionY * pupilCorrectionY);
                const maxPupilMovement = 200; // pixels
                if (pupilMovement > maxPupilMovement) {
                    const dampingFactor = maxPupilMovement / pupilMovement;
                    finalCorrectionX = pupilCorrectionX * dampingFactor;
                    finalCorrectionY = pupilCorrectionY * dampingFactor;
                } else {
                    finalCorrectionX = pupilCorrectionX;
                    finalCorrectionY = pupilCorrectionY;
                }
                
                // Small movement boost (reduced to prevent overshoot)
                if (corneaDistance > 0 && corneaDistance < 0.3) {
                    const smallBoost = 1.0 + (0.3 - corneaDistance) / 0.3 * 0.5; // Reduced from 1.5 to 0.5
                    finalCorrectionX *= smallBoost;
                    finalCorrectionY *= smallBoost;
                }
                
                // Blend with server gaze
                let correctedX = serverGazeX + (finalCorrectionX * this.pupilWeight);
                let correctedY = serverGazeY + (finalCorrectionY * this.pupilWeight);
                
                // Apply pupil-specific bias correction to prevent overshoot accumulation
                // Similar to gaze tracking, but for pupil corrections
                if (this.history.length > 1) {
                    const last = this.history[this.history.length - 1];
                    const prev = this.history[this.history.length - 2];
                    const lastDx = last.x - prev.x;
                    const lastDy = last.y - prev.y;
                    const currentDx = correctedX - last.x;
                    const currentDy = correctedY - last.y;
                    
                    // Detect overshoot: if direction reversed significantly, apply correction
                    if ((lastDx * currentDx < 0 && Math.abs(currentDx) > Math.abs(lastDx) * 0.5) ||
                        (lastDy * currentDy < 0 && Math.abs(currentDy) > Math.abs(lastDy) * 0.5)) {
                        // Overshoot detected: reduce correction
                        const overshootFactor = 0.7; // Reduce by 30%
                        correctedX = last.x + (correctedX - last.x) * overshootFactor;
                        correctedY = last.y + (correctedY - last.y) * overshootFactor;
                    }
                }
                
                // Clamp to screen bounds
                const finalX = Math.max(0, Math.min(this.screenWidth - 1, correctedX));
                const finalY = Math.max(0, Math.min(this.screenHeight - 1, correctedY));
                
                return { x: finalX, y: finalY };
            }
            
            return { x: serverGazeX, y: serverGazeY };
        } catch (e) {
            console.warn('Pupil precision error:', e);
            return { x: serverGazeX, y: serverGazeY };
        }
    }
    
    /**
     * Apply exponential moving average smoothing
     */
    applyEMA(x, y) {
        if (!this.emaInitialized) {
            this.emaX = x;
            this.emaY = y;
            this.emaInitialized = true;
            return { x, y };
        }
        
        this.emaX = this.smoothingAlpha * x + (1 - this.smoothingAlpha) * this.emaX;
        this.emaY = this.smoothingAlpha * y + (1 - this.smoothingAlpha) * this.emaY;
        
        return { x: this.emaX, y: this.emaY };
    }
    
    /**
     * Apply weighted moving average smoothing
     */
    applyWeightedMovingAverage(x, y) {
        // Add to history
        this.history.push({ x, y, timestamp: Date.now() });
        
        // Maintain history size
        if (this.history.length > this.maxHistorySize) {
            this.history.shift();
        }
        
        if (this.history.length < 2) {
            return { x, y };
        }
        
        // Calculate weighted average (more recent = higher weight)
        let sumX = 0, sumY = 0, totalWeight = 0;
        const samples = Math.min(this.history.length, this.smoothingWindow);
        
        for (let i = this.history.length - samples; i < this.history.length; i++) {
            const age = this.history.length - 1 - i;
            const weight = Math.exp(-age * 0.2); // Exponential decay
            
            sumX += weight * this.history[i].x;
            sumY += weight * this.history[i].y;
            totalWeight += weight;
        }
        
        return {
            x: sumX / totalWeight,
            y: sumY / totalWeight
        };
    }
    
    /**
     * Calculate head position normalization using nose tip position
     * Returns pitch and yaw offsets (in degrees) to compensate for head position in frame
     */
    calculateHeadPositionNormalization(landmarks) {
        if (!landmarks || landmarks.length < 478) {
            return { pitch: 0, yaw: 0 };
        }
        
        try {
            // Use nose tip as reference for head center
            const noseTipIdx = 1;
            const noseTip = landmarks[noseTipIdx];
            if (!noseTip) {
                return { pitch: 0, yaw: 0 };
            }
            
            const noseX = noseTip.x; // Normalized X position (0-1, 0 = left)
            const noseY = noseTip.y; // Normalized Y position (0-1, 0 = top)
            
            // Head position normalization: compensate for head position in camera frame
            // This ensures neutral gaze (looking straight) maps to screen center regardless of head position
            
            // Vertical position: frame center is at 0.5
            // If head is above frame center (noseY < 0.5), we need positive pitch offset to look down to center
            // If head is below frame center (noseY > 0.5), we need negative pitch offset to look up to center
            const headPositionOffsetY = (0.5 - noseY); // Range: -0.5 to 0.5 (0.5 when head at top, -0.5 at bottom)
            
            // Convert to angle offset (degrees): frame offset maps to screen offset
            // Increased scale factor for better head position compensation
            const headPositionPitchOffset = headPositionOffsetY * 35.0; // Increased from 25.0 (degrees)
            
            // Horizontal position: frame center is at 0.5
            // If head is left of frame center (noseX < 0.5), we need positive yaw offset to look right to center
            // If head is right of frame center (noseX > 0.5), we need negative yaw offset to look left to center
            const headPositionOffsetX = (0.5 - noseX); // Range: -0.5 to 0.5 (0.5 when head at left, -0.5 at right)
            
            // Convert to angle offset (degrees)
            const headPositionYawOffset = headPositionOffsetX * 30.0; // Increased from 20.0 (degrees)
            
            return {
                pitch: headPositionPitchOffset,
                yaw: headPositionYawOffset
            };
        } catch (e) {
            return { pitch: 0, yaw: 0 };
        }
    }
    
    /**
     * Calculate viewing angle compensation using depth of landmarks
     * Uses forehead vs chin depth to estimate head angle (pitch) and compensate for downward bias
     * Returns compensation angle in degrees
     */
    calculateViewingAngleCompensation(landmarks) {
        if (!landmarks || landmarks.length < 478) {
            return 0.0;
        }
        
        try {
            // Use reliable landmarks from MediaPipe face mesh
            // Forehead: top center of face (landmark 10 is forehead center)
            // Chin: bottom center (landmark 18 is chin center)
            // Nose tip: reference point (landmark 1)
            const foreheadIdx = 10;
            const chinIdx = 18;
            const noseTipIdx = 1;
            
            const forehead = landmarks[foreheadIdx];
            const chin = landmarks[chinIdx];
            const noseTip = landmarks[noseTipIdx];
            
            if (!forehead || !chin || !noseTip) {
                return 0.0;
            }
            
            // MediaPipe z coordinates: negative = closer to camera, positive = farther
            // When face looks up: forehead moves closer (more negative z), chin moves away (more positive z)
            // When face looks down: chin moves closer (more negative z), forehead moves away (more positive z)
            
            const foreheadZ = forehead.z || 0;
            const chinZ = chin.z || 0;
            const noseTipZ = noseTip.z || 0;
            
            // Calculate vertical depth difference (forehead vs chin)
            // Inverted: positive = looking up, negative = looking down
            const verticalDepthDiff = -(foreheadZ - chinZ); // Inverted for correct sign
            
            // Normalize by face depth (using nose tip as reference)
            // This accounts for different distances from camera
            const faceDepth = Math.abs(noseTipZ);
            let normalizedDiff = 0.0;
            
            if (faceDepth > 1e-6) {
                // Normalize depth difference
                normalizedDiff = verticalDepthDiff / faceDepth;
            } else {
                // Fallback: use raw difference with scaling
                normalizedDiff = verticalDepthDiff * 5.0;
            }
            
            // Convert to viewing angle (pitch) in degrees
            // Use atan for proper angle conversion
            // Scale factor tuned for MediaPipe depth range
            // After inversion: positive normalizedDiff = looking up, negative = looking down
            const viewingAngleRad = Math.atan(normalizedDiff * 2.0);
            const viewingAngleDeg = viewingAngleRad * (180.0 / Math.PI);
            
            return viewingAngleDeg;
        } catch (e) {
            return 0.0;
        }
    }
    
    /**
     * Apply simple Kalman filter (1D for each axis)
     */
    applyKalmanFilter(measurementX, measurementY) {
        // Predict
        this.kalmanX.error += this.processNoise;
        this.kalmanY.error += this.processNoise;
        
        // Update
        const gainX = this.kalmanX.error / (this.kalmanX.error + this.measurementNoise);
        const gainY = this.kalmanY.error / (this.kalmanY.error + this.measurementNoise);
        
        this.kalmanX.estimate += gainX * (measurementX - this.kalmanX.estimate);
        this.kalmanY.estimate += gainY * (measurementY - this.kalmanY.estimate);
        
        this.kalmanX.error *= (1 - gainX);
        this.kalmanY.error *= (1 - gainY);
        
        return {
            x: this.kalmanX.estimate,
            y: this.kalmanY.estimate
        };
    }
    
    /**
     * Apply bias correction to prevent overshoot and drift accumulation
     */
    applyBiasCorrection(x, y) {
        // Calculate movement from last position
        if (this.history.length > 0) {
            const last = this.history[this.history.length - 1];
            const dx = x - last.x;
            const dy = y - last.y;
            const movement = Math.sqrt(dx * dx + dy * dy);
            
            // Only accumulate bias for significant movements (prevents micro-drift)
            if (movement > this.biasThreshold) {
                // Detect overshoot: if movement direction reverses, we likely overshot
                if (this.history.length >= 2) {
                    const prev = this.history[this.history.length - 2];
                    const prevDx = last.x - prev.x;
                    const prevDy = last.y - prev.y;
                    
                    // If direction reversed, apply bias correction
                    if ((prevDx * dx < 0 && Math.abs(dx) > Math.abs(prevDx) * 0.5) ||
                        (prevDy * dy < 0 && Math.abs(dy) > Math.abs(prevDy) * 0.5)) {
                        // Overshoot detected: accumulate bias in opposite direction
                        this.biasX += -dx * 0.3; // 30% of overshoot
                        this.biasY += -dy * 0.3;
                    }
                }
            }
        }
        
        // Apply bias correction (decays over time)
        const correctedX = x + this.biasX;
        const correctedY = y + this.biasY;
        
        // Decay bias over time
        this.biasX *= this.biasDecay;
        this.biasY *= this.biasDecay;
        
        // Clamp bias to prevent excessive correction
        const maxBias = 50; // pixels
        this.biasX = Math.max(-maxBias, Math.min(maxBias, this.biasX));
        this.biasY = Math.max(-maxBias, Math.min(maxBias, this.biasY));
        
        return { x: correctedX, y: correctedY };
    }
    
    /**
     * Estimate velocity and acceleration from position history
     * Uses statistical regression to estimate motion parameters
     */
    estimateMotionParameters(currentX, currentY, currentTime) {
        if (this.positionHistory.length < 2) {
            return { velocityX: 0, velocityY: 0, accelerationX: 0, accelerationY: 0 };
        }
        
        // Use recent history for velocity estimation (last 3-5 points)
        const recentPoints = Math.min(5, this.positionHistory.length);
        const recentPositions = this.positionHistory.slice(-recentPoints);
        const recentTimestamps = this.timestampHistory.slice(-recentPoints);
        
        // Calculate time deltas
        const dt = currentTime - (recentTimestamps[0] || currentTime);
        if (dt < 1) {
            // Too short time span, use previous estimates
            return {
                velocityX: this.velocityX,
                velocityY: this.velocityY,
                accelerationX: this.accelerationX,
                accelerationY: this.accelerationY
            };
        }
        
        // Linear regression for velocity estimation
        // v = (sum((x_i - x_0) * (t_i - t_0))) / sum((t_i - t_0)^2)
        let sumXT = 0, sumYT = 0, sumT2 = 0;
        const x0 = recentPositions[0].x;
        const y0 = recentPositions[0].y;
        const t0 = recentTimestamps[0];
        
        for (let i = 1; i < recentPositions.length; i++) {
            const dx = recentPositions[i].x - x0;
            const dy = recentPositions[i].y - y0;
            const dt_local = (recentTimestamps[i] - t0) / 1000.0; // Convert to seconds
            
            if (dt_local > 0.001) { // Avoid division by zero
                sumXT += dx * dt_local;
                sumYT += dy * dt_local;
                sumT2 += dt_local * dt_local;
            }
        }
        
        // Estimate velocities (pixels per second)
        const velocityX = sumT2 > 1e-6 ? sumXT / sumT2 : 0;
        const velocityY = sumT2 > 1e-6 ? sumYT / sumT2 : 0;
        
        // Estimate acceleration using velocity change
        const velocityChangeX = velocityX - this.velocityX;
        const velocityChangeY = velocityY - this.velocityY;
        const accelerationX = dt > 1 ? (velocityChangeX * 1000.0 / dt) : this.accelerationX;
        const accelerationY = dt > 1 ? (velocityChangeY * 1000.0 / dt) : this.accelerationY;
        
        // Smooth acceleration estimate to reduce noise
        const alpha = 0.3;
        this.velocityX = velocityX;
        this.velocityY = velocityY;
        this.accelerationX = alpha * accelerationX + (1 - alpha) * this.accelerationX;
        this.accelerationY = alpha * accelerationY + (1 - alpha) * this.accelerationY;
        
        return { velocityX, velocityY, accelerationX, accelerationY };
    }
    
    /**
     * Predict future position based on motion model
     * Uses kinematic equations: x(t) = x(0) + v*t + 0.5*a*t^2
     */
    predictPosition(currentX, currentY, latencyMs) {
        if (this.positionHistory.length < 2 || latencyMs < 10) {
            return { x: currentX, y: currentY };
        }
        
        const currentTime = Date.now();
        const motion = this.estimateMotionParameters(currentX, currentY, currentTime);
        
        // Convert latency to seconds for kinematic equations
        const t = latencyMs / 1000.0;
        
        // Predict position using kinematic model
        // x_predicted = x_current + v*t + 0.5*a*t^2
        const predictedX = currentX + motion.velocityX * t + 0.5 * motion.accelerationX * t * t;
        const predictedY = currentY + motion.velocityY * t + 0.5 * motion.accelerationY * t * t;
        
        // Apply confidence weighting based on motion consistency
        // If velocity/acceleration are inconsistent, reduce prediction
        const motionMagnitude = Math.sqrt(motion.velocityX * motion.velocityX + motion.velocityY * motion.velocityY);
        const accelMagnitude = Math.sqrt(motion.accelerationX * motion.accelerationX + motion.accelerationY * motion.accelerationY);
        
        // High acceleration or inconsistent motion reduces confidence
        const confidence = Math.max(0.3, Math.min(1.0, 1.0 - (accelMagnitude / 1000.0)));
        
        // Blend prediction with current position based on confidence
        const blendFactor = confidence * Math.min(1.0, latencyMs / 500.0); // More prediction for higher latency
        const blendedX = currentX + (predictedX - currentX) * blendFactor;
        const blendedY = currentY + (predictedY - currentY) * blendFactor;
        
        return { x: blendedX, y: blendedY };
    }
    
    /**
     * Apply adaptive smoothing based on motion characteristics
     * Uses statistical analysis to determine optimal smoothing parameters
     */
    applyAdaptiveSmoothing(x, y, latencyMs) {
        const currentTime = Date.now();
        
        // Update trajectory history
        this.positionHistory.push({ x, y });
        this.timestampHistory.push(currentTime);
        
        // Maintain history size
        if (this.positionHistory.length > this.maxTrajectoryHistory) {
            this.positionHistory.shift();
            this.timestampHistory.shift();
        }
        
        if (this.positionHistory.length < 3) {
            return { x, y };
        }
        
        // Calculate motion statistics
        const recent = this.positionHistory.slice(-5);
        let totalDistance = 0;
        let maxDistance = 0;
        
        for (let i = 1; i < recent.length; i++) {
            const dx = recent[i].x - recent[i-1].x;
            const dy = recent[i].y - recent[i-1].y;
            const distance = Math.sqrt(dx * dx + dy * dy);
            totalDistance += distance;
            maxDistance = Math.max(maxDistance, distance);
        }
        
        const avgDistance = totalDistance / (recent.length - 1);
        const motionVariability = maxDistance > 0 ? avgDistance / maxDistance : 1.0;
        
        // Adaptive smoothing: smooth more for high latency and low variability
        // High latency requires more prediction, low variability allows more smoothing
        const latencyFactor = Math.min(1.0, latencyMs / 1000.0); // 0-1 for 0-1000ms
        const smoothnessFactor = (1.0 - motionVariability) * 0.7 + latencyFactor * 0.3;
        
        // Apply exponential smoothing with adaptive alpha
        const adaptiveAlpha = 0.2 + smoothnessFactor * 0.4; // Range 0.2-0.6
        
        if (!this.emaInitialized) {
            this.emaX = x;
            this.emaY = y;
            this.emaInitialized = true;
            return { x, y };
        }
        
        // Exponential moving average with adaptive alpha
        this.emaX = adaptiveAlpha * x + (1 - adaptiveAlpha) * this.emaX;
        this.emaY = adaptiveAlpha * y + (1 - adaptiveAlpha) * this.emaY;
        
        return { x: this.emaX, y: this.emaY };
    }
    
    /**
     * Main processing function - takes server gaze coordinates and returns processed gaze
     * Uses lightweight client-side gaze tracking calibrated with server data for latency compensation
     * @param {number} serverGazeX - Server gaze X coordinate
     * @param {number} serverGazeY - Server gaze Y coordinate
     * @param {number} latencyMs - Artificial latency in milliseconds
     * @param {Object} serverPnpData - Optional server PNP data for client PNP offset calibration
     */
    process(serverGazeX, serverGazeY, latencyMs = 0, serverPnpData = null) {
        if (serverGazeX === undefined || serverGazeY === undefined) {
            return null;
        }
        
        // Server PNP data not used - client only uses ellipse and statistics
        
        let processed = { x: serverGazeX, y: serverGazeY };
        
        // Step 1: Apply pupil precision correction (simple ellipse-based)
        if (this.pupilPrecisionEnabled) {
            processed = this.applyPupilPrecision(processed.x, processed.y, this.distance);
        }
        
        // Step 2: Apply bias correction to prevent overshoot and drift (statistics)
        processed = this.applyBiasCorrection(processed.x, processed.y);
        
        // Step 3: Apply statistical smoothing (EMA)
        if (this.smoothingEnabled) {
            processed = this.applyEMA(processed.x, processed.y);
        }
        
        // Step 4: Check for reading pattern (statistical detection)
        const isReading = this.checkReading(processed.x, processed.y);
        
        return {
            x: Math.round(processed.x),
            y: Math.round(processed.y),
            isReading: isReading
        };
    }
    
    /**
     * Reset all filters and history
     */
    reset() {
        this.history = [];
        this.emaX = null;
        this.emaY = null;
        this.emaInitialized = false;
        this.biasX = 0;
        this.biasY = 0;
        this.landmarks = null;
    }
    
    /**
     * Update configuration
     */
    updateConfig(options) {
        if (options.smoothingEnabled !== undefined) {
            this.smoothingEnabled = options.smoothingEnabled;
        }
        if (options.smoothingWindow !== undefined) {
            this.smoothingWindow = options.smoothingWindow;
            this.maxHistorySize = Math.max(this.smoothingWindow, 20);
        }
        if (options.smoothingAlpha !== undefined) {
            this.smoothingAlpha = options.smoothingAlpha;
        }
        if (options.pupilPrecisionEnabled !== undefined) {
            this.pupilPrecisionEnabled = options.pupilPrecisionEnabled;
        }
        if (options.pupilWeight !== undefined) {
            this.pupilWeight = options.pupilWeight;
        }
        // Removed: clientGazeEnabled, useKalmanFilter - client only uses ellipse and statistics
        if (options.distance !== undefined) {
            this.distance = options.distance;
        }
    }
}

// Export for use in test.html
if (typeof module !== 'undefined' && module.exports) {
    module.exports = GazePostProcessor;
}

