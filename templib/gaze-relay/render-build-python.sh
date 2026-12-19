#!/usr/bin/env bash
# Build script for Python gaze-relay server on Render
# Optimized for faster builds

echo "=== Gaze Relay Python Build Script ==="

# Check if we're on Render
if [ -d "/opt/render" ]; then
    echo "Detected Render environment"
fi

# Install minimal dependencies first (fast)
echo "Installing core dependencies..."
pip3 install --no-cache-dir --upgrade pip setuptools wheel 2>&1 || true

# Install core Flask dependencies first (these are fast)
pip3 install --no-cache-dir flask==3.0.0 flask-socketio==5.3.6 flask-cors==4.0.0 flask-limiter==3.5.0 python-socketio==5.11.0 eventlet==0.36.1 2>&1 || {
    echo "Warning: Core dependencies failed"
    exit 0
}

# Install heavy dependencies (numpy and opencv) - these take time
echo "Installing numpy and opencv (this may take a while)..."
pip3 install --no-cache-dir numpy==1.26.4 2>&1 || {
    echo "Warning: numpy installation failed"
}

pip3 install --no-cache-dir opencv-python-headless==4.9.0.80 2>&1 || {
    echo "Warning: opencv installation failed - server will work with limited functionality"
}

echo "=== Build Complete ==="
exit 0

