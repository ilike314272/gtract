# Gaze Relay Server - Render Deployment Guide

High-performance gaze tracking relay server with LiveKit integration for monitoring user behavior during question sessions. This guide covers deployment to Render.

## Overview

The Gaze Relay Server is a Node.js application with a C++ addon for real-time gaze tracking. It provides:
- **Gaze Tracking**: Real-time gaze position calculation using optimized C++ addon
- **Event Tracking**: Monitors keystrokes, tab switches, copy/paste events during question mode
- **Video Analysis**: Detects video loops and video off states (outside question mode)
- **LiveKit Integration**: Connects to LiveKit for audio/video feeds
- **Question Mode**: Enhanced monitoring UI with maximized participant view and overlays

## Prerequisites

- Render account (https://render.com)
- LiveKit server instance
- GitHub repository with the gaze-relay code

## Render Deployment Instructions

### 1. Create a New Web Service on Render

1. Go to your Render dashboard: https://dashboard.render.com
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub repository
4. Select the repository containing the `gaze-relay` directory

### 2. Configure Build Settings

In the Render service configuration:

- **Name**: `gaze-relay` (or your preferred name)
- **Environment**: `Node`
- **Region**: Choose closest to your users
- **Branch**: `main` (or your default branch)
- **Root Directory**: `gaze-relay` (if gaze-relay is in a subdirectory)
- **Build Command**: 
  ```bash
  npm install
  ```
  (The build script will automatically run during `npm install` via the `postinstall` hook. The script will attempt to install OpenCV/Eigen dependencies before building. If this fails, the server will continue with a JS fallback.)
  
  **Note**: If the build fails due to missing OpenCV, you may need to:
  1. Ensure the build environment has access to install system packages, OR
  2. Use a Render instance with system packages pre-installed, OR
  3. Allow the server to run with JS fallback (reduced functionality)
  
- **Start Command**: 
  ```bash
  npm start
  ```
- **Plan**: Choose based on your needs (Starter, Standard, or Pro)

### 3. Environment Variables

Add the following environment variables in Render dashboard under **"Environment"**:

#### Required Variables

```bash
# LiveKit Configuration
LIVEKIT_URL=wss://your-livekit-instance.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret

# Server Configuration
PORT=10000
NODE_ENV=production
```

#### Optional Variables

```bash
# C++ Build Configuration (if needed)
CONAN_USER_HOME=/opt/render/.conan
CMAKE_BUILD_TYPE=Release

# Logging
LOG_LEVEL=info
```

### 4. Build Configuration

Render will automatically:
1. Install Node.js dependencies via `npm install`
2. Run the build script (`npm run build`) which:
   - Installs Conan dependencies
   - Builds the C++ addon using node-gyp
   - Compiles the gaze calculator

**Note**: The C++ addon build may take several minutes on Render. Ensure your service plan has sufficient resources.

### 5. Health Check Configuration

Render will use the `/health` endpoint for health checks:

- **Health Check Path**: `/health`
- **Health Check Interval**: 30 seconds (default)

The health endpoint returns:
```json
{
  "status": "ok",
  "timestamp": 1234567890,
  "uptime": 3600
}
```

### 6. Custom Domain (Optional)

1. In Render dashboard, go to your service settings
2. Click **"Custom Domains"**
3. Add your domain (e.g., `api.dalmian.com`)
4. Follow DNS configuration instructions
5. SSL certificate is automatically provisioned by Render

### 7. Environment-Specific Configuration

#### Production Environment

For production deployment at `api.dalmian.com`:

```bash
LIVEKIT_URL=wss://your-livekit-instance.livekit.cloud
LIVEKIT_API_KEY=your_production_api_key
LIVEKIT_API_SECRET=your_production_api_secret
PORT=10000
NODE_ENV=production
```

#### Staging Environment (Optional)

Create a separate Render service for staging:

```bash
LIVEKIT_URL=wss://your-staging-livekit-instance.livekit.cloud
LIVEKIT_API_KEY=your_staging_api_key
LIVEKIT_API_SECRET=your_staging_api_secret
PORT=10000
NODE_ENV=staging
```

## Build Process Details

### Automatic Build Steps

When Render builds your service, it executes:

1. **Dependency Installation**:
   ```bash
   npm install
   ```
   - Installs Node.js packages (socket.io, express, livekit-server-sdk, etc.)
   - Installs node-gyp and build tools
   - Triggers `postinstall` script which runs the build

2. **Build Script Execution** (`render-build.sh`):
   ```bash
   # Installs Conan (if needed)
   pip3 install --user conan
   
   # Installs Conan dependencies
   conan install .. --output-folder=build --build=missing
   ```
   - Downloads OpenCV and Eigen via Conan
   - Falls back to system packages if Conan fails
   - Configures CMake build system

3. **C++ Addon Build**:
   ```bash
   node-gyp rebuild
   ```
   - Compiles `cpp/addon.cpp` and `cpp/gaze_calculator.cpp`
   - Links against OpenCV and Eigen libraries
   - Creates `build/Release/gaze_addon.node`
   - If build fails, server continues with JS fallback

### Build Troubleshooting

If the build fails:

1. **Check Build Logs**: View detailed logs in Render dashboard for specific error messages
2. **System Dependencies**: The build script attempts to install OpenCV/Eigen via system packages if Conan fails
3. **C++ Compiler**: Render provides GCC automatically
4. **Memory Issues**: Upgrade to a larger instance if build runs out of memory (minimum 2GB RAM recommended)
5. **Timeout**: Increase build timeout in Render settings (C++ compilation can take 5-10 minutes)
6. **Conan Issues**: If Conan fails, the build will fall back to system packages (requires `libopencv-dev` and `libeigen3-dev`)

#### Common Build Errors

**Error: "node-gyp rebuild failed"**
- Solution: Check if OpenCV is installed. The build script will try system packages as fallback.

**Error: "opencv2/opencv.hpp: No such file or directory"**
- **Cause**: OpenCV headers are not available when node-gyp tries to compile
- **Solution**: The build script should install OpenCV first. If you see this error, it means:
  1. The `postinstall` script didn't run before compilation, OR
  2. OpenCV installation failed silently
- **Fix**: Ensure `postinstall` runs the build script. Check that `package.json` has the `postinstall` hook configured correctly.

**Error: "Cannot find module 'gaze_addon.node'"**
- Solution: Build failed but server will continue with JS fallback. Check build logs for C++ compilation errors.

**Error: "Conan not found"**
- Solution: The build script installs Conan automatically. If it fails, ensure Python3 and pip are available.

**Error: "OpenCV not found"**
- Solution: The build script tries to install via Conan first, then falls back to system packages. On Render, you may need to:
  - Use a custom Docker image with OpenCV pre-installed, OR
  - Use a Render instance type that allows package installation, OR
  - Allow the server to run with JS fallback (reduced functionality)

## Runtime Configuration

### Port Binding

The server automatically binds to the port provided by Render via the `PORT` environment variable:

```javascript
const PORT = process.env.PORT || 5000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
```

### Socket.IO Configuration

The server is configured for production with:
- CORS enabled for all origins (configure as needed)
- WebSocket and polling transports
- Connection timeout: 60 seconds
- Ping interval: 25 seconds

### Rate Limiting

Built-in rate limiting:
- API endpoints: 1000 requests per hour
- Socket.IO connections: Per-connection rate limits

## Monitoring and Logs

### View Logs

1. Go to your Render service dashboard
2. Click **"Logs"** tab
3. View real-time logs or download log files

### Health Monitoring

The server provides:
- **Health Endpoint**: `GET /health` - Returns server status
- **Stats Endpoint**: `GET /stats` - Returns connection statistics (requires admin token)

### Metrics to Monitor

- Active connections count
- Gaze processing rate
- Error rates
- Memory usage
- CPU usage

## Scaling

### Horizontal Scaling

Render supports automatic scaling:
1. Enable **"Auto-Deploy"** in service settings
2. Configure instance count based on load
3. Load balancer automatically distributes connections

### Vertical Scaling

Upgrade your Render plan for:
- More CPU cores (faster C++ processing)
- More memory (handles more concurrent connections)
- Better performance for gaze calculations

## Security Considerations

### Environment Variables

- Never commit secrets to Git
- Use Render's environment variable management
- Rotate API keys regularly
- Use different keys for staging/production

### CORS Configuration

Update CORS settings in `server.js` for production:

```javascript
const io = new Server(server, {
  cors: {
    origin: ['https://yourdomain.com', 'https://api.dalmian.com'],
    methods: ['GET', 'POST'],
    credentials: true
  }
});
```

### Rate Limiting

Adjust rate limits based on your needs in `server.js`:

```javascript
const limiter = rateLimit({
  windowMs: 60 * 60 * 1000, // 1 hour
  max: 1000 // Adjust based on expected load
});
```

## API Endpoints

### Health Check

```bash
GET /health
```

Returns server health status.

### Statistics (Admin Only)

```bash
GET /stats
Headers:
  X-Admin-Token: <admin_token>
```

Returns connection statistics and server metrics.

## Socket.IO Events

See the main documentation for Socket.IO event specifications. The server handles:

- `join_lobby`: Join meeting lobby
- `process`: Process gaze landmarks
- `track_event`: Send tracking events
- `ask_question`: Start question mode
- `stop_question`: Stop question mode

## Troubleshooting

### Build Failures

1. **Conan not found**: Ensure Conan is installed in build script
2. **OpenCV/Eigen not found**: Check Conan installation paths
3. **node-gyp errors**: Verify Node.js version compatibility

### Runtime Issues

1. **Connection refused**: Check PORT environment variable
2. **C++ addon not loading**: Verify build completed successfully
3. **High memory usage**: Monitor and consider scaling up

### Common Errors

- **"Cannot find module 'addon.node'"**: Build failed or addon not compiled
- **"ECONNREFUSED"**: LiveKit server not accessible
- **"Rate limit exceeded"**: Too many requests, adjust limits

## Support

For issues specific to:
- **Render deployment**: Check Render documentation
- **Build problems**: Review build logs in Render dashboard
- **Runtime errors**: Check application logs

## License

ISC
