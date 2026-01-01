import cv2, os, time, threading, platform, json
from fastapi import FastAPI, UploadFile, File, Query, Form, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import pandas as pd
from fpdf import FPDF
from typing import Optional
from pydantic import BaseModel
import asyncio
from pathlib import Path

# =======================
# Pydantic Models
# =======================
class SpeedLimitRequest(BaseModel):
    limit: int

# =======================
# Alarm Setup
# =======================
if platform.system() == "Windows":
    import winsound
else:
    import os as os_system

def play_alarm():
    if platform.system() == "Windows":
        winsound.Beep(1200, 500)
    else:
        os_system.system("play -nq -t alsa synth 0.5 sine 1200")

# =======================
# App Init
# =======================
app = FastAPI(title="Traffic Speed Detection System")

# CORS setup for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create necessary directories
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global variables
model = YOLO("yolov8n.pt")
LINE_Y1 = 250
LINE_Y2 = 350
REAL_DISTANCE = 10  # meters
SPEED_LIMIT = 30    # km/h

tracker_data = {}
stats = []
current_processing = False

# =======================
# Frame Processing (Core Logic)
# =======================
def process_frame(frame):
    global tracker_data, stats

    h, w = frame.shape[:2]
    results = model.track(frame, persist=True, conf=0.4, verbose=False)

    cv2.line(frame, (0, LINE_Y1), (w, LINE_Y1), (255,0,0), 2)
    cv2.line(frame, (0, LINE_Y2), (w, LINE_Y2), (0,0,255), 2)

    for r in results:
        if r.boxes.id is None:
            continue

        for box, track_id in zip(r.boxes.xyxy, r.boxes.id):
            x1,y1,x2,y2 = map(int, box)
            tid = int(track_id)
            cy = (y1+y2)//2

            if tid not in tracker_data:
                tracker_data[tid] = {
                    "entry": None,
                    "counted": False,
                    "alarm": False,
                    "speed": 0,
                    "color": (0,255,0)
                }

            # Entry line
            if cy > LINE_Y1 and tracker_data[tid]["entry"] is None:
                tracker_data[tid]["entry"] = time.time()

            # Exit line → speed
            if cy > LINE_Y2 and tracker_data[tid]["entry"] and not tracker_data[tid]["counted"]:
                t = time.time() - tracker_data[tid]["entry"]
                if t > 0.2:
                    speed = (REAL_DISTANCE / t) * 3.6
                    tracker_data[tid]["speed"] = round(speed,1)
                    tracker_data[tid]["counted"] = True

                    stats.append({
                        "id": tid,
                        "speed": round(speed,1),
                        "time": time.strftime("%H:%M:%S")
                    })

                    if speed > SPEED_LIMIT:
                        tracker_data[tid]["color"] = (0,0,255)
                        if not tracker_data[tid]["alarm"]:
                            threading.Thread(target=play_alarm).start()
                            tracker_data[tid]["alarm"] = True

            # Draw bounding box
            cv2.rectangle(frame,(x1,y1),(x2,y2),tracker_data[tid]["color"],2)

            label = f"ID:{tid} {tracker_data[tid]['speed']} km/h"
            if tracker_data[tid]["speed"] > SPEED_LIMIT:
                label = f"OVERSPEED {tracker_data[tid]['speed']} km/h"

            cv2.putText(frame,label,(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,
                        tracker_data[tid]["color"],2)

    # =======================
    # Overspeed Corner Panel
    # =======================
    overs = [(tid,d["speed"]) for tid,d in tracker_data.items() if d["speed"]>SPEED_LIMIT]

    cv2.rectangle(frame,(w-300,5),(w-5,140),(0,0,0),-1)
    cv2.putText(frame,f"Overspeed Count: {len(overs)}",(w-290,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)

    if overs:
        avg = round(sum(s for _,s in overs)/len(overs),1)
        cv2.putText(frame,f"Avg Speed: {avg} km/h",(w-290,60),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
        cv2.putText(frame,f"IDs: {[i for i,_ in overs]}",(w-290,90),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),2)

    # =======================
    # General Stats Panel
    # =======================
    cv2.rectangle(frame,(5,5),(350,120),(0,0,0),-1)
    total = len(stats)
    avg_all = round(sum(s["speed"] for s in stats)/total,1) if total else 0
    max_sp = max([s["speed"] for s in stats], default=0)

    texts = [
        f"Total Vehicles: {total}",
        f"Average Speed: {avg_all} km/h",
        f"Max Speed: {max_sp} km/h",
        f"Speed Limit: {SPEED_LIMIT} km/h"
    ]
    for i,t in enumerate(texts):
        cv2.putText(frame,t,(10,30+i*22),
                    cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,255),2)

    return frame

# =======================
# Video Processing Functions
# =======================
def process_video_file(input_path, output_path):
    global current_processing
    try:
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Get total frames for progress
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Use MP4 format for better browser compatibility
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = process_frame(frame)
            out.write(frame)
            frame_count += 1
            
            # Update progress every 10 frames
            if frame_count % 10 == 0:
                progress = int((frame_count / total_frames) * 100) if total_frames > 0 else 0

        cap.release()
        out.release()
        
        # Convert to web-friendly format if needed
        if not output_path.endswith('.mp4'):
            web_path = output_path.replace('.avi', '.mp4')
            os.rename(output_path, web_path)
            return web_path
            
        return output_path
    except Exception as e:
        print(f"Error processing video: {e}")
        return None
    finally:
        current_processing = False

# =======================
# Frontend HTML (Embedded)
# =======================
FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Traffic Speed Detection System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }

        header {
            background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }

        header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }

        .main-content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            padding: 30px;
        }

        @media (max-width: 1024px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            border: 1px solid #e1e5eb;
        }

        .card h2 {
            color: #2c3e50;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #4b6cb7;
        }

        .video-container {
            background: #000;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 20px;
            position: relative;
            min-height: 300px;
        }

        .video-container video {
            width: 100%;
            height: auto;
            max-height: 400px;
            display: block;
        }

        .video-placeholder {
            background: #1a1a1a;
            height: 300px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: #666;
            font-size: 1.2em;
        }

        .video-placeholder i {
            font-size: 3em;
            margin-bottom: 15px;
        }

        .controls {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            margin-top: 20px;
        }

        button {
            padding: 12px 24px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            font-weight: 600;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }

        .btn-primary {
            background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
            color: white;
        }

        .btn-success {
            background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
            color: white;
        }

        .btn-danger {
            background: linear-gradient(90deg, #f46b45 0%, #eea849 100%);
            color: white;
        }

        .btn-warning {
            background: linear-gradient(90deg, #f7971e 0%, #ffd200 100%);
            color: white;
        }

        input[type="file"] {
            padding: 15px;
            border: 2px dashed #4b6cb7;
            border-radius: 10px;
            width: 100%;
            margin-bottom: 15px;
            background: #f8f9fa;
        }

        input[type="number"] {
            padding: 12px;
            border: 2px solid #e1e5eb;
            border-radius: 8px;
            font-size: 16px;
            width: 200px;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 15px;
            margin-top: 20px;
        }

        .stat-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }

        .stat-card h3 {
            font-size: 2em;
            margin-bottom: 5px;
        }

        .stat-card p {
            font-size: 0.9em;
            opacity: 0.9;
        }

        .recent-vehicles {
            margin-top: 25px;
        }

        .vehicle-list {
            max-height: 200px;
            overflow-y: auto;
            margin-top: 10px;
            border: 1px solid #e1e5eb;
            border-radius: 8px;
        }

        .vehicle-item {
            padding: 12px;
            border-bottom: 1px solid #e1e5eb;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .vehicle-item:last-child {
            border-bottom: none;
        }

        .vehicle-item.overspeed {
            background: #ffeaea;
            color: #d63031;
            font-weight: bold;
        }

        .progress-container {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            display: none;
        }

        .progress-bar {
            width: 100%;
            height: 20px;
            background: #e1e5eb;
            border-radius: 10px;
            overflow: hidden;
            margin-top: 10px;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
            transition: width 0.3s ease;
            width: 0%;
        }

        .progress-text {
            text-align: center;
            font-weight: bold;
            margin-top: 10px;
            color: #4b6cb7;
        }

        .loading {
            text-align: center;
            padding: 20px;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #4b6cb7;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .alert {
            padding: 15px;
            border-radius: 10px;
            margin: 15px 0;
        }

        .alert-success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }

        .alert-error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }

        .alert-info {
            background: #d1ecf1;
            color: #0c5460;
            border: 1px solid #bee5eb;
        }

        .icon {
            font-size: 1.2em;
        }

        .footer {
            text-align: center;
            padding: 20px;
            color: #666;
            border-top: 1px solid #e1e5eb;
            margin-top: 30px;
        }

        .system-info {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            margin-top: 10px;
        }

        .system-info p {
            margin: 5px 0;
            display: flex;
            justify-content: space-between;
        }

        .system-info .value {
            font-weight: bold;
            color: #4b6cb7;
        }
    </style>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>
<body>
    <div class="container">
        <header>
            <h1><i class="fas fa-traffic-light"></i> Traffic Speed Detection System</h1>
            <p>Real-time vehicle speed monitoring using AI and Computer Vision</p>
        </header>

        <div class="main-content">
            <!-- Left Column -->
            <div class="left-column">
                <!-- Video Upload Section -->
                <div class="card">
                    <h2><i class="fas fa-upload"></i> Upload Video for Analysis</h2>
                    
                    <div id="uploadAlert" class="alert" style="display: none;"></div>
                    
                    <input type="file" id="videoFile" accept="video/*,.mp4,.avi,.mov,.mkv">
                    
                    <div class="controls">
                        <button id="uploadBtn" class="btn-primary">
                            <i class="fas fa-play-circle"></i> Process Video
                        </button>
                        <button id="downloadBtn" class="btn-success" style="display: none;">
                            <i class="fas fa-download"></i> Download Processed Video
                        </button>
                    </div>

                    <div class="progress-container" id="progressContainer">
                        <div class="progress-bar">
                            <div id="progressFill" class="progress-fill"></div>
                        </div>
                        <div class="progress-text" id="progressText">0% Processing...</div>
                    </div>

                    <div class="video-container">
                        <video id="processedVideo" controls style="display: none;"></video>
                        <div id="videoPlaceholder" class="video-placeholder">
                            <i class="fas fa-film"></i>
                            <p>Processed video will appear here</p>
                        </div>
                    </div>
                </div>

                <!-- Live Stream Section -->
                <div class="card">
                    <h2><i class="fas fa-video"></i> Live Camera Stream</h2>
                    <div class="video-container">
                        <img id="liveStream" src="" alt="Live Stream" style="display: none;">
                        <div id="livePlaceholder" class="video-placeholder">
                            <i class="fas fa-video-slash"></i>
                            <p>Live stream not started</p>
                        </div>
                    </div>
                    
                    <div class="controls">
                        <button id="startWebcamBtn" class="btn-success">
                            <i class="fas fa-camera"></i> Start Webcam
                        </button>
                        <button id="startRTSPBtn" class="btn-primary">
                            <i class="fas fa-satellite-dish"></i> Start RTSP
                        </button>
                        <button id="stopStreamBtn" class="btn-danger">
                            <i class="fas fa-stop"></i> Stop Stream
                        </button>
                    </div>

                    <div style="margin-top: 15px;">
                        <input type="text" id="rtspUrl" 
                               placeholder="rtsp://username:password@ip:port/stream"
                               style="width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px;">
                    </div>
                </div>
            </div>

            <!-- Right Column -->
            <div class="right-column">
                <!-- Speed Control Section -->
                <div class="card">
                    <h2><i class="fas fa-tachometer-alt"></i> Speed Control</h2>
                    <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 20px;">
                        <input type="number" id="speedLimit" value="30" min="10" max="200">
                        <button id="setSpeedLimitBtn" class="btn-primary">
                            <i class="fas fa-save"></i> Set Speed Limit (km/h)
                        </button>
                    </div>
                    
                    <div id="speedAlert" class="alert" style="display: none;"></div>
                </div>

                <!-- Statistics Section -->
                <div class="card">
                    <h2><i class="fas fa-chart-bar"></i> Real-time Statistics</h2>
                    
                    <div class="stats-grid">
                        <div class="stat-card">
                            <h3 id="totalVehicles">0</h3>
                            <p><i class="fas fa-car"></i> Total Vehicles</p>
                        </div>
                        <div class="stat-card">
                            <h3 id="averageSpeed">0</h3>
                            <p><i class="fas fa-tachometer-alt-average"></i> Avg Speed</p>
                        </div>
                        <div class="stat-card">
                            <h3 id="maxSpeed">0</h3>
                            <p><i class="fas fa-bolt"></i> Max Speed</p>
                        </div>
                        <div class="stat-card">
                            <h3 id="overspeedCount">0</h3>
                            <p><i class="fas fa-exclamation-triangle"></i> Overspeed</p>
                        </div>
                    </div>

                    <div class="system-info">
                        <p>Current Speed Limit: <span id="currentLimit" class="value">30 km/h</span></p>
                        <p>System Status: <span id="systemStatus" class="value" style="color: green;">Ready</span></p>
                        <p>Detection Lines: <span class="value">Blue (Entry), Red (Exit)</span></p>
                    </div>

                    <div class="recent-vehicles">
                        <h3><i class="fas fa-history"></i> Recent Vehicles</h3>
                        <div id="vehicleList" class="vehicle-list">
                            <div class="vehicle-item">
                                <span>No vehicles detected yet</span>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Control Panel -->
                <div class="card">
                    <h2><i class="fas fa-cogs"></i> Control Panel</h2>
                    <div class="controls">
                        <button id="clearStatsBtn" class="btn-warning">
                            <i class="fas fa-trash-alt"></i> Clear Statistics
                        </button>
                        <button id="refreshBtn" class="btn-primary">
                            <i class="fas fa-sync-alt"></i> Refresh
                        </button>
                    </div>
                    
                    <div class="system-info">
                        <p><strong>Model:</strong> <span class="value">YOLOv8 Nano</span></p>
                        <p><strong>Confidence:</strong> <span class="value">40%</span></p>
                        <p><strong>Line Distance:</strong> <span class="value">10 meters</span></p>
                    </div>
                </div>
            </div>
        </div>

        <div class="footer">
            <p>Traffic Speed Detection System &copy; 2024 | Powered by YOLOv8 & FastAPI</p>
            <p style="font-size: 0.9em; margin-top: 5px;">Visit: http://localhost:8000</p>
        </div>
    </div>

    <script>
        // API Base URL
        const API_BASE = window.location.origin;

        // DOM Elements
        const videoFileInput = document.getElementById('videoFile');
        const uploadBtn = document.getElementById('uploadBtn');
        const downloadBtn = document.getElementById('downloadBtn');
        const processedVideo = document.getElementById('processedVideo');
        const videoPlaceholder = document.getElementById('videoPlaceholder');
        const progressContainer = document.getElementById('progressContainer');
        const progressFill = document.getElementById('progressFill');
        const progressText = document.getElementById('progressText');
        const uploadAlert = document.getElementById('uploadAlert');
        const speedLimitInput = document.getElementById('speedLimit');
        const setSpeedLimitBtn = document.getElementById('setSpeedLimitBtn');
        const speedAlert = document.getElementById('speedAlert');
        const startWebcamBtn = document.getElementById('startWebcamBtn');
        const startRTSPBtn = document.getElementById('startRTSPBtn');
        const stopStreamBtn = document.getElementById('stopStreamBtn');
        const liveStream = document.getElementById('liveStream');
        const livePlaceholder = document.getElementById('livePlaceholder');
        const rtspUrlInput = document.getElementById('rtspUrl');
        const clearStatsBtn = document.getElementById('clearStatsBtn');
        const refreshBtn = document.getElementById('refreshBtn');

        // Statistics elements
        const totalVehiclesElement = document.getElementById('totalVehicles');
        const averageSpeedElement = document.getElementById('averageSpeed');
        const maxSpeedElement = document.getElementById('maxSpeed');
        const overspeedCountElement = document.getElementById('overspeedCount');
        const currentLimitElement = document.getElementById('currentLimit');
        const vehicleListElement = document.getElementById('vehicleList');
        const systemStatusElement = document.getElementById('systemStatus');

        // Variables
        let liveStreamActive = false;
        let currentVideoUrl = null;
        let processingInterval = null;

        // Show alert function
        function showAlert(element, message, type = 'info') {
            element.textContent = message;
            element.className = `alert alert-${type}`;
            element.style.display = 'block';
            setTimeout(() => {
                element.style.display = 'none';
            }, 5000);
        }

        // Update statistics
        async function updateStatistics() {
            try {
                const response = await fetch(`${API_BASE}/get-stats/`);
                if (!response.ok) throw new Error('Failed to fetch statistics');
                
                const data = await response.json();
                
                totalVehiclesElement.textContent = data.total_vehicles;
                averageSpeedElement.textContent = data.average_speed.toFixed(1);
                maxSpeedElement.textContent = data.max_speed.toFixed(1);
                overspeedCountElement.textContent = data.overspeed_count;
                currentLimitElement.textContent = `${data.speed_limit} km/h`;
                
                // Update recent vehicles list
                vehicleListElement.innerHTML = '';
                if (data.recent_vehicles && data.recent_vehicles.length > 0) {
                    const recent = [...data.recent_vehicles].reverse().slice(0, 5);
                    recent.forEach(vehicle => {
                        const vehicleItem = document.createElement('div');
                        vehicleItem.className = `vehicle-item ${vehicle.speed > data.speed_limit ? 'overspeed' : ''}`;
                        vehicleItem.innerHTML = `
                            <span><i class="fas fa-car"></i> ID: ${vehicle.id}</span>
                            <span>${vehicle.speed} km/h</span>
                            <span>${vehicle.time}</span>
                        `;
                        vehicleListElement.appendChild(vehicleItem);
                    });
                } else {
                    vehicleListElement.innerHTML = '<div class="vehicle-item"><span><i class="fas fa-info-circle"></i> No vehicles detected yet</span></div>';
                }
            } catch (error) {
                console.error('Error updating statistics:', error);
            }
        }

        // Upload and process video
        uploadBtn.addEventListener('click', async () => {
            const file = videoFileInput.files[0];
            if (!file) {
                showAlert(uploadAlert, 'Please select a video file first!', 'error');
                return;
            }

            // Validate file type
            const validTypes = ['video/mp4', 'video/avi', 'video/mov', 'video/mkv', 'video/x-msvideo'];
            if (!validTypes.some(type => file.type.includes(type.replace('video/', '')))) {
                showAlert(uploadAlert, 'Please select a valid video file (MP4, AVI, MOV, MKV)', 'error');
                return;
            }

            const formData = new FormData();
            formData.append('file', file);

            try {
                // Show progress bar
                progressContainer.style.display = 'block';
                progressFill.style.width = '10%';
                progressText.textContent = '10% Starting upload...';
                uploadBtn.disabled = true;
                downloadBtn.style.display = 'none';

                // Hide previous video
                processedVideo.style.display = 'none';
                videoPlaceholder.style.display = 'flex';

                // Step 1: Upload video
                showAlert(uploadAlert, 'Uploading video...', 'info');
                
                const response = await fetch(`${API_BASE}/upload-video/`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    throw new Error(`Upload failed: ${response.statusText}`);
                }

                const result = await response.json();
                
                if (result.success) {
                    showAlert(uploadAlert, 'Video uploaded successfully! Processing started...', 'success');
                    progressFill.style.width = '30%';
                    progressText.textContent = '30% Video uploaded';

                    // Step 2: Simulate processing progress
                    let progress = 30;
                    processingInterval = setInterval(async () => {
                        progress += 5;
                        if (progress > 95) progress = 95;
                        
                        progressFill.style.width = `${progress}%`;
                        progressText.textContent = `${progress}% Processing video...`;

                        // Check if processing is complete
                        try {
                            const statusResponse = await fetch(`${API_BASE}/check-video/${result.filename}`);
                            const statusData = await statusResponse.json();
                            
                            if (statusData.ready) {
                                clearInterval(processingInterval);
                                progressFill.style.width = '100%';
                                progressText.textContent = '100% Processing complete!';
                                
                                setTimeout(() => {
                                    progressContainer.style.display = 'none';
                                    uploadBtn.disabled = false;
                                    downloadBtn.style.display = 'block';
                                    
                                    // Show the processed video
                                    currentVideoUrl = `${API_BASE}/video/${result.filename}`;
                                    processedVideo.src = currentVideoUrl;
                                    processedVideo.style.display = 'block';
                                    videoPlaceholder.style.display = 'none';
                                    
                                    showAlert(uploadAlert, 'Video processing completed successfully!', 'success');
                                    
                                    // Auto-play video
                                    processedVideo.play().catch(e => console.log('Auto-play prevented:', e));
                                }, 1000);
                            }
                        } catch (e) {
                            // Continue progress simulation
                        }
                    }, 1000);

                    // Timeout after 2 minutes
                    setTimeout(() => {
                        if (processingInterval) {
                            clearInterval(processingInterval);
                            showAlert(uploadAlert, 'Processing timeout. Please try again.', 'error');
                            progressContainer.style.display = 'none';
                            uploadBtn.disabled = false;
                        }
                    }, 120000);

                } else {
                    showAlert(uploadAlert, `Error: ${result.error}`, 'error');
                    progressContainer.style.display = 'none';
                    uploadBtn.disabled = false;
                }
            } catch (error) {
                showAlert(uploadAlert, `Upload failed: ${error.message}`, 'error');
                progressContainer.style.display = 'none';
                uploadBtn.disabled = false;
                if (processingInterval) clearInterval(processingInterval);
            }
        });

        // Download processed video
        downloadBtn.addEventListener('click', () => {
            if (currentVideoUrl) {
                window.open(currentVideoUrl, '_blank');
            }
        });

        // Set speed limit
        setSpeedLimitBtn.addEventListener('click', async () => {
            const limit = parseInt(speedLimitInput.value);
            
            if (isNaN(limit) || limit < 10 || limit > 200) {
                showAlert(speedAlert, 'Please enter a valid speed limit between 10 and 200 km/h', 'error');
                return;
            }

            try {
                const response = await fetch(`${API_BASE}/set-speed-limit/`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ limit: limit })
                });

                const result = await response.json();
                showAlert(speedAlert, result.message, 'success');
                updateStatistics();
            } catch (error) {
                showAlert(speedAlert, `Failed to set speed limit: ${error.message}`, 'error');
            }
        });

        // Start webcam stream
        startWebcamBtn.addEventListener('click', () => {
            liveStream.src = `${API_BASE}/live?source=webcam`;
            liveStream.style.display = 'block';
            livePlaceholder.style.display = 'none';
            liveStreamActive = true;
            systemStatusElement.textContent = 'Live (Webcam)';
            systemStatusElement.style.color = 'green';
            showAlert(speedAlert, 'Webcam stream started', 'success');
        });

        // Start RTSP stream
        startRTSPBtn.addEventListener('click', () => {
            const rtspUrl = rtspUrlInput.value.trim();
            if (!rtspUrl) {
                showAlert(speedAlert, 'Please enter an RTSP URL', 'error');
                return;
            }

            liveStream.src = `${API_BASE}/live?source=rtsp&url=${encodeURIComponent(rtspUrl)}`;
            liveStream.style.display = 'block';
            livePlaceholder.style.display = 'none';
            liveStreamActive = true;
            systemStatusElement.textContent = 'Live (RTSP)';
            systemStatusElement.style.color = 'green';
            showAlert(speedAlert, 'RTSP stream started', 'success');
        });

        // Stop stream
        stopStreamBtn.addEventListener('click', () => {
            liveStream.src = '';
            liveStream.style.display = 'none';
            livePlaceholder.style.display = 'flex';
            liveStreamActive = false;
            systemStatusElement.textContent = 'Ready';
            systemStatusElement.style.color = 'green';
            showAlert(speedAlert, 'Stream stopped', 'info');
        });

        // Clear statistics
        clearStatsBtn.addEventListener('click', async () => {
            if (confirm('Are you sure you want to clear all statistics?')) {
                try {
                    const response = await fetch(`${API_BASE}/clear-stats/`);
                    const result = await response.json();
                    
                    if (result.success) {
                        showAlert(uploadAlert, 'Statistics cleared successfully!', 'success');
                        updateStatistics();
                    }
                } catch (error) {
                    showAlert(uploadAlert, `Failed to clear statistics: ${error.message}`, 'error');
                }
            }
        });

        // Refresh page
        refreshBtn.addEventListener('click', () => {
            updateStatistics();
            showAlert(speedAlert, 'Statistics refreshed', 'info');
        });

        // Handle video errors
        liveStream.addEventListener('error', () => {
            showAlert(speedAlert, 'Error loading live stream. Please check your camera or RTSP URL.', 'error');
            liveStream.style.display = 'none';
            livePlaceholder.style.display = 'flex';
            liveStreamActive = false;
            systemStatusElement.textContent = 'Error';
            systemStatusElement.style.color = 'red';
        });

        processedVideo.addEventListener('error', (e) => {
            console.error('Video error:', e);
            showAlert(uploadAlert, 'Error loading processed video. Please try again.', 'error');
            processedVideo.style.display = 'none';
            videoPlaceholder.style.display = 'flex';
        });

        // Initialize statistics update interval
        setInterval(updateStatistics, 2000);
        
        // Initial statistics load
        updateStatistics();

        // Auto-refresh status
        setInterval(() => {
            if (!liveStreamActive && systemStatusElement.textContent !== 'Ready') {
                systemStatusElement.textContent = 'Ready';
                systemStatusElement.style.color = 'green';
            }
        }, 10000);

        // Display connection info
        console.log('Traffic Speed Detection System Frontend Loaded');
        console.log('API Base URL:', API_BASE);
    </script>
</body>
</html>
"""

# =======================
# API Endpoints
# =======================

@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    return HTMLResponse(content=FRONTEND_HTML, status_code=200)

@app.post("/upload-video/")
async def upload_video(file: UploadFile = File(...)):
    try:
        # Clear previous data
        tracker_data.clear()
        stats.clear()

        # Save uploaded file
        timestamp = int(time.time())
        original_name = file.filename
        name_without_ext = os.path.splitext(original_name)[0]
        
        # Save input file
        input_filename = f"{timestamp}_{original_name}"
        input_path = os.path.join(UPLOAD_DIR, input_filename)
        
        # Output file (always MP4 for browser compatibility)
        output_filename = f"processed_{name_without_ext}_{timestamp}.mp4"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # Save uploaded file
        with open(input_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        print(f"Video uploaded: {input_filename}, size: {len(content)} bytes")

        # Process video in background thread
        def process():
            try:
                print(f"Starting video processing: {input_path} -> {output_path}")
                result_path = process_video_file(input_path, output_path)
                if result_path:
                    print(f"Video processing completed: {result_path}")
                else:
                    print(f"Video processing failed")
            except Exception as e:
                print(f"Error in video processing thread: {e}")

        threading.Thread(target=process, daemon=True).start()

        return JSONResponse({
            "success": True,
            "message": "Video uploaded and processing started",
            "filename": output_filename,
            "download_url": f"/download-video/{output_filename}",
            "video_url": f"/video/{output_filename}"
        })
    
    except Exception as e:
        print(f"Upload error: {e}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

@app.get("/download-video/{filename}")
async def download_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="video/mp4", filename=filename)
    return JSONResponse({"error": "File not found"}, status_code=404)

@app.get("/video/{filename}")
async def stream_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        # Try with .mp4 extension if not already
        if not filename.endswith('.mp4'):
            file_path_mp4 = os.path.join(OUTPUT_DIR, f"{filename}.mp4")
            if os.path.exists(file_path_mp4):
                file_path = file_path_mp4
    
    if os.path.exists(file_path):
        # Calculate file size for proper streaming
        file_size = os.path.getsize(file_path)
        
        range_header = Request.headers.get('range', None)
        
        if range_header:
            # Parse range header
            range_header = range_header.strip().lower()
            ranges = range_header.split('=')[-1]
            range_start, range_end = ranges.split('-')
            
            range_start = int(range_start) if range_start else 0
            range_end = int(range_end) if range_end else file_size - 1
            
            if range_end >= file_size:
                range_end = file_size - 1
            
            content_length = range_end - range_start + 1
            
            def file_iterator():
                with open(file_path, 'rb') as f:
                    f.seek(range_start)
                    remaining = content_length
                    while remaining > 0:
                        chunk_size = min(4096, remaining)
                        data = f.read(chunk_size)
                        if not data:
                            break
                        remaining -= len(data)
                        yield data
            
            headers = {
                'Content-Range': f'bytes {range_start}-{range_end}/{file_size}',
                'Accept-Ranges': 'bytes',
                'Content-Length': str(content_length),
                'Content-Type': 'video/mp4',
            }
            
            return StreamingResponse(
                file_iterator(),
                status_code=206,
                headers=headers,
                media_type='video/mp4'
            )
        else:
            # No range header, send entire file
            return FileResponse(
                file_path,
                media_type='video/mp4',
                filename=filename
            )
    
    return JSONResponse({"error": "File not found"}, status_code=404)

@app.get("/check-video/{filename}")
async def check_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path) and not filename.endswith('.mp4'):
        file_path = os.path.join(OUTPUT_DIR, f"{filename}.mp4")
    
    ready = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    return {"ready": ready, "filename": filename}

@app.get("/live")
async def live_stream(
    source: str = Query("webcam", enum=["webcam","rtsp"]),
    url: str = None
):
    def generate():
        cap = None
        try:
            if source == "webcam":
                cap = cv2.VideoCapture(0)  # Webcam
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
            elif source == "rtsp" and url:
                cap = cv2.VideoCapture(url)
            
            if not cap or not cap.isOpened():
                # Send error image
                error_img = cv2.imread("error.jpg") if os.path.exists("error.jpg") else None
                if error_img is None:
                    # Create a simple error image
                    error_img = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(error_img, "Camera Error", (200, 240), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                _, buffer = cv2.imencode('.jpg', error_img)
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                return
            
            while True:
                success, frame = cap.read()
                if not success:
                    break
                
                try:
                    frame = process_frame(frame)
                    # Resize for faster streaming
                    frame = cv2.resize(frame, (640, 480))
                    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                except Exception as e:
                    print(f"Frame processing error: {e}")
                    continue
                
                time.sleep(0.03)  # ~30 FPS
        except Exception as e:
            print(f"Live stream error: {e}")
        finally:
            if cap:
                cap.release()
    
    return StreamingResponse(
        generate(),
        media_type='multipart/x-mixed-replace; boundary=frame'
    )

@app.post("/set-speed-limit/")
async def set_speed_limit(request: SpeedLimitRequest):
    global SPEED_LIMIT
    SPEED_LIMIT = request.limit
    return {"success": True, "message": f"Speed limit set to {SPEED_LIMIT} km/h"}

@app.get("/get-stats/")
async def get_stats():
    try:
        total = len(stats)
        avg_speed = round(sum(s["speed"] for s in stats)/total, 1) if total > 0 else 0
        max_speed = max([s["speed"] for s in stats], default=0)
        overspeed_count = len([s for s in stats if s["speed"] > SPEED_LIMIT])
        
        # Get recent vehicles (last 10)
        recent = stats[-10:] if len(stats) > 10 else stats
        
        return {
            "success": True,
            "total_vehicles": total,
            "average_speed": avg_speed,
            "max_speed": max_speed,
            "overspeed_count": overspeed_count,
            "speed_limit": SPEED_LIMIT,
            "recent_vehicles": recent
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "total_vehicles": 0,
            "average_speed": 0,
            "max_speed": 0,
            "overspeed_count": 0,
            "speed_limit": SPEED_LIMIT,
            "recent_vehicles": []
        }

@app.get("/clear-stats/")
async def clear_stats():
    global stats, tracker_data
    stats.clear()
    tracker_data.clear()
    return {"success": True, "message": "Statistics cleared"}

@app.get("/list-videos/")
async def list_videos():
    videos = []
    for file in os.listdir(OUTPUT_DIR):
        if file.endswith(('.mp4', '.avi', '.mov')):
            file_path = os.path.join(OUTPUT_DIR, file)
            videos.append({
                "filename": file,
                "size": os.path.getsize(file_path),
                "created": os.path.getctime(file_path)
            })
    return {"videos": sorted(videos, key=lambda x: x["created"], reverse=True)}

# =======================
# Run the Application
# =======================
if __name__ == "__main__":
    import uvicorn
    import numpy as np
    
    print("\n" + "="*60)
    print(" TRAFFIC SPEED DETECTION SYSTEM")
    print("="*60)
    print(f" Frontend URL: http://localhost:8000")
    print(f" Upload Directory: {os.path.abspath(UPLOAD_DIR)}")
    print(f" Output Directory: {os.path.abspath(OUTPUT_DIR)}")
    print(f" Speed Limit: {SPEED_LIMIT} km/h")
    print(f" Line Distance: {REAL_DISTANCE} meters")
    print(f" Model: YOLOv8 Nano")
    print("="*60)
    print("Features:")
    print(" Video upload and processing")
    print(" Live webcam/RTSP stream")
    print(" Real-time statistics")
    print(" Speed limit control")
    print("Video download")
    print("="*60 + "\n")
    
    # Create a test error image if needed
    error_img_path = "error.jpg"
    if not os.path.exists(error_img_path):
        error_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_img, "Camera Error", (200, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imwrite(error_img_path, error_img)
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")