from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO
import easyocr
import logging
import re
import os

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# --- Video Source ---
VIDEO_PATH = "NewTraffic.mp4"  # Make sure this video file exists
cap = cv2.VideoCapture(VIDEO_PATH)

# Check if video opened successfully
if not cap.isOpened():
    logger.error(f"Cannot open video file: {VIDEO_PATH}")
    # Try to use a sample traffic video if available
    VIDEO_PATH = 0  # Try webcam as fallback
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        logger.error("Cannot open webcam either")
else:
    logger.info(f"Successfully opened video: {VIDEO_PATH}")

# Initialize YOLO model for vehicle detection
try:
    model = YOLO("yolov8n.pt")
    logger.info("YOLO model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    model = None

# Initialize YOLO model for license plate detection
try:
    plate_model = YOLO("license_plate_detector.pt")  # You'll need to train or download this
    logger.info("License plate detection model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load license plate detection model: {e}")
    logger.info("Using EasyOCR for text detection instead")
    plate_model = None

# Initialize EasyOCR for license plate recognition
try:
    reader = easyocr.Reader(['en'])
    logger.info("EasyOCR model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load EasyOCR model: {e}")
    reader = None

vehicle_count = 0
wait_time = 30
detected_plates = []
last_plate_detection_time = 0
plate_detection_interval = 2  # seconds between plate detection attempts

# Function to clean and validate license plate text
def clean_plate_text(text):
    # Remove special characters and keep only alphanumeric
    cleaned = re.sub(r'[^a-zA-Z0-9]', '', text.upper())
    
    # Basic validation - license plates typically have 6-10 characters
    if 5 <= len(cleaned) <= 12:
        return cleaned
    return None

# Function to detect license plates using YOLO
def detect_license_plates_yolo(frame):
    plates = []
    try:
        if plate_model:
            results = plate_model(frame)
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    
                    if confidence > 0.5:  # Only high confidence detections
                        # Crop the license plate region
                        plate_region = frame[y1:y2, x1:x2]
                        
                        # Use OCR to read the plate
                        if reader and plate_region.size > 0:
                            rgb_plate = cv2.cvtColor(plate_region, cv2.COLOR_BGR2RGB)
                            ocr_results = reader.readtext(rgb_plate)
                            
                            for (bbox, text, conf) in ocr_results:
                                if conf > 0.6:
                                    cleaned_text = clean_plate_text(text)
                                    if cleaned_text:
                                        plates.append(cleaned_text)
                                        # Draw bounding box
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                        cv2.putText(frame, cleaned_text, 
                                                   (x1, y1 - 10), 
                                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                                                   (0, 255, 0), 2)
    except Exception as e:
        logger.error(f"Error in YOLO license plate detection: {e}")
    
    return frame, plates

# Function to detect license plates using EasyOCR only
def detect_license_plates_easyocr(frame):
    plates = []
    try:
        if reader:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = reader.readtext(rgb_frame)
            
            for (bbox, text, confidence) in results:
                if confidence > 0.6:
                    cleaned_text = clean_plate_text(text)
                    if cleaned_text:
                        plates.append(cleaned_text)
                        
                        # Draw bounding box
                        top_left = tuple(map(int, bbox[0]))
                        bottom_right = tuple(map(int, bbox[2]))
                        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                        cv2.putText(frame, cleaned_text, 
                                   (top_left[0], top_left[1] - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    except Exception as e:
        logger.error(f"Error in EasyOCR license plate detection: {e}")
    
    return frame, plates

# --- Function to process frames and update vehicle count ---
def process_frames():
    global cap, vehicle_count, wait_time, model, detected_plates, last_plate_detection_time
    
    while True:
        if not cap.isOpened():
            cap = cv2.VideoCapture(VIDEO_PATH)
            if not cap.isOpened():
                logger.error("Failed to reopen video")
                time.sleep(2)
                continue

        ret, frame = cap.read()
        if not ret:
            logger.warning("End of video reached, restarting...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Use YOLO for vehicle detection
        current_time = time.time()
        new_plates = []
        
        if model is not None:
            try:
                results = model(frame)
                # Count vehicles (classes 2: car, 5: bus, 7: truck)
                vehicle_count = sum(1 for pred in results[0].boxes if int(pred.cls) in [2, 5, 7])
                
                # Calculate wait time based on vehicle count
                if vehicle_count > 20:
                    wait_time = 15
                elif vehicle_count > 10:
                    wait_time = 25
                else:
                    wait_time = 30
                
                # Detect license plates periodically
                if current_time - last_plate_detection_time >= plate_detection_interval:
                    if plate_model:
                        processed_frame, plates = detect_license_plates_yolo(frame.copy())
                    else:
                        processed_frame, plates = detect_license_plates_easyocr(frame.copy())
                    
                    new_plates = plates
                    last_plate_detection_time = current_time
                    
            except Exception as e:
                logger.error(f"Error in vehicle detection: {e}")
                vehicle_count = (vehicle_count + 1) % 30  # Fallback simulation
        
        # Add new plates to our list (avoid duplicates)
        for plate in new_plates:
            if plate not in detected_plates:
                detected_plates.append(plate)
                logger.info(f"Detected new license plate: {plate}")
        
        # Keep only the last 20 plates to avoid memory issues
        detected_plates = detected_plates[-20:]
        
        time.sleep(0.1)  # Reduced sleep for more responsive detection

# Start frame processing in background thread
threading.Thread(target=process_frames, daemon=True).start()

# --- Streaming endpoint to send video frames to frontend ---
def generate_frames():
    global cap, vehicle_count, wait_time, detected_plates
    while True:
        if not cap.isOpened():
            cap = cv2.VideoCapture(VIDEO_PATH)
            if not cap.isOpened():
                logger.error("Cannot open video for streaming")
                time.sleep(1)
                continue

        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Resize the frame for better performance
        frame = cv2.resize(frame, (640, 360))
        
        # Draw vehicle count and other info on the frame
        cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Wait Time: {wait_time}s", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Plates: {len(detected_plates)}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show latest plate if available
        if detected_plates:
            cv2.putText(frame, f"Latest: {detected_plates[-1]}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- API endpoint to get live vehicle count & wait time ---
@app.route('/api/traffic-data')
def traffic_data():
    global detected_plates
    return jsonify({
        "vehicle_count": vehicle_count,
        "wait_time": wait_time,
        "plates": detected_plates
    })

# --- API endpoint to clear detected plates ---
@app.route('/api/clear-plates')
def clear_plates():
    global detected_plates
    detected_plates = []
    return jsonify({"message": "Plates cleared", "plates": detected_plates})

@app.route('/')
def index():
    return "Traffic Management API is running!"

if __name__ == "__main__":
    logger.info("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)