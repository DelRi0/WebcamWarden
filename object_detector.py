import cv2
import numpy as np
from datetime import datetime, timedelta
import requests
import os

class ObjectDetector:
    def __init__(self):
        self.net = None
        self.output_layers = None
        self.classes = []
        self.recent_detections = {}
        self.load_yolo_model()
        
    def load_yolo_model(self):
        """Load YOLO model (using OpenCV DNN with downloadable weights)"""
        try:
            # COCO class names
            self.classes = [
                "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
                "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
                "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
                "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
                "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
                "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
                "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
                "toothbrush"
            ]
            
            # Try to download YOLO weights if not present
            self._download_yolo_files()
            
            # Load YOLO
            weights_path = "yolov3.weights"
            config_path = "yolov3.cfg"
            
            if os.path.exists(weights_path) and os.path.exists(config_path):
                self.net = cv2.dnn.readNet(weights_path, config_path)
                layer_names = self.net.getLayerNames()
                self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
                print("YOLO model loaded successfully")
            else:
                print("YOLO files not found, using basic detection")
                self.net = None
                
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.net = None
    
    def _download_yolo_files(self):
        """Download YOLO config and weights files"""
        try:
            config_url = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
            weights_url = "https://pjreddie.com/media/files/yolov3.weights"
            
            if not os.path.exists("yolov3.cfg"):
                print("Downloading YOLOv3 config...")
                response = requests.get(config_url)
                with open("yolov3.cfg", "wb") as f:
                    f.write(response.content)
            
            if not os.path.exists("yolov3.weights"):
                print("Downloading YOLOv3 weights (this may take a while)...")
                response = requests.get(weights_url, stream=True)
                total_size = int(response.headers.get('content-length', 0))
                
                with open("yolov3.weights", "wb") as f:
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                percent = (downloaded / total_size) * 100
                                print(f"Downloaded {percent:.1f}%", end='\r')
                print("\nYOLO weights downloaded successfully")
                
        except Exception as e:
            print(f"Error downloading YOLO files: {e}")
    
    def detect_objects(self, frame, camera_name, confidence_threshold=0.5):
        """Detect objects in frame"""
        detections = []
        
        try:
            if self.net is None:
                # Fallback to basic detection using background subtraction
                return self._basic_object_detection(frame, camera_name)
            
            height, width, channels = frame.shape
            
            # Prepare frame for YOLO
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            self.net.setInput(blob)
            outputs = self.net.forward(self.output_layers)
            
            # Process detections
            boxes = []
            confidences = []
            class_ids = []
            
            for output in outputs:
                for detection in output:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    
                    if confidence > confidence_threshold:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)
            
            # Apply non-maximum suppression
            indexes = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, 0.4)
            
            if len(indexes) > 0:
                for i in indexes.flatten():
                    x, y, w, h = boxes[i]
                    class_name = self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else "unknown"
                    
                    detections.append({
                        'class': class_name,
                        'confidence': confidences[i],
                        'bbox': (x, y, w, h),
                        'timestamp': datetime.now()
                    })
            
            # Store recent detections
            self.recent_detections[camera_name] = [
                d for d in self.recent_detections.get(camera_name, [])
                if datetime.now() - d['timestamp'] < timedelta(minutes=5)
            ]
            self.recent_detections[camera_name].extend(detections)
            
            return detections
            
        except Exception as e:
            print(f"Error in object detection: {e}")
            return []
    
    def _basic_object_detection(self, frame, camera_name):
        """Basic object detection using contours (fallback)"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # Find contours (simplified object detection)
            edges = cv2.Canny(blurred, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detections = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Filter small objects
                    x, y, w, h = cv2.boundingRect(contour)
                    detections.append({
                        'class': 'object',
                        'confidence': 0.7,
                        'bbox': (x, y, w, h),
                        'timestamp': datetime.now()
                    })
            
            return detections[:5]  # Limit to 5 objects
            
        except Exception as e:
            print(f"Error in basic object detection: {e}")
            return []
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        try:
            for detection in detections:
                x, y, w, h = detection['bbox']
                class_name = detection['class']
                confidence = detection['confidence']
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw label
                label = f"{class_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(frame, (x, y - label_size[1] - 10), (x + label_size[0], y), (0, 255, 0), -1)
                cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            return frame
            
        except Exception as e:
            print(f"Error drawing detections: {e}")
            return frame
