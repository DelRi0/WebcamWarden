import cv2
import numpy as np
import os
import tempfile
from datetime import datetime
import json

def validate_camera_url(url):
    """Validate camera URL format"""
    if not url:
        return False, "URL cannot be empty"
    
    valid_protocols = ['http://', 'https://', 'rtsp://', 'rtmp://']
    
    if not any(url.startswith(protocol) for protocol in valid_protocols):
        return False, "URL must start with http://, https://, rtsp://, or rtmp://"
    
    return True, "Valid URL"

def resize_frame(frame, max_width=800, max_height=600):
    """Resize frame while maintaining aspect ratio"""
    try:
        height, width = frame.shape[:2]
        
        # Calculate scaling factor
        width_scale = max_width / width
        height_scale = max_height / height
        scale = min(width_scale, height_scale, 1.0)  # Don't upscale
        
        if scale < 1.0:
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        return frame
        
    except Exception as e:
        print(f"Error resizing frame: {e}")
        return frame

def add_timestamp_to_frame(frame, timestamp=None):
    """Add timestamp overlay to frame"""
    try:
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Add semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 40), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Add timestamp text
        cv2.putText(frame, timestamp, (15, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
        
    except Exception as e:
        print(f"Error adding timestamp: {e}")
        return frame

def save_detection_image(frame, detections, camera_name):
    """Save frame with detections to file"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_{camera_name}_{timestamp}.jpg"
        temp_dir = tempfile.gettempdir()
        filepath = os.path.join(temp_dir, filename)
        
        # Add detection info to frame
        for i, detection in enumerate(detections):
            class_name = detection['class']
            confidence = detection['confidence']
            info = f"{class_name}: {confidence:.2f}"
            
            # Add text at top of image
            y_pos = 30 + (i * 25)
            cv2.putText(frame, info, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imwrite(filepath, frame)
        return filepath
        
    except Exception as e:
        print(f"Error saving detection image: {e}")
        return None

def get_camera_info(cap):
    """Get camera properties and information"""
    try:
        info = {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC)),
            'brightness': cap.get(cv2.CAP_PROP_BRIGHTNESS),
            'contrast': cap.get(cv2.CAP_PROP_CONTRAST),
            'saturation': cap.get(cv2.CAP_PROP_SATURATION),
            'hue': cap.get(cv2.CAP_PROP_HUE)
        }
        return info
        
    except Exception as e:
        print(f"Error getting camera info: {e}")
        return {}

def calculate_detection_statistics(detections_history):
    """Calculate statistics from detection history"""
    try:
        if not detections_history:
            return {}
        
        total_detections = len(detections_history)
        
        # Count by class
        class_counts = {}
        confidence_sum = 0
        
        for detection in detections_history:
            class_name = detection.get('class', 'unknown')
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            confidence_sum += detection.get('confidence', 0)
        
        avg_confidence = confidence_sum / total_detections if total_detections > 0 else 0
        
        return {
            'total_detections': total_detections,
            'class_counts': class_counts,
            'average_confidence': avg_confidence,
            'most_common_class': max(class_counts.items(), key=lambda x: x[1])[0] if class_counts else None
        }
        
    except Exception as e:
        print(f"Error calculating statistics: {e}")
        return {}

def export_detection_data(detections_history, filename=None):
    """Export detection data to JSON file"""
    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detection_export_{timestamp}.json"
        
        # Convert datetime objects to strings for JSON serialization
        export_data = []
        for detection in detections_history:
            detection_copy = detection.copy()
            if 'timestamp' in detection_copy:
                detection_copy['timestamp'] = detection_copy['timestamp'].isoformat()
            export_data.append(detection_copy)
        
        temp_dir = tempfile.gettempdir()
        filepath = os.path.join(temp_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        return filepath
        
    except Exception as e:
        print(f"Error exporting detection data: {e}")
        return None

def create_detection_summary(camera_detections):
    """Create a summary of detections across all cameras"""
    try:
        summary = {
            'total_cameras': len(camera_detections),
            'total_detections': 0,
            'camera_summaries': {}
        }
        
        for camera_name, detections in camera_detections.items():
            camera_stats = calculate_detection_statistics(detections)
            summary['camera_summaries'][camera_name] = camera_stats
            summary['total_detections'] += camera_stats.get('total_detections', 0)
        
        return summary
        
    except Exception as e:
        print(f"Error creating detection summary: {e}")
        return {}
