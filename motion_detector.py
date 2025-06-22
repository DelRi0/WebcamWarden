import cv2
import numpy as np
from datetime import datetime, timedelta
from database import db_manager

class MotionDetector:
    def __init__(self):
        self.background_subtractors = {}
        self.motion_status = {}
        self.motion_history = {}
        
    def detect_motion(self, frame, camera_name, sensitivity=5):
        """Detect motion in frame"""
        try:
            # Initialize background subtractor for this camera if not exists
            if camera_name not in self.background_subtractors:
                self.background_subtractors[camera_name] = cv2.createBackgroundSubtractorMOG2(
                    detectShadows=True
                )
                self.motion_status[camera_name] = False
                self.motion_history[camera_name] = []
            
            # Apply background subtraction
            bg_subtractor = self.background_subtractors[camera_name]
            motion_mask = bg_subtractor.apply(frame)
            
            # Remove shadows
            motion_mask[motion_mask == 127] = 0
            
            # Apply morphological operations to reduce noise
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Calculate motion based on contour areas
            motion_detected = False
            motion_areas = []
            
            # Adjust sensitivity (lower sensitivity = larger threshold)
            area_threshold = max(100, 2000 - (sensitivity * 190))
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > area_threshold:
                    motion_detected = True
                    x, y, w, h = cv2.boundingRect(contour)
                    motion_areas.append((x, y, w, h))
            
            # Update motion status
            self.motion_status[camera_name] = motion_detected
            
            # Store motion detection in history
            current_time = datetime.now()
            self.motion_history[camera_name] = [
                timestamp for timestamp in self.motion_history.get(camera_name, [])
                if current_time - timestamp < timedelta(minutes=5)
            ]
            
            if motion_detected:
                self.motion_history[camera_name].append(current_time)
                
                # Log motion detection to database
                for x, y, w, h in motion_areas:
                    db_manager.log_detection(
                        camera_name=camera_name,
                        detection_type="motion",
                        bbox=(x, y, w, h),
                        extra_data={'sensitivity': sensitivity, 'area': w * h}
                    )
            
            # Store motion areas for drawing
            if not hasattr(self, 'motion_areas'):
                self.motion_areas = {}
            self.motion_areas[camera_name] = motion_areas
            
            return motion_detected
            
        except Exception as e:
            print(f"Error in motion detection for {camera_name}: {e}")
            return False
    
    def draw_motion_areas(self, frame, camera_name):
        """Draw motion detection areas on frame"""
        try:
            if hasattr(self, 'motion_areas') and camera_name in self.motion_areas:
                for x, y, w, h in self.motion_areas[camera_name]:
                    # Draw motion rectangle
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    
                    # Add motion label
                    cv2.putText(frame, "MOTION", (x, y - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            return frame
            
        except Exception as e:
            print(f"Error drawing motion areas: {e}")
            return frame
    
    def get_motion_history(self, camera_name, minutes=5):
        """Get motion detection history for a camera"""
        if camera_name not in self.motion_history:
            return []
        
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        return [
            timestamp for timestamp in self.motion_history[camera_name]
            if timestamp > cutoff_time
        ]
    
    def is_motion_detected(self, camera_name):
        """Check if motion is currently detected for a camera"""
        return self.motion_status.get(camera_name, False)
    
    def reset_background_model(self, camera_name):
        """Reset background model for a camera (useful after camera repositioning)"""
        if camera_name in self.background_subtractors:
            self.background_subtractors[camera_name] = cv2.createBackgroundSubtractorMOG2(
                detectShadows=True
            )
