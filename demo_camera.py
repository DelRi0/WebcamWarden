
import cv2
import numpy as np
import time
import threading
from datetime import datetime
import math

class DemoCamera:
    def __init__(self):
        self.width = 640
        self.height = 480
        self.frame = None
        self.running = False
        self.thread = None
        self.frame_count = 0
        
    def start(self):
        """Start the demo camera"""
        self.running = True
        self.thread = threading.Thread(target=self._generate_frames, daemon=True)
        self.thread.start()
        
    def stop(self):
        """Stop the demo camera"""
        self.running = False
        if self.thread:
            self.thread.join()
    
    def read(self):
        """Read a frame from the demo camera"""
        if self.frame is not None:
            return True, self.frame.copy()
        return False, None
    
    def isOpened(self):
        """Check if camera is opened"""
        return self.running
    
    def release(self):
        """Release the camera"""
        self.stop()
    
    def _generate_frames(self):
        """Generate synthetic frames with moving objects"""
        while self.running:
            # Create a base frame (light blue background)
            frame = np.full((self.height, self.width, 3), (200, 180, 120), dtype=np.uint8)
            
            # Add some static elements (simulating a room)
            self._add_room_elements(frame)
            
            # Add moving objects
            self._add_moving_objects(frame)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Demo Camera - {timestamp}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            self.frame = frame
            self.frame_count += 1
            time.sleep(0.033)  # ~30 FPS
    
    def _add_room_elements(self, frame):
        """Add static room elements"""
        # Floor
        cv2.rectangle(frame, (0, 350), (self.width, self.height), (150, 130, 80), -1)
        
        # Wall
        cv2.rectangle(frame, (0, 0), (self.width, 350), (180, 160, 100), -1)
        
        # Door
        cv2.rectangle(frame, (500, 200), (580, 350), (100, 80, 50), -1)
        cv2.rectangle(frame, (505, 205), (575, 345), (120, 100, 70), -1)
        
        # Window
        cv2.rectangle(frame, (100, 80), (200, 180), (220, 220, 255), -1)
        cv2.rectangle(frame, (100, 80), (200, 180), (0, 0, 0), 2)
        cv2.line(frame, (150, 80), (150, 180), (0, 0, 0), 2)
        cv2.line(frame, (100, 130), (200, 130), (0, 0, 0), 2)
    
    def _add_moving_objects(self, frame):
        """Add moving objects to simulate activity"""
        t = self.frame_count * 0.1
        
        # Moving person (rectangle)
        person_x = int(50 + 150 * abs(math.sin(t * 0.3)))
        person_y = 280
        cv2.rectangle(frame, (person_x, person_y), (person_x + 40, person_y + 70), (0, 100, 200), -1)
        cv2.putText(frame, "Person", (person_x - 10, person_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Moving car (outside window)
        if self.frame_count % 200 < 100:  # Appears periodically
            car_x = int(120 + (self.frame_count % 100) * 0.8)
            car_y = 140
            cv2.rectangle(frame, (car_x, car_y), (car_x + 60, car_y + 25), (50, 50, 150), -1)
            cv2.putText(frame, "Car", (car_x + 10, car_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # Floating object (simulating a drone or bird)
        obj_x = int(300 + 100 * math.sin(t * 0.5))
        obj_y = int(150 + 50 * math.cos(t * 0.7))
        cv2.circle(frame, (obj_x, obj_y), 15, (100, 200, 100), -1)
        cv2.putText(frame, "Object", (obj_x - 20, obj_y - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # Occasional motion (random activity)
        if self.frame_count % 120 < 20:  # Brief activity every 4 seconds
            motion_x = int(400 + 80 * math.sin(t * 2))
            motion_y = int(250 + 30 * math.cos(t * 3))
            cv2.circle(frame, (motion_x, motion_y), 25, (200, 100, 50), -1)
            cv2.putText(frame, "Motion", (motion_x - 25, motion_y - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

def create_demo_camera_url():
    """Create a demo camera that can be used with the monitoring system"""
    return "demo://camera"

# Custom VideoCapture class that works with our demo
class DemoVideoCapture:
    def __init__(self, source):
        if source == "demo://camera":
            self.demo_camera = DemoCamera()
            self.demo_camera.start()
        else:
            self.demo_camera = None
    
    def isOpened(self):
        return self.demo_camera is not None and self.demo_camera.isOpened()
    
    def read(self):
        if self.demo_camera:
            return self.demo_camera.read()
        return False, None
    
    def release(self):
        if self.demo_camera:
            self.demo_camera.release()
    
    def set(self, prop, value):
        pass  # Ignore property settings for demo
    
    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 640
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480
        elif prop == cv2.CAP_PROP_FPS:
            return 30
        return 0
