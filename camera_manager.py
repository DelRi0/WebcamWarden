import cv2
import threading
import time
import numpy as np
from datetime import datetime
import os
import tempfile
from demo_camera import DemoVideoCapture
from database import db_manager

class CameraManager:
    def __init__(self):
        self.cameras = {}
        self.camera_threads = {}
        self.frame_buffers = {}
        self.connection_status = {}
        self.recording_writers = {}
        
    def add_camera(self, name, url):
        """Add a new camera to the system"""
        try:
            # Test connection first
            if not self.test_connection(url):
                db_manager.log_system_event("error", f"Failed to connect to camera {name}", "camera_manager", {"url": url})
                return False
                
            self.cameras[name] = {
                'url': url,
                'cap': None,
                'last_frame': None,
                'last_update': None
            }
            
            self.connection_status[name] = False
            self.frame_buffers[name] = None
            
            # Add camera to database
            db_manager.add_camera(name, url)
            db_manager.log_system_event("info", f"Camera {name} added successfully", "camera_manager", {"url": url})
            
            # Start camera thread
            self._start_camera_thread(name)
            
            return True
            
        except Exception as e:
            db_manager.log_system_event("error", f"Error adding camera {name}: {e}", "camera_manager")
            print(f"Error adding camera {name}: {e}")
            return False
    
    def remove_camera(self, name):
        """Remove a camera from the system"""
        if name in self.cameras:
            # Stop recording if active
            if name in self.recording_writers:
                self.recording_writers[name].release()
                del self.recording_writers[name]
            
            # Stop camera thread
            if name in self.camera_threads:
                self.camera_threads[name] = None
            
            # Release camera
            if self.cameras[name]['cap']:
                self.cameras[name]['cap'].release()
            
            # Remove from database
            db_manager.remove_camera(name)
            db_manager.log_system_event("info", f"Camera {name} removed", "camera_manager")
            
            # Clean up
            del self.cameras[name]
            if name in self.connection_status:
                del self.connection_status[name]
            if name in self.frame_buffers:
                del self.frame_buffers[name]
    
    def test_connection(self, url):
        """Test camera connection"""
        try:
            if url == "demo://camera":
                cap = DemoVideoCapture(url)
            elif url == "webcam://0" or url == "0":
                cap = cv2.VideoCapture(0)
            else:
                cap = cv2.VideoCapture(url)
                
            if not cap.isOpened():
                cap.release()
                return False
            
            ret, frame = cap.read()
            cap.release()
            
            return ret and frame is not None
            
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False
    
    def reconnect_camera(self, name):
        """Reconnect to a camera"""
        if name in self.cameras:
            url = self.cameras[name]['url']
            
            # Release existing connection
            if self.cameras[name]['cap']:
                self.cameras[name]['cap'].release()
            
            # Restart camera thread
            self._start_camera_thread(name)
    
    def _start_camera_thread(self, name):
        """Start camera capture thread"""
        def capture_loop():
            url = self.cameras[name]['url']
            if url == "demo://camera":
                cap = DemoVideoCapture(url)
            elif url == "webcam://0" or url == "0":
                cap = cv2.VideoCapture(0)
                # Set buffer size to reduce latency
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                cap = cv2.VideoCapture(url)
                # Set buffer size to reduce latency
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            self.cameras[name]['cap'] = cap
            
            while name in self.cameras and self.camera_threads.get(name) is not None:
                try:
                    ret, frame = cap.read()
                    
                    if ret and frame is not None:
                        self.cameras[name]['last_frame'] = frame.copy()
                        self.cameras[name]['last_update'] = datetime.now()
                        self.frame_buffers[name] = frame.copy()
                        
                        if not self.connection_status[name]:  # Status changed to connected
                            db_manager.update_camera_status(name, "connected", datetime.now())
                        self.connection_status[name] = True
                    else:
                        if self.connection_status[name]:  # Status changed to disconnected
                            db_manager.update_camera_status(name, "disconnected")
                        self.connection_status[name] = False
                        time.sleep(1)  # Wait before retry
                        
                except Exception as e:
                    print(f"Error in camera thread {name}: {e}")
                    self.connection_status[name] = False
                    time.sleep(1)
                    
                time.sleep(0.033)  # ~30 FPS
            
            cap.release()
        
        thread = threading.Thread(target=capture_loop, daemon=True)
        self.camera_threads[name] = thread
        thread.start()
    
    def get_frame(self, name):
        """Get latest frame from camera"""
        if name in self.frame_buffers:
            return self.frame_buffers[name]
        return None
    
    def is_connected(self, name):
        """Check if camera is connected"""
        return self.connection_status.get(name, False)
    
    def record_frame(self, name, frame):
        """Record frame to video file"""
        try:
            if name not in self.recording_writers:
                # Create video writer
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"recording_{name}_{timestamp}.mp4"
                temp_dir = tempfile.gettempdir()
                filepath = os.path.join(temp_dir, filename)
                
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter.fourcc(*'mp4v')
                
                self.recording_writers[name] = cv2.VideoWriter(
                    filepath, fourcc, 20.0, (width, height)
                )
            
            self.recording_writers[name].write(frame)
            
        except Exception as e:
            print(f"Error recording frame for {name}: {e}")
    
    def stop_recording(self, name):
        """Stop recording for a camera"""
        if name in self.recording_writers:
            self.recording_writers[name].release()
            del self.recording_writers[name]
    
    def add_webcam(self, name="Webcam", device_id=0):
        """Add a webcam using cv2.VideoCapture(device_id)"""
        webcam_url = f"webcam://{device_id}"
        return self.add_camera(name, webcam_url)
