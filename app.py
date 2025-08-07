import streamlit as st
import cv2
import numpy as np
import threading
import time
from datetime import datetime
import os
from camera_manager import CameraManager
from object_detector import ObjectDetector
from motion_detector import MotionDetector
from alert_system import AlertSystem
from database_dashboard import show_database_dashboard, show_detection_analytics
import tempfile

# Page configuration
st.set_page_config(
    page_title="IP Webcam Monitor",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session states
if 'cameras' not in st.session_state:
    st.session_state.cameras = {}
if 'camera_manager' not in st.session_state:
    st.session_state.camera_manager = CameraManager()
if 'object_detector' not in st.session_state:
    st.session_state.object_detector = ObjectDetector()
if 'motion_detector' not in st.session_state:
    st.session_state.motion_detector = MotionDetector()
if 'alert_system' not in st.session_state:
    st.session_state.alert_system = AlertSystem()
if 'recording_active' not in st.session_state:
    st.session_state.recording_active = {}

# Main title
st.title("📹 IP Webcam Monitoring System")
st.markdown("Real-time video monitoring with AI-powered object detection and motion tracking")

# Navigation tabs
tab1, tab2, tab3 = st.tabs(["🎥 Live Monitoring", "📊 Database Dashboard", "🔍 Analytics"])

with tab2:
    show_database_dashboard()

with tab3:
    show_detection_analytics()

with tab1:
    # Sidebar for camera management
    with st.sidebar:
        st.header("🎥 Camera Management")
        
        # Add new camera
        with st.expander("Add New Camera", expanded=True):
            camera_name = st.text_input("Camera Name", placeholder="e.g., Front Door")
            camera_url = st.text_input("Camera URL", placeholder="rtsp://user:pass@ip:port/stream or http://ip:port/video")
            
            # Demo and webcam options
            col_demo, col_webcam = st.columns(2)
            
            with col_demo:
                if st.button("Add Demo Camera", type="secondary"):
                    demo_name = "Demo Camera"
                    counter = 1
                    while demo_name in st.session_state.camera_manager.cameras:
                        demo_name = f"Demo Camera {counter}"
                        counter += 1
                    
                    if st.session_state.camera_manager.add_camera(demo_name, "demo://camera"):
                        st.success(f"Demo camera '{demo_name}' added successfully!")
                        st.rerun()
            
            with col_webcam:
                if st.button("Add Webcam", type="secondary"):
                    webcam_name = "Webcam"
                    counter = 1
                    while webcam_name in st.session_state.camera_manager.cameras:
                        webcam_name = f"Webcam {counter}"
                        counter += 1
                    
                    if st.session_state.camera_manager.add_webcam(webcam_name, 1):
                        st.success(f"Webcam '{webcam_name}' added successfully!")
                        st.rerun()
                    else:
                        st.error("Failed to connect to webcam. Make sure your camera is connected and not in use by another application.")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Add Camera", type="primary"):
                    if camera_name and camera_url:
                        if st.session_state.camera_manager.add_camera(camera_name, camera_url):
                            st.success(f"Camera '{camera_name}' added successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to connect to camera. Please check the URL.")
                    else:
                        st.error("Please provide both camera name and URL.")
            
            with col2:
                if st.button("Test Connection"):
                    if camera_url:
                        if st.session_state.camera_manager.test_connection(camera_url):
                            st.success("Connection successful!")
                        else:
                            st.error("Connection failed!")
                    else:
                        st.error("Please provide camera URL.")
        
        # Camera settings
        st.header("⚙️ Detection Settings")
        
        # Object detection settings
        enable_object_detection = st.checkbox("Enable Object Detection", value=True)
        confidence_threshold = st.slider("Detection Confidence", 0.1, 1.0, 0.5, 0.1)
        
        # Motion detection settings
        enable_motion_detection = st.checkbox("Enable Motion Detection", value=True)
        motion_sensitivity = st.slider("Motion Sensitivity", 1, 10, 5)
        
        # Alert settings
        st.header("🔔 Alert Settings")
        enable_alerts = st.checkbox("Enable Alerts", value=True)
        alert_cooldown = st.slider("Alert Cooldown (seconds)", 5, 60, 10)
        
        # Recording settings
        st.header("📹 Recording Settings")
        enable_recording = st.checkbox("Enable Event Recording", value=False)
        recording_duration = st.slider("Recording Duration (seconds)", 5, 30, 10)

    # Main content area
    if not st.session_state.camera_manager.cameras:
        st.info("👆 Add a camera from the sidebar to start monitoring")
    else:
        # Display active cameras
        active_cameras = list(st.session_state.camera_manager.cameras.keys())
        
        if len(active_cameras) == 1:
            # Single camera view
            camera_name = active_cameras[0]
            display_camera_feed(
                camera_name, 
                enable_object_detection, 
                enable_motion_detection, 
                confidence_threshold, 
                motion_sensitivity,
                enable_alerts,
                alert_cooldown,
                enable_recording,
                recording_duration
            )
        else:
            # Multiple camera view
            cols_per_row = 2 if len(active_cameras) <= 4 else 3
            
            for i in range(0, len(active_cameras), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, camera_name in enumerate(active_cameras[i:i+cols_per_row]):
                    with cols[j]:
                        display_camera_feed(
                            camera_name, 
                            enable_object_detection, 
                            enable_motion_detection, 
                            confidence_threshold, 
                            motion_sensitivity,
                            enable_alerts,
                            alert_cooldown,
                            enable_recording,
                            recording_duration,
                            compact=True
                        )

    # Statistics and alerts dashboard
    if st.session_state.camera_manager.cameras:
        st.header("📊 Detection Dashboard")
        
        # Display recent detections
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Active Cameras", len(st.session_state.camera_manager.cameras))
        
        with col2:
            total_objects = sum(len(detections) for detections in st.session_state.object_detector.recent_detections.values())
            st.metric("Objects Detected (Last 5 min)", total_objects)
        
        with col3:
            active_motion = sum(1 for motion in st.session_state.motion_detector.motion_status.values() if motion)
            st.metric("Cameras with Motion", active_motion)
        
        # Recent alerts
        if st.session_state.alert_system.recent_alerts:
            st.subheader("🚨 Recent Alerts")
            for alert in st.session_state.alert_system.recent_alerts[-5:]:
                st.warning(f"**{alert['timestamp']}** - {alert['camera']}: {alert['message']}")

def display_camera_feed(camera_name, enable_obj_det, enable_motion_det, confidence, sensitivity, 
                       enable_alerts, alert_cooldown, enable_recording, recording_duration, compact=False):
    """Display individual camera feed with processing"""
    
    if not compact:
        st.subheader(f"📹 {camera_name}")
    else:
        st.markdown(f"**{camera_name}**")
    
    # Control buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button(f"Remove", key=f"remove_{camera_name}"):
            st.session_state.camera_manager.remove_camera(camera_name)
            st.rerun()
    
    with col2:
        recording_key = f"recording_{camera_name}"
        if recording_key not in st.session_state.recording_active:
            st.session_state.recording_active[recording_key] = False
            
        if st.button(f"🔴 Record" if not st.session_state.recording_active[recording_key] else "⏹️ Stop", 
                    key=f"record_{camera_name}"):
            st.session_state.recording_active[recording_key] = not st.session_state.recording_active[recording_key]
    
    with col3:
        if st.button(f"Reconnect", key=f"reconnect_{camera_name}"):
            st.session_state.camera_manager.reconnect_camera(camera_name)
    
    # Video feed placeholder
    video_placeholder = st.empty()
    
    # Status indicators
    status_col1, status_col2, status_col3 = st.columns(3)
    
    with status_col1:
        connection_status = st.empty()
    with status_col2:
        detection_status = st.empty() 
    with status_col3:
        motion_status = st.empty()
    
    # Process video feed
    try:
        frame = st.session_state.camera_manager.get_frame(camera_name)
        
        if frame is not None:
            connection_status.success("🟢 Connected")
            
            # Apply object detection
            if enable_obj_det:
                detections = st.session_state.object_detector.detect_objects(
                    frame, camera_name, confidence
                )
                frame = st.session_state.object_detector.draw_detections(frame, detections)
                
                if detections:
                    detection_status.info(f"🎯 {len(detections)} objects")
                    
                    # Trigger alerts
                    if enable_alerts:
                        for detection in detections:
                            st.session_state.alert_system.trigger_alert(
                                camera_name, 
                                f"Object detected: {detection['class']} ({detection['confidence']:.2f})",
                                cooldown=alert_cooldown
                            )
                else:
                    detection_status.info("🎯 No objects")
            
            # Apply motion detection
            if enable_motion_det:
                motion_detected = st.session_state.motion_detector.detect_motion(
                    frame, camera_name, sensitivity
                )
                
                if motion_detected:
                    motion_status.warning("🔴 Motion")
                    frame = st.session_state.motion_detector.draw_motion_areas(frame, camera_name)
                    
                    # Trigger motion alert
                    if enable_alerts:
                        st.session_state.alert_system.trigger_alert(
                            camera_name,
                            "Motion detected",
                            cooldown=alert_cooldown
                        )
                else:
                    motion_status.info("🟢 No motion")
            
            # Handle recording
            if st.session_state.recording_active.get(f"recording_{camera_name}", False) and enable_recording:
                st.session_state.camera_manager.record_frame(camera_name, frame)
            
            # Display processed frame
            video_placeholder.image(frame, channels="BGR", use_column_width=True)
            
        else:
            connection_status.error("🔴 Disconnected")
            detection_status.info("🎯 N/A")
            motion_status.info("🔴 N/A")
            video_placeholder.error(f"Failed to get frame from {camera_name}")
            
    except Exception as e:
        st.error(f"Error processing {camera_name}: {str(e)}")

    # Auto-refresh the page every few seconds for real-time updates
    if st.session_state.camera_manager.cameras:
        time.sleep(0.1)  # Small delay to prevent excessive CPU usage
        st.rerun()
