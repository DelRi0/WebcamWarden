import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

def show_database_dashboard():
    """Show database dashboard with analytics"""
    st.header("📊 Database Dashboard")
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    try:
        from database import db_manager
        
        # Get recent data
        recent_detections = db_manager.get_detections(hours=24)
        recent_alerts = db_manager.get_alerts(hours=24)
        cameras = db_manager.get_cameras()
        
        with col1:
            st.metric("Total Cameras", len(cameras))
        
        with col2:
            st.metric("24h Detections", len(recent_detections))
        
        with col3:
            unack_alerts = [a for a in recent_alerts if not a.acknowledged]
            st.metric("Unacknowledged Alerts", len(unack_alerts))
        
        with col4:
            active_cameras = len([c for c in cameras if c.connection_status == "connected"])
            st.metric("Active Cameras", active_cameras)
        
        # Detection timeline
        st.subheader("Detection Timeline (Last 24 Hours)")
        
        if recent_detections:
            # Create detection timeline
            detection_data = []
            for detection in recent_detections:
                detection_data.append({
                    'timestamp': detection.timestamp,
                    'camera': detection.camera_name,
                    'type': detection.detection_type,
                    'object': detection.object_class or 'Motion',
                    'confidence': detection.confidence or 0
                })
            
            df_detections = pd.DataFrame(detection_data)
            df_detections['hour'] = df_detections['timestamp'].dt.floor('H')
            
            # Hourly detection count
            hourly_counts = df_detections.groupby(['hour', 'type']).size().reset_index(name='count')
            
            fig = px.bar(hourly_counts, x='hour', y='count', color='type',
                        title="Detections by Hour and Type")
            st.plotly_chart(fig, use_container_width=True)
            
            # Detection by camera
            camera_counts = df_detections.groupby(['camera', 'type']).size().reset_index(name='count')
            fig2 = px.bar(camera_counts, x='camera', y='count', color='type',
                         title="Detections by Camera")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No detections recorded in the last 24 hours")
        
        # Alerts management
        st.subheader("Recent Alerts")
        
        if recent_alerts:
            alert_data = []
            for alert in recent_alerts:
                alert_data.append({
                    'ID': alert.id,
                    'Camera': alert.camera_name,
                    'Type': alert.alert_type,
                    'Message': alert.message,
                    'Severity': alert.severity,
                    'Time': alert.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    'Acknowledged': alert.acknowledged
                })
            
            df_alerts = pd.DataFrame(alert_data)
            st.dataframe(df_alerts, use_container_width=True)
            
            # Acknowledge alerts
            unack_alerts = df_alerts[df_alerts['Acknowledged'] == False]
            if not unack_alerts.empty:
                st.subheader("Acknowledge Alerts")
                alert_ids = st.multiselect(
                    "Select alerts to acknowledge:",
                    options=unack_alerts['ID'].tolist(),
                    format_func=lambda x: f"Alert {x}: {unack_alerts[unack_alerts['ID']==x]['Message'].iloc[0][:50]}..."
                )
                
                if st.button("Acknowledge Selected") and alert_ids:
                    for alert_id in alert_ids:
                        db_manager.acknowledge_alert(alert_id)
                    st.success(f"Acknowledged {len(alert_ids)} alerts")
                    st.rerun()
        else:
            st.info("No alerts recorded in the last 24 hours")
        
        # Camera status
        st.subheader("Camera Status")
        
        if cameras:
            camera_data = []
            for camera in cameras:
                last_seen = camera.last_seen.strftime("%Y-%m-%d %H:%M:%S") if camera.last_seen else "Never"
                camera_data.append({
                    'Name': camera.name,
                    'URL': camera.url[:50] + "..." if len(camera.url) > 50 else camera.url,
                    'Status': camera.connection_status,
                    'Last Seen': last_seen,
                    'Active': camera.is_active
                })
            
            df_cameras = pd.DataFrame(camera_data)
            st.dataframe(df_cameras, use_container_width=True)
        else:
            st.info("No cameras registered")
        
        # System logs
        st.subheader("System Logs (Last 24 Hours)")
        
        system_logs = db_manager.get_system_logs(hours=24)
        if system_logs:
            log_data = []
            for log in system_logs[-20:]:  # Show last 20 logs
                log_data.append({
                    'Time': log.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    'Level': log.level,
                    'Component': log.component,
                    'Message': log.message
                })
            
            df_logs = pd.DataFrame(log_data)
            st.dataframe(df_logs, use_container_width=True)
        else:
            st.info("No system logs recorded in the last 24 hours")
        
        # Database maintenance
        st.subheader("Database Maintenance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Clean Old Data (30+ days)"):
                result = db_manager.cleanup_old_data(days=30)
                if result:
                    st.success(f"Cleaned up: {result['detections_deleted']} detections, "
                             f"{result['alerts_deleted']} alerts, {result['logs_deleted']} logs")
                else:
                    st.error("Failed to clean up old data")
        
        with col2:
            if st.button("Update Camera Statistics"):
                cameras = db_manager.get_cameras()
                for camera in cameras:
                    db_manager.update_camera_stats(camera.name)
                st.success("Camera statistics updated")
        
    except Exception as e:
        st.error(f"Error loading dashboard data: {e}")
        st.info("Make sure the database is properly initialized and accessible.")

def show_detection_analytics():
    """Show detailed detection analytics"""
    st.header("🔍 Detection Analytics")
    
    try:
        from database import db_manager
        
        # Time range selector
        col1, col2 = st.columns(2)
        with col1:
            days_back = st.slider("Days to analyze", 1, 30, 7)
        with col2:
            cameras = db_manager.get_cameras()
            camera_filter = st.selectbox("Camera", ["All"] + [c.name for c in cameras])
        
        camera_name = None if camera_filter == "All" else camera_filter
        detections = db_manager.get_detections(camera_name=camera_name, hours=days_back*24)
        
        if detections:
            # Create detailed analytics
            detection_data = []
            for detection in detections:
                detection_data.append({
                    'timestamp': detection.timestamp,
                    'camera': detection.camera_name,
                    'type': detection.detection_type,
                    'object_class': detection.object_class or 'Motion',
                    'confidence': detection.confidence or 0,
                    'bbox_area': (detection.bbox_width or 0) * (detection.bbox_height or 0)
                })
            
            df = pd.DataFrame(detection_data)
            
            # Object class distribution
            if 'object_class' in df.columns:
                fig = px.pie(df, names='object_class', title="Object Class Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            # Confidence distribution for object detections
            object_detections = df[df['type'] == 'object']
            if not object_detections.empty:
                fig = px.histogram(object_detections, x='confidence', nbins=20,
                                 title="Object Detection Confidence Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            # Daily detection patterns
            df['date'] = df['timestamp'].dt.date
            df['hour'] = df['timestamp'].dt.hour
            
            daily_pattern = df.groupby('hour').size().reset_index(name='count')
            fig = px.line(daily_pattern, x='hour', y='count',
                         title="Daily Detection Pattern (by hour)")
            st.plotly_chart(fig, use_container_width=True)
            
            # Detection statistics
            st.subheader("Detection Statistics")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Detections", len(df))
            with col2:
                avg_confidence = df[df['confidence'] > 0]['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_confidence:.2f}" if avg_confidence else "N/A")
            with col3:
                busiest_hour = daily_pattern.loc[daily_pattern['count'].idxmax(), 'hour']
                st.metric("Busiest Hour", f"{busiest_hour}:00")
        
        else:
            st.info(f"No detections found for the selected time range and camera.")
    
    except Exception as e:
        st.error(f"Error loading analytics: {e}")
        st.info("Database may still be initializing. Try refreshing the page.")