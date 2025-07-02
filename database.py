import os
import json
from datetime import datetime, timedelta
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Text, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
import logging

# Database setup
Base = declarative_base()

def get_database_engine():
    """Get database engine with lazy initialization"""
    DATABASE_URL = os.getenv('DATABASE_URL')
    
    # Check if the DATABASE_URL contains the disabled endpoint and force SQLite fallback
    if not DATABASE_URL or "ep-super-violet-a6ndyqft.us-west-2.aws.neon.tech" in DATABASE_URL:
        # Use SQLite as fallback for local development
        DATABASE_URL = "sqlite:///./monitoring.db"
        print("Using SQLite fallback database")
    
    return create_engine(DATABASE_URL)

# Database Models
class Camera(Base):
    __tablename__ = "cameras"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    url = Column(String)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_seen = Column(DateTime)
    connection_status = Column(String, default="disconnected")

class Detection(Base):
    __tablename__ = "detections"
    
    id = Column(Integer, primary_key=True, index=True)
    camera_name = Column(String, index=True)
    detection_type = Column(String)  # 'object' or 'motion'
    object_class = Column(String)
    confidence = Column(Float)
    bbox_x = Column(Integer)
    bbox_y = Column(Integer)
    bbox_width = Column(Integer)
    bbox_height = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    extra_data = Column(JSON)

class Alert(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    camera_name = Column(String, index=True)
    alert_type = Column(String)
    message = Column(Text)
    severity = Column(String, default="info")  # info, warning, critical
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    acknowledged = Column(Boolean, default=False)
    extra_data = Column(JSON)

class SystemLog(Base):
    __tablename__ = "system_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    level = Column(String)  # debug, info, warning, error, critical
    message = Column(Text)
    component = Column(String)  # camera_manager, object_detector, etc.
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    extra_data = Column(JSON)

class CameraStats(Base):
    __tablename__ = "camera_stats"
    
    id = Column(Integer, primary_key=True, index=True)
    camera_name = Column(String, index=True)
    date = Column(DateTime, index=True)
    total_detections = Column(Integer, default=0)
    motion_events = Column(Integer, default=0)
    object_detections = Column(Integer, default=0)
    uptime_minutes = Column(Integer, default=0)
    alerts_generated = Column(Integer, default=0)

# Database Manager Class
class DatabaseManager:
    def __init__(self):
        self.engine = None
        self.SessionLocal = None
        self._initialized = False
    
    def _ensure_initialized(self):
        """Ensure database is initialized"""
        if not self._initialized:
            self.engine = get_database_engine()
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            self.init_database()
            self._initialized = True
    
    def init_database(self):
        """Initialize database tables"""
        try:
            Base.metadata.create_all(bind=self.engine)
            logging.info("Database tables created successfully")
        except Exception as e:
            logging.error(f"Error creating database tables: {e}")
    
    def get_session(self):
        """Get database session"""
        self._ensure_initialized()
        return self.SessionLocal()
    
    # Camera Management
    def add_camera(self, name, url):
        """Add a new camera to database"""
        self._ensure_initialized()
        session = self.get_session()
        try:
            camera = Camera(name=name, url=url)
            session.add(camera)
            session.commit()
            session.refresh(camera)
            return camera
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error adding camera: {e}")
            return None
        finally:
            session.close()
    
    def remove_camera(self, name):
        """Remove camera from database"""
        session = self.get_session()
        try:
            camera = session.query(Camera).filter(Camera.name == name).first()
            if camera:
                session.delete(camera)
                session.commit()
                return True
            return False
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error removing camera: {e}")
            return False
        finally:
            session.close()
    
    def update_camera_status(self, name, status, last_seen=None):
        """Update camera connection status"""
        session = self.get_session()
        try:
            camera = session.query(Camera).filter(Camera.name == name).first()
            if camera:
                camera.connection_status = status
                if last_seen:
                    camera.last_seen = last_seen
                session.commit()
                return True
            return False
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error updating camera status: {e}")
            return False
        finally:
            session.close()
    
    def get_cameras(self):
        """Get all cameras"""
        session = self.get_session()
        try:
            return session.query(Camera).all()
        except SQLAlchemyError as e:
            logging.error(f"Error getting cameras: {e}")
            return []
        finally:
            session.close()
    
    # Detection Management
    def log_detection(self, camera_name, detection_type, object_class=None, 
                     confidence=None, bbox=None, extra_data=None):
        """Log a detection event"""
        session = self.get_session()
        try:
            detection = Detection(
                camera_name=camera_name,
                detection_type=detection_type,
                object_class=object_class,
                confidence=confidence,
                bbox_x=bbox[0] if bbox else None,
                bbox_y=bbox[1] if bbox else None,
                bbox_width=bbox[2] if bbox else None,
                bbox_height=bbox[3] if bbox else None,
                extra_data=extra_data
            )
            session.add(detection)
            session.commit()
            return detection.id
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error logging detection: {e}")
            return None
        finally:
            session.close()
    
    def get_detections(self, camera_name=None, hours=24, detection_type=None):
        """Get recent detections"""
        session = self.get_session()
        try:
            query = session.query(Detection)
            
            # Filter by time
            since = datetime.utcnow() - timedelta(hours=hours)
            query = query.filter(Detection.timestamp >= since)
            
            # Filter by camera
            if camera_name:
                query = query.filter(Detection.camera_name == camera_name)
            
            # Filter by type
            if detection_type:
                query = query.filter(Detection.detection_type == detection_type)
            
            return query.order_by(Detection.timestamp.desc()).all()
        except SQLAlchemyError as e:
            logging.error(f"Error getting detections: {e}")
            return []
        finally:
            session.close()
    
    # Alert Management
    def log_alert(self, camera_name, alert_type, message, severity="info", extra_data=None):
        """Log an alert"""
        session = self.get_session()
        try:
            alert = Alert(
                camera_name=camera_name,
                alert_type=alert_type,
                message=message,
                severity=severity,
                extra_data=extra_data
            )
            session.add(alert)
            session.commit()
            return alert.id
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error logging alert: {e}")
            return None
        finally:
            session.close()
    
    def get_alerts(self, camera_name=None, hours=24, acknowledged=None):
        """Get recent alerts"""
        session = self.get_session()
        try:
            query = session.query(Alert)
            
            # Filter by time
            since = datetime.utcnow() - timedelta(hours=hours)
            query = query.filter(Alert.timestamp >= since)
            
            # Filter by camera
            if camera_name:
                query = query.filter(Alert.camera_name == camera_name)
            
            # Filter by acknowledgment status
            if acknowledged is not None:
                query = query.filter(Alert.acknowledged == acknowledged)
            
            return query.order_by(Alert.timestamp.desc()).all()
        except SQLAlchemyError as e:
            logging.error(f"Error getting alerts: {e}")
            return []
        finally:
            session.close()
    
    def acknowledge_alert(self, alert_id):
        """Acknowledge an alert"""
        session = self.get_session()
        try:
            alert = session.query(Alert).filter(Alert.id == alert_id).first()
            if alert:
                alert.acknowledged = True
                session.commit()
                return True
            return False
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error acknowledging alert: {e}")
            return False
        finally:
            session.close()
    
    # System Logging
    def log_system_event(self, level, message, component, extra_data=None):
        """Log a system event"""
        session = self.get_session()
        try:
            log = SystemLog(
                level=level,
                message=message,
                component=component,
                extra_data=extra_data
            )
            session.add(log)
            session.commit()
            return log.id
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error logging system event: {e}")
            return None
        finally:
            session.close()
    
    def get_system_logs(self, hours=24, level=None, component=None):
        """Get system logs"""
        session = self.get_session()
        try:
            query = session.query(SystemLog)
            
            # Filter by time
            since = datetime.utcnow() - timedelta(hours=hours)
            query = query.filter(SystemLog.timestamp >= since)
            
            # Filter by level
            if level:
                query = query.filter(SystemLog.level == level)
            
            # Filter by component
            if component:
                query = query.filter(SystemLog.component == component)
            
            return query.order_by(SystemLog.timestamp.desc()).all()
        except SQLAlchemyError as e:
            logging.error(f"Error getting system logs: {e}")
            return []
        finally:
            session.close()
    
    # Statistics
    def update_camera_stats(self, camera_name, date=None):
        """Update daily camera statistics"""
        if date is None:
            date = datetime.utcnow().date()
        
        session = self.get_session()
        try:
            # Get or create stats record for today
            stats = session.query(CameraStats).filter(
                CameraStats.camera_name == camera_name,
                CameraStats.date >= date,
                CameraStats.date < date + timedelta(days=1)
            ).first()
            
            if not stats:
                stats = CameraStats(camera_name=camera_name, date=date)
                session.add(stats)
            
            # Update counts based on today's data
            today_start = datetime.combine(date, datetime.min.time())
            today_end = today_start + timedelta(days=1)
            
            # Count detections
            detections = session.query(Detection).filter(
                Detection.camera_name == camera_name,
                Detection.timestamp >= today_start,
                Detection.timestamp < today_end
            ).all()
            
            stats.total_detections = len(detections)
            stats.motion_events = len([d for d in detections if d.detection_type == 'motion'])
            stats.object_detections = len([d for d in detections if d.detection_type == 'object'])
            
            # Count alerts
            alerts = session.query(Alert).filter(
                Alert.camera_name == camera_name,
                Alert.timestamp >= today_start,
                Alert.timestamp < today_end
            ).count()
            
            stats.alerts_generated = alerts
            
            session.commit()
            return stats
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error updating camera stats: {e}")
            return None
        finally:
            session.close()
    
    def get_camera_stats(self, camera_name, days=7):
        """Get camera statistics for the last N days"""
        session = self.get_session()
        try:
            since = datetime.utcnow().date() - timedelta(days=days)
            return session.query(CameraStats).filter(
                CameraStats.camera_name == camera_name,
                CameraStats.date >= since
            ).order_by(CameraStats.date.desc()).all()
        except SQLAlchemyError as e:
            logging.error(f"Error getting camera stats: {e}")
            return []
        finally:
            session.close()
    
    # Cleanup methods
    def cleanup_old_data(self, days=30):
        """Clean up old data to prevent database bloat"""
        session = self.get_session()
        try:
            cutoff = datetime.utcnow() - timedelta(days=days)
            
            # Delete old detections
            old_detections = session.query(Detection).filter(
                Detection.timestamp < cutoff
            ).delete()
            
            # Delete old acknowledged alerts
            old_alerts = session.query(Alert).filter(
                Alert.timestamp < cutoff,
                Alert.acknowledged == True
            ).delete()
            
            # Delete old system logs
            old_logs = session.query(SystemLog).filter(
                SystemLog.timestamp < cutoff
            ).delete()
            
            session.commit()
            
            return {
                'detections_deleted': old_detections,
                'alerts_deleted': old_alerts,
                'logs_deleted': old_logs
            }
        except SQLAlchemyError as e:
            session.rollback()
            logging.error(f"Error cleaning up old data: {e}")
            return None
        finally:
            session.close()

# Global database manager instance
db_manager = DatabaseManager()