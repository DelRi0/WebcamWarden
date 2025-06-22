import time
from datetime import datetime, timedelta
from collections import defaultdict
from database import db_manager

class AlertSystem:
    def __init__(self):
        self.recent_alerts = []
        self.alert_cooldowns = defaultdict(float)
        self.alert_counts = defaultdict(int)
        
    def trigger_alert(self, camera_name, message, alert_type="detection", cooldown=10):
        """Trigger an alert with cooldown mechanism"""
        try:
            current_time = time.time()
            alert_key = f"{camera_name}_{alert_type}"
            
            # Check if we're still in cooldown period
            if current_time - self.alert_cooldowns[alert_key] < cooldown:
                return False
            
            # Create alert
            alert = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'camera': camera_name,
                'message': message,
                'type': alert_type
            }
            
            # Add to recent alerts (keep last 50)
            self.recent_alerts.append(alert)
            self.recent_alerts = self.recent_alerts[-50:]
            
            # Update cooldown
            self.alert_cooldowns[alert_key] = current_time
            
            # Increment alert count
            self.alert_counts[alert_key] += 1
            
            # Log alert to database
            severity = "warning" if alert_type == "motion" else "info"
            db_manager.log_alert(
                camera_name=camera_name,
                alert_type=alert_type,
                message=message,
                severity=severity,
                extra_data={'cooldown': cooldown}
            )
            
            # Here you could add additional alert mechanisms:
            # - Email notifications
            # - Push notifications
            # - Webhook calls
            # - Sound alerts
            
            print(f"ALERT - {camera_name}: {message}")
            
            return True
            
        except Exception as e:
            print(f"Error triggering alert: {e}")
            return False
    
    def get_recent_alerts(self, limit=10):
        """Get recent alerts"""
        return self.recent_alerts[-limit:]
    
    def get_alert_count(self, camera_name, alert_type="detection", hours=24):
        """Get alert count for a camera in the specified time period"""
        alert_key = f"{camera_name}_{alert_type}"
        return self.alert_counts.get(alert_key, 0)
    
    def clear_alerts(self):
        """Clear all alerts"""
        self.recent_alerts = []
        self.alert_cooldowns.clear()
        
    def cleanup_old_data(self):
        """Clean up old alert data (call periodically)"""
        # Clean up old cooldowns (older than 1 hour)
        current_time = time.time()
        old_keys = [
            key for key, timestamp in self.alert_cooldowns.items()
            if current_time - timestamp > 3600
        ]
        
        for key in old_keys:
            del self.alert_cooldowns[key]
        
        # Keep only recent alerts (last 100)
        self.recent_alerts = self.recent_alerts[-100:]
    
    def set_notification_callback(self, callback):
        """Set a callback function for custom notifications"""
        self.notification_callback = callback
    
    def play_alert_sound(self):
        """Play alert sound (basic implementation)"""
        try:
            # This would require additional audio libraries
            # For now, just print a notification
            print("🔊 ALERT SOUND!")
        except Exception as e:
            print(f"Error playing alert sound: {e}")
