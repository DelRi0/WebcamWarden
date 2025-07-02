# IP Webcam Monitoring System

## Overview

This is a real-time IP webcam monitoring system built with Streamlit that provides AI-powered object detection, motion tracking, and alert management. The system supports multiple camera feeds, maintains a comprehensive database of detections and alerts, and provides analytics dashboards for monitoring activities.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application
- **UI Structure**: Tab-based interface with three main sections:
  - Live Monitoring: Real-time camera feeds with detection overlays
  - Database Dashboard: Historical data visualization and metrics
  - Analytics: Detection patterns and trend analysis
- **State Management**: Streamlit session state for maintaining camera connections and system components

### Backend Architecture
- **Modular Design**: Component-based architecture with separate modules for different functionalities
- **Threading**: Multi-threaded camera management for concurrent video processing
- **Real-time Processing**: Continuous frame processing with object detection and motion analysis

### Data Storage Solutions
- **Primary Database**: SQLAlchemy ORM with PostgreSQL support
- **Fallback Database**: SQLite for local development and testing
- **Database Models**:
  - Cameras: Store camera configuration and connection status
  - Detections: Log object detection and motion detection events
  - Alerts: Track alert history and acknowledgment status
  - System Events: Maintain system operation logs

## Key Components

### Camera Management (`camera_manager.py`)
- **Purpose**: Handles multiple IP camera connections and video stream management
- **Features**: 
  - Connection testing and validation
  - Multi-threaded frame capture
  - Demo camera support for testing
  - Recording capabilities with video writers

### Object Detection (`object_detector.py`)
- **AI Model**: YOLOv4-tiny for real-time object detection
- **Capabilities**: 
  - 80+ object classes from COCO dataset
  - Confidence-based filtering
  - Bounding box detection
  - Performance optimized for real-time processing

### Motion Detection (`motion_detector.py`)
- **Algorithm**: Background subtraction using MOG2
- **Features**:
  - Adaptive background learning
  - Shadow removal
  - Morphological noise reduction
  - Configurable sensitivity levels

### Alert System (`alert_system.py`)
- **Alert Management**: Cooldown-based alert triggering to prevent spam
- **Types**: Motion alerts, object detection alerts, system alerts
- **Storage**: Database logging with severity levels
- **Recent History**: In-memory buffer for quick access

### Database Layer (`database.py`)
- **ORM**: SQLAlchemy with declarative base models
- **Connection Management**: Environment-based database URL with SQLite fallback
- **Error Handling**: Comprehensive exception handling and logging

## Data Flow

1. **Camera Input**: IP cameras stream video data to camera manager
2. **Frame Processing**: Each frame is processed by both object detection and motion detection systems
3. **Detection Logic**: Identified objects/motion trigger detection events
4. **Alert Processing**: Detection events are evaluated by alert system with cooldown logic
5. **Database Storage**: All detections, alerts, and system events are logged to database
6. **Dashboard Display**: Real-time data is displayed in Streamlit interface with analytics

## External Dependencies

### Core Libraries
- **OpenCV**: Computer vision processing and camera handling
- **Streamlit**: Web application framework
- **SQLAlchemy**: Database ORM
- **NumPy**: Numerical computations
- **Plotly**: Interactive data visualization

### AI/ML Dependencies
- **YOLOv4-tiny**: Lightweight object detection model
- **OpenCV DNN**: Deep neural network inference

### Database Support
- **PostgreSQL**: Primary database (via environment variable)
- **SQLite**: Fallback database for development

## Deployment Strategy

### Environment Configuration
- **Database URL**: Configurable via `DATABASE_URL` environment variable
- **Model Files**: Automatic download of YOLO weights and configuration
- **Fallback Systems**: SQLite fallback when PostgreSQL unavailable

### Scalability Considerations
- **Multi-threading**: Separate threads for each camera feed
- **Memory Management**: Frame buffer limits and recent alert history caps
- **Database Optimization**: Indexed queries and time-based data retention

## User Preferences

Preferred communication style: Simple, everyday language.

## Changelog

Changelog:
- July 02, 2025. Initial setup