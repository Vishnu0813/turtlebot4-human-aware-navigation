# Real-Time Human-Aware Navigation for TurtleBot4 Using Oak-D and YOLOv8

This project implements real-time human-aware indoor navigation using YOLOv8 with an Oak-D camera. It is built for the TurtleBot4 platform and includes live video streaming, detection logging, and behavior-based navigation in dynamic indoor environments.

##  Features
- Human detection with zone-based awareness (green/yellow/red)
- TurtleBot4 motion control based on human proximity and location
- Live Flask video stream over network with bounding boxes
- Logging of detections to `.csv` and video recording to `.avi`
- Obstacle detection supported (currently skipped in TB4 setup but verified working with Oak-D on PC)

##  Current Use Case
In this implementation, we focus on human-aware behavior for TurtleBot4. 
  The robot:
- Moves forward when path is clear
- Slows down if a person is in the medium zone
- Stops or reroutes when a person is close (critical zone)

>  Obstacle detection is part of the pipeline and works when Oak-D is connected to the PC. For TB4 deployment, we limit detection to humans only for optimized performance.

##  Files
- `human_nav_flask_stream.py`: Main script (YOLOv8 + Flask + Robot control)
- `README.md`: This file
- `.avi`: Video of the run (auto-saved)
- `.csv`: Log of detections (timestamped)

##  Requirements
To run this project, install the following Python libraries:
ultralytics
opencv-python
flask
depthai
torch
rclpy

##  Hardware Used
- TurtleBot4 Standard
- Oak-D Lite Camera (by Luxonis)
- Ubuntu 22.04 (on PC and TB4)
- ROS 2 Humble

##  Usage
1. Connect Oak-D camera via USB
2. Run the script using Python 3
3. Open browser at `http://<TB4-IP>:5000/video_feed`
4. Observe detection, robot behavior, and check logs

Note: This project was tested in real indoor lab environments with dynamic human presence.

