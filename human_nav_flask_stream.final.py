import cv2
import depthai as dai
from flask import Flask, Response
import threading
import torch
import time
import csv
import os
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

# ----------------- ROS2 Node ----------------- #
class RobotController(Node):
    def __init__(self):
        super().__init__('human_aware_nav')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)

    def move(self, linear=0.0, angular=0.0):
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.publisher_.publish(twist)

# ------------- Init ROS2 and Node ------------ #
rclpy.init()
robot_node = RobotController()

# ------------- YOLO + Flask Setup ------------ #
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
app = Flask(__name__)
frame_lock = threading.Lock()
output_frame = None

# ------------- Save CSV + Video -------------- #
timestamp = time.strftime("%Y%m%d-%H%M%S")
csv_file = open(f'detections_{timestamp}.csv', 'w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Timestamp', 'Label', 'Confidence', 'X1', 'Y1', 'X2', 'Y2'])

fourcc = cv2.VideoWriter_fourcc(*'XVID')
video_writer = cv2.VideoWriter(f'video_{timestamp}.avi', fourcc, 20.0, (640, 480))

# ----------- Main Camera + YOLO Loop --------- #
def camera_loop():
    global output_frame

    pipeline = dai.Pipeline()
    cam_rgb = pipeline.create(dai.node.ColorCamera)
    xout_video = pipeline.create(dai.node.XLinkOut)
    cam_rgb.setPreviewSize(640, 480)
    cam_rgb.setInterleaved(False)
    xout_video.setStreamName("video")
    cam_rgb.preview.link(xout_video.input)

    with dai.Device(pipeline) as device:
        video_queue = device.getOutputQueue(name="video", maxSize=4, blocking=False)

        while True:
            in_frame = video_queue.get()
            frame = in_frame.getCvFrame()
            results = model(frame)
            detections = results.xyxy[0]

            human_detected = False
            reroute = False
            reroute_dir = None

            for *box, conf, cls in detections:
                label = model.names[int(cls)]
                if label != "person":
                    continue

                x1, y1, x2, y2 = map(int, box)
                center_x = (x1 + x2) // 2
                bbox_width = x2 - x1

                zone_color = (0, 255, 0)  # green
                action = "FORWARD"
                linear = 0.2
                angular = 0.0

                if bbox_width > 200:
                    zone_color = (0, 0, 255)  # red
                    action = "STOP"
                    linear = 0.0
                    human_detected = True

                    if 200 < center_x < 440:
                        reroute = True
                        reroute_dir = "left" if center_x > 320 else "right"

                elif 120 < bbox_width <= 200:
                    zone_color = (0, 255, 255)  # yellow
                    action = "SLOW"
                    linear = 0.05
                    human_detected = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), zone_color, 2)
                cv2.putText(frame, f'{label} {conf:.2f} {action}', (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone_color, 2)
                csv_writer.writerow([time.time(), label, float(conf), x1, y1, x2, y2])

            # Robot logic
            if reroute:
                angular = 0.5 if reroute_dir == "left" else -0.5
                linear = 0.0
            elif not human_detected:
                linear = 0.2
                angular = 0.0

            robot_node.move(linear, angular)

            # Save frame
            video_writer.write(frame)

            with frame_lock:
                output_frame = frame.copy()

# ------------- Flask Video Stream ------------ #
def generate_frames():
    global output_frame
    while True:
        with frame_lock:
            if output_frame is None:
                continue
            _, buffer = cv2.imencode('.jpg', output_frame)
            frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return "YOLOv5 Live Stream with Robot Navigation"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ------------- Start Threads ----------------- #
threading.Thread(target=camera_loop, daemon=True).start()

if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0', port=5000, threaded=True)
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        video_writer.release()
        csv_file.close()
        rclpy.shutdown()

