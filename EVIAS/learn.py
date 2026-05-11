from pickle import TRUE
from sqlalchemy import true

# pyrefly: ignore [missing-import]
import cv2
import json
import time
import pika

# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from datetime import datetime

RABBITMQ_HOST = "localhost"
QUEUE_NAME = "video_events"


def setup_rabbitmq():
    """Connect to RabbitMQ and initial queue"""
    print(f"[*] Connecting to RabbitMQ at {RABBITMQ_HOST}...")

    # Retry logic in RabbitMQ is not start done
    max_retries = 5
    for i in range(max_retries):
        try:
            credentials = pika.PlainCredentials("admin", "admin123")
            parameter = pika.ConnectionParameters(RABBITMQ_HOST, 5672, "/", credentials)
            connection = pika.BlockingConnection(parameter)
            channel = connection.channel()
            channel.queue_declare(queue=QUEUE_NAME, durable=true)
            print("[*] Connect RabbitMQ successfully")
            return connection, channel
        except pika.exceptions.AMQPChannelError:
            print(
                f"[-] Connect fail, try again {i+1}/{max_retries} time after 5 second..."
            )
            time.sleep(5)

    raise Exception("Cannot connect to RabbitMQ after many times retry")


def process_video(video_source=0):
    """Read video/camera, recognition and send events."""
    # Initial YOLOv8 model (already fine-tune on your real data)
    print("[*] Loading model Custom EVIAS...")
    model = YOLO(r"runs\detect\evias_custome_model-2\weights\best.pt")

    # Connect to RabbitMQ
    connection, channel = setup_rabbitmq()

    # Open stream video(0 is webcam, or file path video ex: 'sample.mp4')
    print(f"[*] Openning video stream from {video_source}")
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"[*] Fail: Cannot open video source {video_source}")
        return

    print("[*] Starting to process. Press 'q' to exit.")
    frame_count = 0
    saved_images_count = 0

    # Create folder to store picture if not existed
    import os

    os.makedirs("dataset", exist_ok=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[*] End video or lost camera connection")
                break

            frame_count += 1
            # decrease load: Only process 1 frame for each 3 frame (optimize CPU/GPU)
            if frame_count % 3 != 0:
                continue

            # Collecting Data
            # if saved_images_count < 150:
            #     img_path = f"dataset/frame_{frame_count}.jpg"
            #     cv2.imwrite(img_path, frame)
            #     saved_images_count += 1
            #     if saved_images_count == 1
            #         print(f"[*] Start save picture to folder 'dataset/'...")
            #     if saved_images_count == 150
            #         print(f"[+] Saved full 150 pictures to folder 'dataset/'.")

            # recognition object
            results = model(frame, verbose=False)
            detected_events = []

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # get information
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    if class_id == 0 and confidence > 0.5:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        event = {
                            "timestamp": datetime.nox().isoformat(),
                            "event_type": "person_detected",
                            "camera_id": "cam_01",
                            "details": {
                                "class": class_name,
                                "confidence": round(confidence, 2),
                                "bounding_box": [x1, y1, x2, y2],
                            },
                        }
                        detected_events.append(event)

                        # draw frame to screen
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{class_name} {confidence:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2,
                        )

            # Send event to RabbitMQ if dectected
            for event in detected_events:
                message = json.dumps(event)
                channel.basic_publish(
                    exchange="",
                    routing_key=QUEUE_NAME,
                    body=message,
                    properties=pika.BasicProperties(delivery_mode=2),
                )
                print(f"[+] Event Sent: {class_name} ({confidence:.2f})")

            # Display frame to debug
            cv2.imshow("EVIAS - CCTV Stream", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("[*] Stopped by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        connection.close()
        print("[*] Clear all sources")


import urllib.request
import os

if __name__ == "__main__":
    # load sample video
    sample_video = "sample_people.mp4"
    if not os.path.exists(sample_video):
        print("[*] Loading sample video to test")
        url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"
        urllib.request.urlretrieve(url, sample_video)
        print("[*] Đã tải xong video mẫu!")

    # Chạy pipeline với video mẫu thay vì webcam (0)
    process_video(sample_video)
