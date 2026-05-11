# pyrefly: ignore [missing-import]
import cv2
import json
import time
import pika
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from datetime import datetime

# Cấu hình RabbitMQ
RABBITMQ_HOST = 'localhost'
QUEUE_NAME = 'video_events'

def setup_rabbitmq():
    """Kết nối tới RabbitMQ và khai báo hàng đợi."""
    print(f"[*] Đang kết nối tới RabbitMQ tại {RABBITMQ_HOST}...")
    
    # Retry logic trong trường hợp RabbitMQ chưa khởi động xong
    max_retries = 5
    for i in range(max_retries):
        try:
            credentials = pika.PlainCredentials('admin', 'admin123')
            parameters = pika.ConnectionParameters(RABBITMQ_HOST, 5672, '/', credentials)
            connection = pika.BlockingConnection(parameters)
            channel = connection.channel()
            # Khai báo queue (durable=True để không mất dữ liệu khi RabbitMQ restart)
            channel.queue_declare(queue=QUEUE_NAME, durable=True)
            print("[*] Kết nối RabbitMQ thành công.")
            return connection, channel
        except pika.exceptions.AMQPConnectionError:
            print(f"[-] Kết nối thất bại, thử lại lần {i+1}/{max_retries} sau 5 giây...")
            time.sleep(5)
            
    raise Exception("Không thể kết nối RabbitMQ sau nhiều lần thử.")

def process_video(video_source=0):
    """Đọc video/camera, nhận diện và gửi sự kiện."""
    # Khởi tạo model YOLOv8 (đã fine-tune trên dữ liệu thật của bạn)
    print("[*] Đang tải mô hình Custom EVIAS...")
    model = YOLO(r"runs\detect\evias_custom_model-2\weights\best.pt")
    
    # Kết nối RabbitMQ
    connection, channel = setup_rabbitmq()
    
    # Mở luồng video (0 là webcam, hoặc đường dẫn file video VD: 'sample.mp4')
    print(f"[*] Đang mở luồng video từ: {video_source}")
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"[-] Lỗi: Không thể mở video source {video_source}")
        return

    print("[*] Bắt đầu xử lý. Nhấn 'q' để thoát.")
    frame_count = 0
    saved_images_count = 0
    
    # Tạo thư mục lưu ảnh nếu chưa có
    import os
    os.makedirs("dataset", exist_ok=True)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[*] Hết video hoặc mất kết nối camera.")
                break
                
            frame_count += 1
            # Giảm tải: Chỉ xử lý 1 frame mỗi 3 frame (tiết kiệm CPU/GPU)
            if frame_count % 3 != 0:
                continue
                
            # THU THẬP DỮ LIỆU (Đã thu thập đủ, tạm thời tắt đi để hệ thống chạy nhẹ hơn)
            # if saved_images_count < 150:
            #     img_path = f"dataset/frame_{frame_count}.jpg"
            #     cv2.imwrite(img_path, frame)
            #     saved_images_count += 1
            #     if saved_images_count == 1:
            #         print(f"[*] Bắt đầu lưu ảnh vào thư mục 'dataset/'...")
            #     if saved_images_count == 150:
            #         print(f"[+] Đã lưu đủ 150 ảnh vào thư mục 'dataset/'. Bạn có thể mang lên Roboflow gán nhãn!")

            # Nhận diện đối tượng
            results = model(frame, verbose=False)
            
            detected_events = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Lấy thông tin
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])
                    
                    # Giả sử chúng ta chỉ quan tâm đến "người" (person - id 0)
                    if class_id == 0 and confidence > 0.5:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        event = {
                            "timestamp": datetime.now().isoformat(),
                            "event_type": "person_detected",
                            "camera_id": "cam_01",
                            "details": {
                                "class": class_name,
                                "confidence": round(confidence, 2),
                                "bounding_box": [x1, y1, x2, y2]
                            }
                        }
                        detected_events.append(event)
                        
                        # Vẽ khung lên màn hình (tùy chọn)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{class_name} {confidence:.2f}", (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Gửi sự kiện vào RabbitMQ nếu có phát hiện
            for event in detected_events:
                message = json.dumps(event)
                channel.basic_publish(
                    exchange='',
                    routing_key=QUEUE_NAME,
                    body=message,
                    properties=pika.BasicProperties(
                        delivery_mode=2, # make message persistent
                    )
                )
                print(f"[+] Đã gửi sự kiện: {class_name} ({confidence:.2f})")
                
            # Hiển thị frame để debug
            cv2.imshow('EVIAS - CCTV Stream', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("[*] Đã dừng do người dùng (Ctrl+C).")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        connection.close()
        print("[*] Đã dọn dẹp tài nguyên.")

import urllib.request
import os

if __name__ == "__main__":
    # Tải video mẫu (cảnh người đi bộ) nếu chưa có
    sample_video = "sample_people.mp4"
    if not os.path.exists(sample_video):
        print("[*] Đang tải video mẫu để test (khoảng 3MB)...")
        url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"
        urllib.request.urlretrieve(url, sample_video)
        print("[*] Đã tải xong video mẫu!")

    # Chạy pipeline với video mẫu thay vì webcam (0)
    process_video(sample_video)
