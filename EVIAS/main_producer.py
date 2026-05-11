# main_producer.py
# Entry Point của luồng PHÂN TÍCH VIDEO.
# File này CỰC KỲ NGẮN GỌN vì mọi logic đã được tách vào các module riêng.
# Nhiệm vụ duy nhất: "Kết nối" VideoAnalyzer với RabbitMQClient.

import json
import os
import urllib.request

from vision.detector import VideoAnalyzer
from messaging.rabbitmq import RabbitMQClient


def main():
    # Danh sách các video mẫu với góc quay, bối cảnh khác nhau để test khả năng generalize của model
    test_videos = {
        "video_1.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4",
        "video_2.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4", # Có cả xe, đạp xe, người đi bộ
        "video_3.mp4": "https://github.com/intel-iot-devkit/sample-videos/raw/master/worker-zone-detection.mp4"        # Người trong công trường
    }

    # Chọn video bạn muốn test ở đây:
    sample_video = "video_1.mp4" 

    if not os.path.exists(sample_video):
        print(f"[*] Đang tải video mẫu '{sample_video}' để test...")
        url = test_videos[sample_video]
        urllib.request.urlretrieve(url, sample_video)
        print("[*] Đã tải xong video mẫu!")

    # Khởi tạo và kết nối RabbitMQ
    mq = RabbitMQClient()
    mq.connect()

    # Khởi tạo AI Analyzer
    analyzer = VideoAnalyzer()

    # Định nghĩa hàm callback: "Khi nào có người thì gửi lên MQ"
    def on_event(event: dict):
        message = json.dumps(event)
        mq.publish(message)
        details = event['details']
        print(f"[+] Đã gửi sự kiện: ID_{details['track_id']} {details['class']} ({details['confidence']})")

    # Bắt đầu phân tích video
    try:
        analyzer.run(video_source=sample_video, on_event_callback=on_event)
    finally:
        mq.close()


if __name__ == "__main__":
    main()
