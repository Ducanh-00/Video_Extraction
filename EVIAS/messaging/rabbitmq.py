# messaging/rabbitmq.py
# Module này chịu trách nhiệm TOÀN BỘ việc kết nối và giao tiếp với RabbitMQ.
# Các module khác chỉ cần import class này mà không cần biết RabbitMQ hoạt động như thế nào.

import pika
import time
from core.config import (
    RABBITMQ_HOST, RABBITMQ_PORT, RABBITMQ_USER, RABBITMQ_PASS, QUEUE_NAME
)


class RabbitMQClient:
    """
    Lớp đóng gói (Encapsulate) toàn bộ logic kết nối RabbitMQ.
    Hỗ trợ cả vai trò Publisher (producer) và Consumer (worker).
    """

    def __init__(self):
        self.connection = None
        self.channel = None

    def connect(self, max_retries: int = 5):
        """
        Kết nối vào RabbitMQ với cơ chế tự thử lại (Retry Logic).
        Khai báo Queue với durable=True để queue không bị mất khi RabbitMQ restart.
        """
        print(f"[*] Đang kết nối tới RabbitMQ tại {RABBITMQ_HOST}:{RABBITMQ_PORT}...")
        for i in range(max_retries):
            try:
                credentials = pika.PlainCredentials(RABBITMQ_USER, RABBITMQ_PASS)
                parameters = pika.ConnectionParameters(
                    RABBITMQ_HOST, RABBITMQ_PORT, '/', credentials
                )
                self.connection = pika.BlockingConnection(parameters)
                self.channel = self.connection.channel()
                # durable=True: Queue tồn tại kể cả khi RabbitMQ bị restart
                self.channel.queue_declare(queue=QUEUE_NAME, durable=True)
                print("[*] Kết nối RabbitMQ thành công.")
                return
            except pika.exceptions.AMQPConnectionError:
                print(f"[-] Kết nối thất bại, thử lại lần {i+1}/{max_retries} sau 5 giây...")
                time.sleep(5)
        raise Exception("Không thể kết nối RabbitMQ sau nhiều lần thử.")

    def publish(self, message: str):
        """
        Gửi (Publish) một message dạng chuỗi JSON vào Queue.
        delivery_mode=2 đảm bảo message không bị mất kể cả khi RabbitMQ crash.
        """
        self.channel.basic_publish(
            exchange='',
            routing_key=QUEUE_NAME,
            body=message,
            properties=pika.BasicProperties(delivery_mode=2)
        )

    def consume(self, callback, prefetch_count: int = 1):
        """
        Bắt đầu lắng nghe Queue và gọi hàm callback mỗi khi có message mới.
        prefetch_count=1: Chỉ nhận 1 message tại một thời điểm, tránh bị quá tải.
        """
        self.channel.basic_qos(prefetch_count=prefetch_count)
        self.channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback)
        print("[*] Worker đang chạy. Chờ sự kiện mới...")
        self.channel.start_consuming()

    def close(self):
        """Đóng kết nối một cách an toàn."""
        if self.connection and not self.connection.is_closed:
            self.connection.close()
            print("[*] Đã đóng kết nối RabbitMQ.")
