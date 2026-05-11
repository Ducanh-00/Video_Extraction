# main_worker.py
# Entry Point của luồng LƯU TRỮ DỮ LIỆU.
# File này CỰC KỲ NGẮN GỌN vì mọi logic đã được tách vào các module riêng.
# Nhiệm vụ duy nhất: "Kết nối" RabbitMQClient với PostgreSQL và Qdrant.

import json

from messaging.rabbitmq import RabbitMQClient
from database.postgres_db import init_db, save_event as pg_save
from database.vector_db import VectorStore


def main():
    # Khởi tạo các kết nối DB
    init_db()
    vector_store = VectorStore()

    # Khởi tạo RabbitMQ Consumer
    mq = RabbitMQClient()
    mq.connect()

    # Định nghĩa hàm xử lý mỗi message nhận được từ Queue
    def process_message(ch, method, properties, body):
        try:
            event_data = json.loads(body)

            # Bước 1: Lưu vào PostgreSQL (Relational DB - structured data)
            saved_event = pg_save(event_data)

            # Bước 2: Lưu vào Qdrant (Vector DB - semantic search)
            # Dùng chung ID với Postgres để tra cứu chéo dễ dàng
            vector_store.save_event(
                event_id=saved_event.id,
                event_data=event_data
            )

            details = event_data.get('details', {})
            print(
                f"[+] Đã lưu DB: {details.get('class')} "
                f"ID_{details.get('track_id')} (PG_ID: {saved_event.id})"
            )

            # Xác nhận với RabbitMQ rằng message đã được xử lý thành công
            ch.basic_ack(delivery_tag=method.delivery_tag)

        except Exception as e:
            print(f"[-] Lỗi khi xử lý tin nhắn: {e}")
            # Không ack -> RabbitMQ sẽ giữ lại message để retry

    # Bắt đầu lắng nghe Queue
    mq.consume(callback=process_message)


if __name__ == "__main__":
    main()
