import json
import time
import pika
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer

# 1. Cấu hình các dịch vụ
RABBITMQ_HOST = 'localhost'
QUEUE_NAME = 'video_events'

POSTGRES_URL = "postgresql://admin:admin123@127.0.0.1:5433/evias_db"
QDRANT_URL = "http://localhost:6333"

# 2. Khởi tạo Database (PostgreSQL)
engine = create_engine(POSTGRES_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class VideoEvent(Base):
    __tablename__ = "video_events"
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.now)
    event_type = Column(String, index=True)
    camera_id = Column(String, index=True)
    class_name = Column(String)
    confidence = Column(Float)
    bbox = Column(JSON) # Lưu [x1, y1, x2, y2]

# Tạo bảng nếu chưa có
Base.metadata.create_all(bind=engine)

# 3. Khởi tạo Qdrant (Vector DB) & Embedding Model
print("[*] Đang tải mô hình Embedding (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
VECTOR_SIZE = 384 # Kích thước vector của MiniLM-L6-v2

print("[*] Đang kết nối Qdrant...")
qdrant = QdrantClient(url=QDRANT_URL)
COLLECTION_NAME = "video_events_vector"

# Tạo collection nếu chưa có
try:
    qdrant.get_collection(COLLECTION_NAME)
except Exception:
    print(f"[*] Đang tạo Qdrant collection mới: {COLLECTION_NAME}")
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

def process_message(ch, method, properties, body):
    """Hàm xử lý mỗi khi có sự kiện mới từ RabbitMQ"""
    try:
        # 1. Parse dữ liệu
        data = json.loads(body)
        timestamp_str = data['timestamp']
        dt_obj = datetime.fromisoformat(timestamp_str)
        
        class_name = data['details']['class']
        confidence = data['details']['confidence']
        bbox = data['details']['bounding_box']
        camera_id = data['camera_id']
        event_type = data['event_type']

        # 2. Lưu vào PostgreSQL
        db = SessionLocal()
        new_event = VideoEvent(
            timestamp=dt_obj,
            event_type=event_type,
            camera_id=camera_id,
            class_name=class_name,
            confidence=confidence,
            bbox=bbox
        )
        db.add(new_event)
        db.commit()
        db.refresh(new_event)
        db.close()

        # 3. Tạo Vector và lưu vào Qdrant
        # Tạo một câu mô tả ngữ nghĩa để nhúng (Embedding)
        text_desc = f"At {timestamp_str}, camera {camera_id} detected a {class_name}."
        vector = embed_model.encode(text_desc).tolist()

        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=new_event.id, # Dùng chung ID với Postgres để dễ tra cứu chéo
                    vector=vector,
                    payload={
                        "text": text_desc,
                        "class_name": class_name,
                        "camera_id": camera_id,
                        "timestamp": timestamp_str
                    }
                )
            ]
        )
        
        print(f"[+] Đã xử lý & lưu DB: Sự kiện {class_name} (ID: {new_event.id})")
        
        # Xác nhận đã xử lý xong tin nhắn
        ch.basic_ack(delivery_tag=method.delivery_tag)
        
    except Exception as e:
        print(f"[-] Lỗi khi xử lý tin nhắn: {e}")
        # Báo lỗi để RabbitMQ không xóa tin nhắn này (nếu muốn retry)
        # ch.basic_nack(delivery_tag=method.delivery_tag, requeue=True)

def start_worker():
    """Lắng nghe RabbitMQ liên tục"""
    print("[*] Đang kết nối RabbitMQ...")
    max_retries = 5
    for i in range(max_retries):
        try:
            credentials = pika.PlainCredentials('admin', 'admin123')
            parameters = pika.ConnectionParameters(RABBITMQ_HOST, 5672, '/', credentials)
            connection = pika.BlockingConnection(parameters)
            channel = connection.channel()
            
            channel.queue_declare(queue=QUEUE_NAME, durable=True)
            # Chỉ nhận 1 message mỗi lần để xử lý (tránh bị ngợp)
            channel.basic_qos(prefetch_count=1)
            
            channel.basic_consume(queue=QUEUE_NAME, on_message_callback=process_message)
            
            print("[*] Worker đang chạy. Chờ sự kiện mới...")
            channel.start_consuming()
            break
        except pika.exceptions.AMQPConnectionError:
            print(f"[-] Kết nối thất bại, thử lại lần {i+1}/{max_retries} sau 5 giây...")
            time.sleep(5)

if __name__ == "__main__":
    start_worker()
