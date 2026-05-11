# core/config.py
# Đây là "bảng điều khiển" trung tâm của toàn bộ hệ thống EVIAS.
# Mọi hằng số cấu hình đều được khai báo tại đây.

# ----- Cấu hình RabbitMQ -----
RABBITMQ_HOST = 'localhost'
RABBITMQ_PORT = 5672
RABBITMQ_USER = 'admin'
RABBITMQ_PASS = 'admin123'
QUEUE_NAME = 'video_events'

# ----- Cấu hình Database (PostgreSQL) -----
# Port 5433 vì chúng ta đã đổi trong docker-compose để tránh xung đột
POSTGRES_URL = "postgresql://admin:admin123@127.0.0.1:5433/evias_db"

# ----- Cấu hình Vector Database (Qdrant) -----
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION = "evias_events"

# ----- Cấu hình Model AI -----
# Trỏ đến model đã fine-tune của bạn. Nếu muốn test nhanh, có thể đổi về "yolov8n.pt"
YOLO_MODEL_PATH = r"runs\detect\evias_v3\weights\best.pt"
# YOLO_MODEL_PATH = "yolov8n.pt"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ----- Cấu hình Tracking -----
TRACKER_TYPE = "botsort.yaml"
# Ngưỡng tin cậy: Model custom được train trên góc camera top-down trong phòng.
# Với video mẫu góc ngang ngoài đường, confidence sẽ thấp hơn (~0.25-0.35).
# Khi deploy trên camera thực tế cùng góc với training data, có thể tăng lên 0.5+
CONFIDENCE_THRESHOLD = 0.25
