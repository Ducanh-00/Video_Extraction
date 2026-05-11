# database/postgres_db.py
# Module này quản lý toàn bộ tương tác với PostgreSQL.
# Dùng SQLAlchemy ORM - thay vì viết SQL thuần, ta dùng Class Python để thao tác với bảng.

import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from core.config import POSTGRES_URL

# create_engine: Tạo "động cơ" kết nối đến DB. Pool_pre_ping kiểm tra kết nối còn sống không.
engine = create_engine(POSTGRES_URL, pool_pre_ping=True)

# SessionLocal: Factory để tạo ra các phiên làm việc (session) với DB.
# Mỗi request/message nên dùng 1 session riêng và đóng lại sau khi xong.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base: Lớp cha cho tất cả các Model (ánh xạ Python Class <-> SQL Table).
Base = declarative_base()


class VideoEvent(Base):
    """
    ORM Model ánh xạ với bảng 'video_events' trong PostgreSQL.
    Mỗi thuộc tính (Column) tương ứng với một cột trong bảng.
    """
    __tablename__ = "video_events"
    id         = Column(Integer, primary_key=True, index=True)
    timestamp  = Column(DateTime, default=datetime.now)
    event_type = Column(String, index=True)
    camera_id  = Column(String, index=True)
    track_id   = Column(Integer, nullable=True)  # ID Tracking của đối tượng
    class_name = Column(String)
    confidence = Column(Float)
    bbox       = Column(Text)  # Lưu [x1, y1, x2, y2] dưới dạng JSON string


def init_db():
    """Tạo tất cả các bảng trong DB nếu chưa tồn tại (Idempotent - an toàn khi gọi nhiều lần)."""
    Base.metadata.create_all(bind=engine)
    print("[*] PostgreSQL database đã sẵn sàng.")


def save_event(event_data: dict) -> VideoEvent:
    """
    Lưu một sự kiện vào PostgreSQL và trả về object vừa lưu (kèm ID được gán).
    
    Args:
        event_data: Dict chứa thông tin sự kiện từ RabbitMQ.
    
    Returns:
        VideoEvent: Object đã được lưu vào DB (có trường .id).
    """
    db = SessionLocal()
    try:
        details = event_data.get('details', {})
        new_event = VideoEvent(
            timestamp=datetime.fromisoformat(event_data['timestamp']),
            event_type=event_data['event_type'],
            camera_id=event_data['camera_id'],
            track_id=details.get('track_id', -1),
            class_name=details.get('class', 'unknown'),
            confidence=details.get('confidence', 0.0),
            bbox=json.dumps(details.get('bounding_box', []))  # Serialize list -> string
        )
        db.add(new_event)
        db.commit()
        db.refresh(new_event)  # Tải lại object để lấy ID được DB gán
        return new_event
    finally:
        db.close()  # Luôn đóng session dù có lỗi hay không
