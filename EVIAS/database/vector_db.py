# database/vector_db.py
# Module này quản lý toàn bộ tương tác với Qdrant (Vector Database).
# Chức năng chính: Chuyển đổi dữ liệu text thành Vector (Embedding)
# và lưu vào Qdrant để phục vụ tìm kiếm ngữ nghĩa (Semantic Search).
# Đây là nền tảng bắt buộc để xây dựng RAG Chatbot ở Phase 2.

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer
from core.config import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION,
    EMBEDDING_MODEL, EMBEDDING_DIM
)


class VectorStore:
    """
    Lớp đóng gói toàn bộ logic Vector Database:
    1. Kết nối Qdrant
    2. Tạo Collection (tương đương Table trong SQL)
    3. Tạo Embedding (chuyển text -> vector số thực)
    4. Lưu và Tìm kiếm ngữ nghĩa
    """

    def __init__(self):
        print(f"[*] Đang tải Embedding Model: {EMBEDDING_MODEL}")
        # SentenceTransformer: Model NLP chuyển câu văn -> vector 384 chiều.
        # Các câu có nghĩa giống nhau sẽ có vector gần nhau trong không gian vector.
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL)

        print(f"[*] Đang kết nối Qdrant tại {QDRANT_HOST}:{QDRANT_PORT}...")
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._ensure_collection()
        print("[*] Vector Database đã sẵn sàng.")

    def _ensure_collection(self):
        """
        Tạo Collection trong Qdrant nếu chưa tồn tại.
        Distance.COSINE: Đo độ tương đồng bằng góc giữa 2 vector (phù hợp cho text).
        """
        try:
            self.client.get_collection(QDRANT_COLLECTION)
            print(f"[*] Collection '{QDRANT_COLLECTION}' đã tồn tại.")
        except Exception:
            print(f"[*] Đang tạo Qdrant collection mới: {QDRANT_COLLECTION}")
            self.client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM,
                    distance=Distance.COSINE
                )
            )

    def save_event(self, event_id: int, event_data: dict):
        """
        Lưu một sự kiện vào Vector DB.
        
        Quy trình:
        1. Tạo câu mô tả ngữ nghĩa từ dữ liệu sự kiện.
        2. Dùng SentenceTransformer để chuyển câu đó thành vector số thực.
        3. Lưu vector và metadata vào Qdrant dưới ID trùng với Postgres.
        
        Args:
            event_id: ID từ PostgreSQL - dùng chung để tra cứu chéo sau này.
            event_data: Dict chứa thông tin sự kiện.
        """
        details = event_data.get('details', {})
        # Tạo câu mô tả ngữ nghĩa - câu này càng súc tích càng tốt cho Embedding
        text_desc = (
            f"At {event_data['timestamp']}, "
            f"camera {event_data['camera_id']} detected a {details.get('class', 'unknown')} "
            f"with track ID {details.get('track_id', -1)}."
        )

        # Chuyển câu văn thành vector (mảng 384 số thực)
        vector = self.embed_model.encode(text_desc).tolist()

        # Lưu vào Qdrant. upsert = update + insert (nếu ID đã tồn tại thì cập nhật)
        self.client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                PointStruct(
                    id=event_id,
                    vector=vector,
                    # Payload là metadata đi kèm với vector, dùng để filter sau tìm kiếm
                    payload={
                        "text": text_desc,
                        "class_name": details.get('class'),
                        "camera_id": event_data['camera_id'],
                        "track_id": details.get('track_id'),
                        "timestamp": event_data['timestamp']
                    }
                )
            ]
        )

    def search(self, query_text: str, top_k: int = 5) -> list:
        """
        Tìm kiếm ngữ nghĩa (Semantic Search) - Nền tảng của RAG Chatbot Phase 2.
        
        Thay vì tìm từ khóa chính xác, hàm này tìm các sự kiện có
        **ngữ nghĩa gần nhất** với câu hỏi của người dùng.
        
        Args:
            query_text: Câu hỏi của người dùng. VD: "Ai đi lảng vảng lúc 2 giờ sáng?"
            top_k: Số kết quả trả về.
        
        Returns:
            List các sự kiện phù hợp nhất.
        """
        query_vector = self.embed_model.encode(query_text).tolist()
        
        # In newer versions of qdrant-client, search() is replaced by query_points()
        response = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            limit=top_k
        )
        return response.points
