# vision/detector.py
# Module này chịu trách nhiệm TOÀN BỘ việc phân tích hình ảnh:
# - Đọc frame từ video/camera
# - Chạy YOLOv8 với Object Tracking (ByteTrack/BoTSORT)
# - Trả về danh sách các sự kiện đã phát hiện

# pyrefly: ignore [missing-import]
import cv2
import os
from datetime import datetime
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
from core.config import (
    YOLO_MODEL_PATH, TRACKER_TYPE, CONFIDENCE_THRESHOLD
)


class VideoAnalyzer:
    """
    Lớp phân tích video thông minh sử dụng YOLOv8 với Tracking.
    Thay vì chỉ phát hiện vật thể trong từng frame độc lập,
    Tracking cho phép theo dõi cùng một đối tượng qua nhiều frame
    bằng cách cấp cho họ một ID duy nhất (track_id).
    """

    def __init__(self):
        print(f"[*] Đang tải mô hình AI từ: {YOLO_MODEL_PATH}")
        try:
            self.model = YOLO(YOLO_MODEL_PATH)
        except Exception:
            # Fallback về model gốc nếu fine-tuned model không tồn tại
            print(f"[!] Không tìm thấy model custom, dùng yolov8n.pt")
            self.model = YOLO("yolov8n.pt")
        print("[*] Mô hình AI đã sẵn sàng.")

    def analyze_frame(self, frame, camera_id: str = "cam_01") -> list[dict]:
        """
        Phân tích một frame và trả về list các sự kiện phát hiện được.
        
        Args:
            frame: Khung hình ảnh từ OpenCV (numpy array).
            camera_id: ID của camera đang phân tích (dùng cho metadata).
        
        Returns:
            List các dict, mỗi dict là một sự kiện người được phát hiện.
        """
        # model.track(): Bật chế độ theo vết đối tượng qua nhiều frame.
        # persist=True: Giữ nguyên track_id xuyên suốt toàn bộ video (quan trọng!).
        results = self.model.track(
            frame, persist=True, tracker=TRACKER_TYPE, verbose=False
        )

        events = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                confidence = float(box.conf[0])

                # Lấy track_id. BoTSORT cần vài frame đầu để khởi động.
                track_id = int(box.id[0]) if box.id is not None else -1

                # Bộ lọc: Chỉ lấy class 0 (pedestrian) với độ tin cậy đủ cao
                if class_id == 0 and confidence > CONFIDENCE_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    event = {
                        "timestamp": datetime.now().isoformat(),
                        "event_type": "person_detected",
                        "camera_id": camera_id,
                        "details": {
                            "track_id": track_id,
                            "class": class_name,
                            "confidence": round(confidence, 2),
                            "bounding_box": [x1, y1, x2, y2]
                        }
                    }
                    events.append(event)

                    # Vẽ khung và track_id lên frame để visualize
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"ID_{track_id} {class_name} {confidence:.2f}"
                    cv2.putText(
                        frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )

        return events

    def run(self, video_source, on_event_callback, save_dataset: bool = False,
            dataset_dir: str = "dataset", max_save: int = 150):
        """
        Vòng lặp chính: Đọc video/camera, phân tích từng frame và gọi callback.

        Args:
            video_source: 0 (webcam) hoặc đường dẫn file video.
            on_event_callback: Hàm sẽ được gọi mỗi khi có sự kiện mới.
                               Signature: callback(event: dict)
            save_dataset: Nếu True, lưu ảnh để thu thập dữ liệu mới.
            dataset_dir: Thư mục lưu ảnh dataset.
            max_save: Số ảnh tối đa muốn lưu.
        """
        print(f"[*] Đang mở luồng video từ: {video_source}")
        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            print(f"[-] Lỗi: Không thể mở video source {video_source}")
            return

        if save_dataset:
            os.makedirs(dataset_dir, exist_ok=True)

        print("[*] Bắt đầu xử lý. Nhấn 'q' để thoát.")
        frame_count = 0
        saved_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[*] Hết video hoặc mất kết nối camera.")
                    break

                frame_count += 1
                # Tối ưu hiệu năng: Xử lý 1 trên mỗi 2 frame.
                # Lưu ý: Tracking cần đủ frame để khởi động và gán ID ổn định.
                # Nếu bỏ qua quá nhiều frame (mod 3+), tracker sẽ mất dấu đối tượng.
                if frame_count % 2 != 0:
                    continue

                # Thu thập dữ liệu nếu được bật
                if save_dataset and saved_count < max_save:
                    cv2.imwrite(f"{dataset_dir}/frame_{frame_count}.jpg", frame)
                    saved_count += 1

                # Phân tích frame và lấy danh sách sự kiện
                events = self.analyze_frame(frame)

                # Gọi callback cho mỗi sự kiện (ví dụ: gửi lên RabbitMQ)
                for event in events:
                    on_event_callback(event)

                cv2.imshow('EVIAS - CCTV Stream', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            print("[*] Đã dừng do người dùng (Ctrl+C).")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("[*] Đã dọn dẹp tài nguyên VideoAnalyzer.")
