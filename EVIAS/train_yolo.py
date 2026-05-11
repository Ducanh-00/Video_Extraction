# pyrefly: ignore [missing-import]
from ultralytics import YOLO

if __name__ == "__main__":
    # Bước 1: Load lại chính model best.pt đã train lần trước để TIẼP TỤC cải thiện
    # (Khác biệt then chốt: dùng best.pt thay vì yolov8n.pt)
    print("[*] Đang tải model đã fine-tune (evias_custom_model-2)...")
    model = YOLO(r"runs\detect\evias_custom_model-2\weights\best.pt")

    # Bước 2: Bắt đầu quá trình Fine-tuning (Huấn luyện)
    print("[*] Bắt đầu quá trình huấn luyện (Training)...")

    # LƯU Ý QUAN TRỌNG:
    # Bạn cần trỏ đường dẫn 'data' tới file data.yaml nằm trong thư mục bạn vừa tải từ Roboflow về.
    # Ví dụ: data='custom_dataset/data.yaml'

    results = model.train(
        data="custom_dataset/data.yaml",  # Đổi tên thư mục này nếu bạn giải nén ra tên khác
        epochs=100,  # Số vòng lặp học (Để 30 cho nhanh, thực tế nên > 100)
        imgsz=640,  # Kích thước ảnh chuẩn của YOLO
        batch=8,  # Card 8GB VRAM thì để batch=8 hoặc 16 để không bị tràn RAM
        device=0,
        lr0=0.001,  # Learning rate nhỏ hơn = học cẩn thận hơn
        augment=True,  # Bật augmentation: tự động lật/xoay/đổi màu ảnh
        mosaic=1.0,
        # pretrained=True bắt buộc khi load từ best.pt để giữ lại kiến thức đã học
        pretrained=True,
        name="evias_v3",  # Lưu thành version 3, giữ nguyên v2 để so sánh
    )

    print("[+] Quá trình huấn luyện hoàn tất!")
    print(
        "[+] Model tốt nhất (v3) đã được lưu tại: runs/detect/evias_v3/weights/best.pt"
    )
