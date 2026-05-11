# app/services/vision.py
import dashscope
from dashscope import MultiModalConversation
from app.config import settings

# Set API key cho dashscope SDK
dashscope.api_key = settings.DASHSCOPE_API_KEY
dashscope.base_http_api_url = 'https://dashscope-intl.aliyuncs.com/api/v1'  # Endpoint quốc tế


def describe_frame(base64_image: str, timestamp_label: str) -> str:
    """Gửi 1 khung hình lên AI và nhận mô tả"""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Tại thời điểm {timestamp_label} trong video, hãy mô tả ngắn gọn bằng tiếng Việt: người trong video đang làm gì? Có vật dụng/đồ vật gì xuất hiện?",
                },
                {
                    "type": "image",
                    "image": f"data:image/jpeg;base64,{base64_image}",
                },
            ],
        }
    ]

    response = MultiModalConversation.call(
        model=settings.ALIBABA_VISION_MODEL,
        messages=messages,
    )

    if response.status_code == 200:
        return response.output.choices[0].message.content[0]["text"]
    else:
        raise ValueError(f"Vision API error: {response.code} - {response.message}")


def analyze_frames(frames: list[dict]) -> str:
    """Gửi N khung hình cùng lúc lên AI để tóm tắt video."""
    content = [
        {
            "type": "text",
            "text": (
                "Bạn là AI video analyst. Dựa vào các khung hình bên dưới, hãy viết "
                "một bản tóm tắt nội dung video bằng tiếng Việt. Nêu rõ: người đang "
                "làm gì, hoạt động chính theo trình tự thời gian, đồ vật/bối cảnh xuất hiện."
            ),
        }
    ]

    for frame in frames:
        content.append(
            {
                "type": "image",
                "image": f"data:image/jpeg;base64,{frame['base64_image']}",
            }
        )

    messages = [{"role": "user", "content": content}]

    response = MultiModalConversation.call(
        model=settings.ALIBABA_VISION_MODEL,
        messages=messages,
    )

    if response.status_code == 200:
        return response.output.choices[0].message.content[0]["text"]
    else:
        raise ValueError(f"Vision API error: {response.code} - {response.message}")


def analyze_video_context(
    frames: list[dict],
    transcript: str | None = None,
    metadata: dict | None = None,
) -> str:
    """
    Phân tích toàn bộ video theo ngữ cảnh (context-aware).
    Kết hợp: metadata + transcript + frames → phân tích sâu.
    """

    # Phần metadata — quan trọng nhất để AI hiểu đúng video
    if metadata:
        metadata_section = f"""
THÔNG TIN VIDEO:
- Tiêu đề: {metadata.get('title', 'Không rõ')}
- Kênh: {metadata.get('channel', 'Không rõ')}
- Thời lượng: {metadata.get('duration_label', 'Không rõ')}
- Ngày đăng: {metadata.get('upload_date', 'Không rõ')}
- Lượt xem: {metadata.get('view_count', 0):,}
- Tags: {', '.join(metadata.get('tags', [])) or 'Không có'}
- Mô tả: {metadata.get('description', 'Không có mô tả')}
"""
    else:
        metadata_section = "THÔNG TIN VIDEO: Không có metadata."

    transcript_section = f"""
LỜI THOẠI / PHỤ ĐỀ:
{transcript}
""" if transcript else "LỜI THOẠI: Không có phụ đề."

    # Section đối chiếu lời nói & hành động — chỉ thêm khi có transcript
    speech_action_section = """
---
## 🔗 ĐỐI CHIẾU LỜI NÓI & HÀNH ĐỘNG
(Đối chiếu giữa những gì được nói/hát với những gì thể hiện qua hành động tại các timestamp)
- [timestamp]: Lời: "..." | Hành động quan sát được: ... | Nhận xét: ...
""" if transcript else ""

    system_prompt = f"""Bạn là chuyên gia phân tích video chuyên nghiệp. Bạn có đầy đủ thông tin sau:

{metadata_section}
{transcript_section}

Bạn sẽ nhận được {len(frames)} khung hình trích xuất theo thứ tự thời gian (mỗi khung có nhãn timestamp).

**QUAN TRỌNG:**
- Phân tích dựa trên {len(frames)} khung hình tiêu biểu được trích xuất tự động, KHÔNG phải phân tích từng giây liên tục. Thứ tự khung hình phản ánh mốc thời gian, không nhất thiết là cảnh mở đầu thực tế của video.
- Chỉ mô tả những gì THỰC SỰ thấy trong ảnh, không suy đoán về cảnh không có trong ảnh
- Khi đề cập đến hành động/sự kiện, gắn timestamp cụ thể từ khung hình
- Tách biệt rõ ràng: THỰC TẾ (thấy trong ảnh) vs SUY LUẬN (từ metadata/kiến thức)

Hãy viết bản phân tích theo đúng cấu trúc sau:

---
## 📌 TÓM TẮT NHANH
(3-5 gạch đầu dòng, mỗi dòng tối đa 15 từ)
- ...

---
## 🕐 PHÂN TÍCH THEO THỜI GIAN
(Dựa ĐÚNG theo timestamp của từng khung hình được cung cấp)
- [timestamp]: **[Thực tế]** Mô tả chính xác những gì thấy trong frame
- [timestamp]: **[Thực tế]** ...

---
## 🔍 DỮ LIỆU KỸ THUẬT
- **Nhân vật xuất hiện:** Liệt kê (VD: 1 nam, 2 nữ, ...)
- **Đồ vật nhận diện được:** (VD: micro, trống, bàn bar, ...)
- **Bối cảnh/Địa điểm:** (VD: sân khấu, đường phố, phòng bar)
- **Cường độ chuyển động:** Tĩnh / Trung bình / Sôi động
- **Tông màu chủ đạo:** (VD: ấm - vàng cam, lạnh - xanh xám)

---
## 📈 XU HƯỚNG CẢM XÚC
(Quan sát sự thay đổi cảm xúc qua các frame, ghi "Không đủ dữ liệu" nếu không xác định được)
Đầu video → Giữa → Cuối: [cảm xúc] → [cảm xúc] → [cảm xúc]
Giải thích ngắn: ...
{speech_action_section}
---
## 🎯 PHÂN TÍCH SÂU
**[THỰC TẾ - từ hình ảnh + transcript]**
Diễn biến và cảm xúc thực sự quan sát được...

**[SUY LUẬN - từ metadata + kiến thức]**
Ý nghĩa, bối cảnh văn hóa, thông điệp sâu xa...

---
## 💬 KẾT LUẬN
Thông điệp chính trong 2-3 câu.
---"""

    content = [{"type": "text", "text": system_prompt}]

    for i, frame in enumerate(frames):
        content.append({
            "type": "text",
            "text": f"[Khung hình {i+1}/{len(frames)} - {frame['timestamp_label']}]"
        })
        content.append({
            "type": "image",
            "image": f"data:image/jpeg;base64,{frame['base64_image']}",
        })

    messages = [{"role": "user", "content": content}]

    response = MultiModalConversation.call(
        model=settings.ALIBABA_VISION_MODEL,
        messages=messages,
    )

    if response.status_code == 200:
        return response.output.choices[0].message.content[0]["text"]
    else:
        raise ValueError(f"Vision API error: {response.code} - {response.message}")
