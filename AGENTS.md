# Video Extraction Project — Quy tắc & Hướng dẫn

## Tổng quan dự án
Tool phân tích video YouTube kết hợp Vision AI + Transcript.
- **Backend:** FastAPI + Python
- **AI Provider:** Alibaba DashScope (Qwen-VL-Max cho Vision, Qwen-Plus cho text)
- **Frontend (sắp làm):** Next.js

## Cấu trúc thư mục
```
backend/
├── app/
│   ├── config.py            # Pydantic settings, đọc .env
│   ├── models.py            # Pydantic schemas cho API
│   └── services/
│       ├── youtube.py       # extract_video_id, get_transcript, get_video_metadata, extract_frames
│       ├── vision.py        # describe_frame, analyze_frames, analyze_video_context
│       └── summarizer.py    # stream_summary (SSE streaming)
└── test_youtube.py          # Script test từng service độc lập
```

## Quy tắc code
- Luôn dùng `async/await` cho các hàm gọi API ngoài
- Không hardcode API key, luôn dùng `settings.DASHSCOPE_API_KEY`
- Sử dụng `asyncio.gather` khi các task có thể chạy song song
- Giải phóng resource: luôn gọi `cap.release()` sau khi dùng OpenCV

## Cấu hình DashScope (quan trọng)
```python
import dashscope
dashscope.api_key = settings.DASHSCOPE_API_KEY
dashscope.base_http_api_url = 'https://dashscope-intl.aliyuncs.com/api/v1'  # Bắt buộc, endpoint quốc tế
```
- Vision model: `qwen-vl-max`
- Text model: `qwen-plus`

## Quyết định kỹ thuật đã chốt
- **Frame extraction:** yt-dlp lấy stream URL → OpenCV đọc trực tiếp (không tải video về máy)
- **Video analysis:** gửi TẤT CẢ frames + metadata + transcript trong 1 lần gọi AI (holistic)
- **Output structure:** 5 section cố định:
  1. 📌 TÓM TẮT NHANH
  2. 🕐 PHÂN TÍCH THEO THỜI GIAN (có timestamp)
  3. 🔍 DỮ LIỆU KỸ THUẬT (objects, màu sắc, chuyển động)
  4. 📈 XU HƯỚNG CẢM XÚC
  5. 🎯 PHÂN TÍCH SÂU (Thực tế vs Suy luận)
  6. 💬 KẾT LUẬN
  - 🔗 ĐỐI CHIẾU LỜI & HÀNH ĐỘNG — chỉ xuất hiện khi video có transcript

## Lỗi đã gặp & cách fix
| Lỗi | Nguyên nhân | Fix |
|-----|-------------|-----|
| `InvalidApiKey` | Thiếu international endpoint | Set `dashscope.base_http_api_url` |
| `extrac_video_id` | Typo tên hàm | Đúng là `extract_video_id` |
| `ffmpeg not found` | Chưa cài | `winget install ffmpeg` |
| `No JS runtime` | Thiếu Deno | `winget install DenoLand.Deno` |
| Key bị truncate | Copy thiếu ký tự | Kiểm tra bằng `print(len(key))` |

## Test
```bash
cd backend
venv\Scripts\activate
python test_youtube.py
# Chọn 4: Test Context Analysis (option đầy đủ nhất)
```
