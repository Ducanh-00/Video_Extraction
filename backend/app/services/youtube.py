import yt_dlp

# pyrefly: ignore [missing-import]
import cv2
import os
import base64

# pyrefly: ignore [missing-import]
from youtube_transcript_api import YouTubeTranscriptApi

# pyrefly: ignore [missing-import]
from youtube_transcript_api.formatters import TextFormatter
from urllib.parse import urlparse, parse_qs


def extract_video_id(url: str) -> str:
    """Trích xuất video ID từ nhiều dạng URL khác nhau"""
    parsed = urlparse(url)

    if parsed.netloc == "youtu.be":
        return parsed.path.lstrip("/")

    if "youtube.com" in parsed.netloc:
        params = parse_qs(parsed.query)
        return params.get("v", [None])[0]

    raise ValueError("URL không hợp lệ :{url}")


def get_transcript(video_id: str, language: str = "vi") -> str:
    """Lấy phụ đề video, fallback sang tiếng Anh nếu không có tiếng Việt"""
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(
            video_id, languages=[language, "en"]
        )
        formatter = TextFormatter()
        return formatter.format_transcript(transcript_list)
    except Exception:
        return None


def get_video_metadata(video_url: str) -> dict:
    """
    Lấy metadata đầy đủ của video: tiêu đề, mô tả, kênh, tags, thời lượng.
    
    Đây là thông tin QUAN TRỌNG NHẤT để AI phân tích đúng chiều sâu.
    Ví dụ: Biết tên bài hát "Never Gonna Give You Up" → AI có thể nói về
    Rickrolling, năm phát hành, tâm trạng bài hát mà không cần đoán từ frames.
    """
    ydl_opts = {"quiet": True, "skip_download": True}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)

    # Cắt description nếu quá dài (tránh vượt token limit)
    description = info.get("description", "") or ""
    if len(description) > 1000:
        description = description[:1000] + "..."

    return {
        "title": info.get("title", "Không rõ tiêu đề"),
        "channel": info.get("uploader", "Không rõ kênh"),
        "duration_seconds": info.get("duration", 0),
        "duration_label": _format_duration(info.get("duration", 0)),
        "view_count": info.get("view_count", 0),
        "upload_date": info.get("upload_date", ""),   # "19870801"
        "tags": info.get("tags", [])[:10],             # Tối đa 10 tags
        "description": description,
        "categories": info.get("categories", []),
    }


def _format_duration(seconds: int) -> str:
    """Convert số giây sang chuỗi HH:MM:SS hoặc MM:SS"""
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def extract_frames(video_url: str, num_frames: int = 10) -> list[dict]:
    """
    Tải video và trích xuất N khung hình đại diện.
    Trả về list các dict: {timestamp, timestamp_label, base64_image}
    """

    # Bước 1: Dùng yt-dlp lấy URL stream thực (không tải về máy)
    ydl_opts = {
        # Ưu tiên 720p, nếu không có thì lấy cái nào tốt nhất dưới 720p
        "format": "best[height<=720][height>=360]",
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
        stream_url = info["url"]
        duration = info["duration"]  # Tổng số giây của video

    # Bước 2: OpenCV đọc video trực tiếp từ URL stream
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise RuntimeError("Không thể mở video")

    # Bước 3: Tính timestamps đều nhau
    # VD: video 100 giây, 10 frames → [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
    timestamps = [duration * (i + 0.5) / num_frames for i in range(num_frames)]

    frames = []

    for ts in timestamps:
        # Bước 4: Seek đến đúng vị trí (đơn vị: milliseconds)
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        success, frame = cap.read()

        if not success:
            continue

        # Bước 5: Convert frame sang base64
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        base64_image = base64.b64encode(buffer).decode("utf-8")

        # Format timestamp thành "MM:SS" để hiển thị
        minutes = int(ts) // 60
        seconds = int(ts) % 60
        timestamp_label = f"{minutes:02d}:{seconds:02d}"

        frames.append(
            {
                "timestamp": ts,
                "timestamp_label": timestamp_label,
                "base64_image": base64_image,
            }
        )

    cap.release()  # Quan trọng: giải phóng resource
    return frames
