# app/main.py
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.models import SummarizeRequest
from app.services.youtube import extract_video_id, get_transcript, get_video_metadata, extract_frames
from app.services.vision import analyze_video_context

app = FastAPI(
    title="YouTube Video Analyzer API",
    description="Phân tích video YouTube bằng Vision AI + Transcript",
    version="1.0.0",
)

# CORS — cho phép Next.js frontend gọi vào
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "message": "YouTube Analyzer API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/v1/analyze")
async def analyze_video(request: SummarizeRequest):
    """
    Endpoint chính: nhận YouTube URL, trả về phân tích đầy đủ.
    
    Flow:
    1. Extract video ID từ URL
    2. Song song: lấy metadata + transcript + frames (asyncio.gather)
    3. Gửi tất cả lên Vision AI để phân tích ngữ cảnh
    4. Trả về kết quả
    """
    try:
        # Bước 1: Extract video ID
        video_id = extract_video_id(request.url)
        if not video_id:
            raise HTTPException(status_code=400, detail="URL YouTube không hợp lệ")

        # Bước 2: Chạy song song metadata + transcript + frames
        # asyncio.gather giúp 3 task này chạy cùng lúc thay vì tuần tự
        # → Tiết kiệm thời gian đáng kể
        metadata, transcript, frames = await asyncio.gather(
            asyncio.to_thread(get_video_metadata, request.url),
            asyncio.to_thread(get_transcript, video_id),
            asyncio.to_thread(extract_frames, request.url, request.num_frames),
        )

        if not frames:
            raise HTTPException(
                status_code=422,
                detail="Không thể trích xuất khung hình từ video này"
            )

        # Bước 3: Phân tích ngữ cảnh toàn video
        analysis = await asyncio.to_thread(
            analyze_video_context, frames, transcript, metadata
        )

        return {
            "video_id": video_id,
            "metadata": {
                "title": metadata.get("title"),
                "channel": metadata.get("channel"),
                "duration": metadata.get("duration_label"),
                "view_count": metadata.get("view_count"),
            },
            "frames_analyzed": len(frames),
            "has_transcript": transcript is not None,
            "analysis": analysis,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi server: {str(e)}")


@app.post("/api/v1/analyze/stream")
async def analyze_video_stream(request: SummarizeRequest):
    """
    Endpoint streaming: trả về kết quả dần dần qua SSE.
    Frontend dùng EventSource để nhận từng chunk.
    
    Dùng khi muốn UX tốt hơn — người dùng thấy kết quả ngay
    thay vì chờ 20-30 giây rồi mới hiện ra một lúc.
    """
    async def event_generator():
        try:
            video_id = extract_video_id(request.url)

            # Thông báo tiến trình cho frontend
            yield "data: {\"status\": \"Đang lấy thông tin video...\"}\n\n"

            metadata, transcript, frames = await asyncio.gather(
                asyncio.to_thread(get_video_metadata, request.url),
                asyncio.to_thread(get_transcript, video_id),
                asyncio.to_thread(extract_frames, request.url, request.num_frames),
            )

            yield f"data: {{\"status\": \"Đã lấy {len(frames)} khung hình, đang phân tích...\"}}\n\n"

            analysis = await asyncio.to_thread(
                analyze_video_context, frames, transcript, metadata
            )

            # Gửi kết quả cuối
            import json
            result = json.dumps({
                "done": True,
                "video_id": video_id,
                "title": metadata.get("title"),
                "analysis": analysis,
            }, ensure_ascii=False)
            yield f"data: {result}\n\n"

        except Exception as e:
            import json
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
