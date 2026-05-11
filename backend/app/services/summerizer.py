# app/services/summarizer.py
from typing import AsyncGenerator
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from app.config import settings


async def stream_summary(
    transcript: str, frame_descriptions: list
) -> AsyncGenerator[str, None]:
    """Generator async - stream từng chunk text về frontend"""

    # Khởi tạo chat model (LLM text, không phải Vision)
    chat = ChatTongyi(
        model=settings.ALIBABA_CHAT_MODEL,
        dashscope_api_key=settings.DASHSCOPE_API_KEY,
        temperature=0.5,
        streaming=True,
    )

    prompt = f"""
    Dưới đây là thông tin về một video YouTube:
    
    PHỤ ĐỀ (lời nói trong video):
    {transcript or "Không có phụ đề"}
    
    MÔ TẢ HÌNH ẢNH THEO TỪNG THỜI ĐIỂM:
    {chr(10).join([f"- {d['timestamp_label']}: {d['description']}" for d in frame_descriptions])}
    
    Hãy tổng hợp thành một bài tóm tắt hoàn chỉnh bằng tiếng Việt, bao gồm:
    1. Nội dung chính của video
    2. Các hoạt động/hành động nổi bật theo timeline
    3. Kết luận/thông điệp chính
    """

    # Stream từng token về frontend
    for chunk in chat.stream(prompt):
        yield chunk.content
