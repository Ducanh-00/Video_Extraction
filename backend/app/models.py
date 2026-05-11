from pydantic import BaseModel, HttpUrl
from typing import Optional, List


class SummarizeRequest(BaseModel):
    url: str                    # YouTube URL
    num_frames: int = 6         # Số frame trích xuất (default 6)
    language: str = "vi"        # Ngôn ngữ transcript ưu tiên


class FrameAnalysis(BaseModel):
    timestamp: float
    timestamp_label: str
    description: str


class VideoMetadata(BaseModel):
    title: str
    channel: str
    duration: str
    view_count: int


class AnalyzeResponse(BaseModel):
    video_id: str
    metadata: VideoMetadata
    frames_analyzed: int
    has_transcript: bool
    analysis: str
