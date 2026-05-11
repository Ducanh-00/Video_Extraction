import json
from langchain.tools import tool
from database.postgres_db import SessionLocal, VideoEvent
from database.vector_db import VectorStore
from sqlalchemy import func, distinct

# Initialize VectorStore for semantic search
vector_db = VectorStore()


@tool
def get_total_event_count() -> str:
    """Returns the total number of recorded events (person detections) in the database."""
    session = SessionLocal()
    try:
        count = session.query(func.count(VideoEvent.id)).scalar()
        return f"The total number of recorded events is: {count}"
    finally:
        session.close()


@tool
def get_unique_people_count() -> str:
    """
    TRIGGER WHEN: User asks about unique people, how many people, number of distinct individuals.
    PURPOSE: Returns the count of unique people (based on Track ID) that appeared in the camera video.
    """
    session = SessionLocal()
    try:
        # Filter out ID = -1 as it represents unstable tracking
        count = (
            session.query(func.count(distinct(VideoEvent.track_id)))
            .filter(VideoEvent.track_id != -1)
            .scalar()
        )
        return f"The number of unique people that appeared is: {count}"
    finally:
        session.close()

@tool
def search_events_by_description(query: str) -> str:
    """
    Search for events based on natural language description. 
    Example: 'Find a person wearing a red shirt' or 'Pedestrian during daytime'.
    """
    results = vector_db.search(query, top_k=3)
    if not results:
        return "No events found matching the description."
    
    formatted_results = []
    for res in results:
        # Qdrant returns ScoredPoint objects, the metadata is in the 'payload' dict
        payload = res.payload
        formatted_results.append(
            f"- Timestamp: {payload.get('timestamp')}, Camera: {payload.get('camera_id')}, "
            f"Class: {payload.get('class_name')}, Track ID: {payload.get('track_id')}"
        )
    return "Found events:\n" + "\n".join(formatted_results)