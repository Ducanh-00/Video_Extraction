"""
Test nhanh các chức năng đọc video YouTube.
Chạy: python test_youtube.py
"""
import sys
import os

# Thêm thư mục backend vào Python path để import được app.*
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Cần có file .env trong thư mục backend
from dotenv import load_dotenv
load_dotenv()

from app.services.youtube import extract_video_id, get_transcript, extract_frames

# ============================================================
# Đổi URL này thành video bạn muốn test
TEST_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
# ============================================================

def test_extract_id():
    print("\n" + "="*50)
    print("TEST 1: extract_video_id")
    print("="*50)
    
    test_cases = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ&t=30s",
    ]
    
    for url in test_cases:
        video_id = extract_video_id(url)
        status = "✅" if video_id == "dQw4w9WgXcQ" else "❌"
        print(f"{status} {url}")
        print(f"   → ID: {video_id}")

def test_transcript():
    print("\n" + "="*50)
    print("TEST 2: get_transcript")
    print("="*50)
    
    video_id = extract_video_id(TEST_URL)
    print(f"Video ID: {video_id}")
    print("Đang lấy phụ đề...")
    
    transcript = get_transcript(video_id, language="vi")
    
    if transcript:
        print(f"✅ Lấy được phụ đề! ({len(transcript)} ký tự)")
        print(f"Đoạn đầu: {transcript[:200]}...")
    else:
        print("⚠️  Video không có phụ đề tiếng Việt/Anh")

def test_extract_frames():
    print("\n" + "="*50)
    print("TEST 3: extract_frames")
    print("="*50)
    print(f"Đang trích xuất 3 khung hình từ: {TEST_URL}")
    print("(Chờ vài giây...)")
    
    frames = extract_frames(TEST_URL, num_frames=3)
    
    if frames:
        print(f"✅ Trích xuất được {len(frames)} khung hình!")
        for f in frames:
            print(f"  - [{f['timestamp_label']}] base64 length: {len(f['base64_image'])} chars")
    else:
        print("❌ Không lấy được frame nào")
    
    return frames  # Trả về để test_vision dùng lại

def test_vision():
    print("\n" + "="*50)
    print("TEST 4: Vision AI - mô tả khung hình")
    print("="*50)
    
    from app.services.vision import describe_frame
    
    print("Đang lấy 3 khung hình...")
    frames = extract_frames(TEST_URL, num_frames=3)
    
    if not frames:
        print("❌ Không lấy được frame để test")
        return
    
    for frame in frames:
        print(f"\nĐang gửi frame [{frame['timestamp_label']}] lên Qwen-VL-Max...")
        description = describe_frame(frame['base64_image'], frame['timestamp_label'])
        print(f"✅ [{frame['timestamp_label']}] AI mô tả:")
        print(f"   {description}")


def test_context_analysis():
    print("\n" + "="*50)
    print("TEST 5: Context Analysis - Hiểu ngữ cảnh toàn video")
    print("="*50)

    from app.services.vision import analyze_video_context
    from app.services.youtube import get_video_metadata

    # 1. Lấy metadata (tiêu đề, mô tả, tags...)
    print("Đang lấy metadata video...")
    metadata = get_video_metadata(TEST_URL)
    print(f"✅ Tiêu đề: {metadata['title']}")
    print(f"   Kênh: {metadata['channel']} | Thời lượng: {metadata['duration_label']}")
    print(f"   Tags: {', '.join(metadata['tags'][:5]) or 'Không có'}")

    # 2. Lấy transcript
    video_id = extract_video_id(TEST_URL)
    transcript = get_transcript(video_id)
    print(f"✅ Phụ đề: {'Có' if transcript else 'Không có'}")

    # 3. Lấy frames
    print("Đang trích xuất 6 khung hình...")
    frames = extract_frames(TEST_URL, num_frames=6)
    print(f"✅ Trích xuất được {len(frames)} khung hình")

    # 4. Gửi tất cả lên AI
    print("\nĐang phân tích ngữ cảnh toàn video...\n")
    analysis = analyze_video_context(frames, transcript, metadata)

    print("✅ Kết quả phân tích:")
    print("-" * 50)
    print(analysis)
    print("-" * 50)



if __name__ == "__main__":
    print("🚀 Bắt đầu test YouTube services...")
    
    test_extract_id()
    
    print("\n" + "="*50)
    print("Bạn muốn test gì tiếp?")
    print("1. Test lấy phụ đề (transcript)")
    print("2. Test trích xuất khung hình (frames)")
    print("3. Test Vision AI - mô tả từng frame riêng lẻ")
    print("4. Test Context Analysis - hiểu ngữ cảnh toàn video ⭐")
    print("5. Test tất cả")
    print("q. Thoát")
    
    choice = input("\nNhập lựa chọn: ").strip()
    
    if choice == "1":
        test_transcript()
    elif choice == "2":
        test_extract_frames()
    elif choice == "3":
        test_vision()
    elif choice == "4":
        test_context_analysis()
    elif choice == "5":
        test_transcript()
        test_extract_frames()
        test_vision()
        test_context_analysis()
    
    print("\n✨ Test hoàn tất!")


