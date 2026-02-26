import cv2
import time

print("Testing available cameras...")

for i in range(6):
    print(f"\n=== Testing /dev/video{i} ===")
    cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print(f"  Cannot open video{i}")
        continue
    
    # Get camera properties
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"  Opened: {width}x{height} @ {fps} fps")
    
    # Try to read a few frames
    for j in range(5):
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"  Frame {j+1}: OK - Shape {frame.shape}")
            if j == 0:
                # Save first frame
                cv2.imwrite(f'/home/elad.e@uveye.local/Dev/Yuval/test_frame_video{i}.jpg', frame)
                print(f"  Saved test frame to test_frame_video{i}.jpg")
        else:
            print(f"  Frame {j+1}: FAILED")
        time.sleep(0.1)
    
    cap.release()

print("\nTest complete! Check the saved test_frame_video*.jpg files")
