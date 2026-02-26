import cv2
from ultralytics import YOLO
import numpy as np
import os
import time
import random
import urllib.request

# Ensure display is properly set for X11
os.environ['QT_QPA_PLATFORM'] = 'xcb'

# Download and load fruit images
def download_fruit_images():
    fruits_dir = '/home/elad.e@uveye.local/Dev/Yuval/fruit_images'
    os.makedirs(fruits_dir, exist_ok=True)
    
    fruit_urls = {
        'apple': 'https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f34e.png',
        'banana': 'https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f34c.png',
        'orange': 'https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f34a.png',
        'grape': 'https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f347.png',
        'watermelon': 'https://raw.githubusercontent.com/twitter/twemoji/master/assets/72x72/1f349.png'
    }
    
    fruit_images = {}
    for name, url in fruit_urls.items():
        filepath = os.path.join(fruits_dir, f'{name}.png')
        if not os.path.exists(filepath):
            try:
                print(f"Downloading {name} image...")
                urllib.request.urlretrieve(url, filepath)
            except Exception as e:
                print(f"Failed to download {name}: {e}")
                continue
        
        # Load image with alpha channel
        img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if img is not None:
            fruit_images[name] = img
        else:
            print(f"Failed to load {name} image")
    
    return fruit_images

FRUIT_IMAGES = download_fruit_images()

# Fruit class
class Fruit:
    def __init__(self, x, y, fruit_type):
        self.x = x
        self.y = y
        self.speed = random.randint(5, 10)  # Faster speed
        self.size = 30
        self.fruit_type = fruit_type
        # Fruit emojis/colors
        self.fruits = {
            'apple': ((0, 0, 255), '🍎'),
            'banana': ((0, 255, 255), '🍌'),
            'orange': ((0, 165, 255), '🍊'),
            'grape': ((128, 0, 128), '🍇'),
            'watermelon': ((0, 255, 0), '🍉')
        }
        self.color = self.fruits[fruit_type][0]
        
    def update(self):
        self.y += self.speed
        
    def draw(self, frame):
        x, y = int(self.x), int(self.y)
        
        # Use actual fruit image if available
        if self.fruit_type in FRUIT_IMAGES:
            img = FRUIT_IMAGES[self.fruit_type]
            
            # Resize to fruit size
            size = self.size * 2
            img_resized = cv2.resize(img, (size, size))
            
            # Calculate position
            x1 = max(0, x - size // 2)
            y1 = max(0, y - size // 2)
            x2 = min(frame.shape[1], x1 + size)
            y2 = min(frame.shape[0], y1 + size)
            
            # Adjust if goes out of bounds
            img_x1 = 0 if x - size // 2 >= 0 else size // 2 - x
            img_y1 = 0 if y - size // 2 >= 0 else size // 2 - y
            img_x2 = img_x1 + (x2 - x1)
            img_y2 = img_y1 + (y2 - y1)
            
            # Check if image has alpha channel
            if img_resized.shape[2] == 4:
                # Extract alpha channel and ensure correct shape
                alpha_channel = img_resized[img_y1:img_y2, img_x1:img_x2, 3] / 255.0
                alpha = alpha_channel[:, :]
                
                # Get the region of interest
                roi = frame[y1:y2, x1:x2]
                img_rgb = img_resized[img_y1:img_y2, img_x1:img_x2, :3]
                
                # Make sure shapes match
                if roi.shape[:2] == img_rgb.shape[:2] == alpha.shape:
                    # Overlay using alpha blending
                    for c in range(3):
                        roi[:, :, c] = (
                            alpha * img_rgb[:, :, c] +
                            (1 - alpha) * roi[:, :, c]
                        )
                    frame[y1:y2, x1:x2] = roi
            else:
                # No alpha channel, just overlay
                frame[y1:y2, x1:x2] = img_resized[img_y1:img_y2, img_x1:img_x2, :3]
        else:
            # Fallback to colored circle
            cv2.circle(frame, (x, y), self.size, self.color, -1)
            cv2.circle(frame, (x, y), self.size, (255, 255, 255), 2)
        
    def is_off_screen(self, height):
        return self.y > height + self.size

def main():
    print("Loading YOLO Nano Segmentation model...")
    print("This may take 30-60 seconds on first run...")
    
    # Load YOLO Nano segmentation model
    model = YOLO('yolov8n-seg.pt')  # yolov8n-seg = YOLO Nano Segmentation
    print("Model loaded successfully!")
    
    # Open camera (try different indices)
    print("\nOpening camera...")
    cap = None
    for cam_idx in [0, 1, 2, 4]:
        print(f"Trying camera {cam_idx}...")
        cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            print(f"Successfully opened camera {cam_idx}")
            break
        cap.release()
    
    if cap is None or not cap.isOpened():
        print("Error: Could not open any camera!")
        return
    
    # Set camera properties for normal daylight viewing
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)  # Auto exposure mode (3 = auto)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 0)  # Reset brightness
    cap.set(cv2.CAP_PROP_CONTRAST, 32)  # Default contrast
    cap.set(cv2.CAP_PROP_SATURATION, 64)  # Default saturation
    
    # Test frame read
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        print("Error: Camera opened but cannot read frames!")
        cap.release()
        return
    
    print(f"Camera working! Resolution: {test_frame.shape[1]}x{test_frame.shape[0]}")
    print("\nStarting detection...")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    fps = 0
    prev_time = time.time()
    score = 0
    fruits = []
    fruit_types = ['apple', 'banana', 'orange', 'grape', 'watermelon']
    
    # Spawn fruit timer
    last_fruit_spawn = time.time()
    fruit_spawn_interval = 1.5  # seconds
    
    # Create full screen window
    window_name = 'Person Detection - YOLO Nano'
    cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    while True:
        # Calculate FPS
        current_time = time.time()
        time_delta = current_time - prev_time
        if time_delta > 0:
            fps = 1.0 / time_delta
        prev_time = current_time
        
        # Spawn new fruit
        if current_time - last_fruit_spawn > fruit_spawn_interval:
            x_pos = random.randint(50, test_frame.shape[1] - 50)
            fruit_type = random.choice(fruit_types)
            fruits.append(Fruit(x_pos, -30, fruit_type))
            last_fruit_spawn = current_time
        
        # Read frame from camera
        ret, frame = cap.read()
        
        if not ret or frame is None:
            print(f"Error: Could not read frame {frame_count}")
            break
        
        frame_count += 1
        
        # Run YOLO detection
        results = model(frame, verbose=False)
        
        # Combined mask for all persons (for collision detection)
        combined_person_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        
        # Process results
        for result in results:
            boxes = result.boxes
            masks = result.masks  # Get segmentation masks
            
            if masks is not None:
                # Get masks data
                masks_data = masks.data.cpu().numpy()
                
                # Filter for person class (class 0 in COCO dataset)
                for i, box in enumerate(boxes):
                    cls = int(box.cls[0])
                    
                    # Get confidence score
                    confidence = float(box.conf[0])
                    
                    # Check if detected object is a person (class 0) with confidence > 0.7
                    if cls == 0 and confidence > 0.7:
                        
                        # Get the mask for this person
                        mask = masks_data[i]
                        
                        # Resize mask to frame size if needed
                        if mask.shape != frame.shape[:2]:
                            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                        
                        # Apply mask
                        mask_binary = (mask > 0.5).astype(np.uint8)
                        
                        # Add to combined mask for collision detection
                        combined_person_mask = cv2.bitwise_or(combined_person_mask, mask_binary)
                        
                        # Draw contour around the person for visibility
                        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(frame, contours, -1, (0, 255, 0), 3)
        
        # Flip the frame horizontally (mirror effect) - BEFORE adding text
        frame = cv2.flip(frame, 1)
        
        # Also flip the person mask for correct collision detection
        combined_person_mask = cv2.flip(combined_person_mask, 1)
        
        # Update and draw fruits, check collisions
        fruits_to_remove = []
        for fruit in fruits:
            fruit.update()
            
            # Check collision with person mask
            fruit_x, fruit_y = int(fruit.x), int(fruit.y)
            if 0 <= fruit_x < frame.shape[1] and 0 <= fruit_y < frame.shape[0]:
                # Check if fruit center is inside person mask
                if combined_person_mask[fruit_y, fruit_x] > 0:
                    score += 10
                    fruits_to_remove.append(fruit)
                    continue
            
            # Remove if off screen
            if fruit.is_off_screen(frame.shape[0]):
                fruits_to_remove.append(fruit)
            else:
                fruit.draw(frame)
        
        # Remove caught/missed fruits
        for fruit in fruits_to_remove:
            fruits.remove(fruit)
        
        # Add FPS counter (top left)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Add frame counter (top left, below FPS)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add SCORE (top right corner)
        score_text = f"SCORE: {score}"
        text_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        score_x = frame.shape[1] - text_size[0] - 10
        cv2.putText(frame, score_text, (score_x, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        # Display the frame
        cv2.imshow(window_name, frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Program terminated.")


if __name__ == "__main__":
    main()
