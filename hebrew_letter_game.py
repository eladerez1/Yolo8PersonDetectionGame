import cv2
from ultralytics import YOLO
import numpy as np
import os
import time
import random
from PIL import Image, ImageDraw, ImageFont
import urllib.request

# Ensure display is properly set for X11
os.environ['QT_QPA_PLATFORM'] = 'xcb'

# Hebrew letters (aleph-bet)
HEBREW_LETTERS = [
    'א', 'ב', 'ג', 'ד', 'ה', 'ו', 'ז', 'ח', 'ט', 'י',
    'כ', 'ל', 'מ', 'נ', 'ס', 'ע', 'פ', 'צ', 'ק', 'ר',
    'ש', 'ת'
]

# Function to render Hebrew text using PIL
def create_hebrew_image(text, font_size=80):
    """Create an image with Hebrew text using PIL"""
    # Try to use a font that supports Hebrew
    try:
        # Try common Hebrew fonts on Linux
        font_paths = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',
        ]
        font = None
        for font_path in font_paths:
            if os.path.exists(font_path):
                font = ImageFont.truetype(font_path, font_size)
                break
        if font is None:
            font = ImageFont.load_default()
    except:
        font = ImageFont.load_default()
    
    # Use fixed size for all letters to prevent stretching - smaller for less white space
    fixed_width = 90
    fixed_height = 90
    
    # Create image with white background
    img = Image.new('RGBA', (fixed_width, fixed_height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Get text bounding box to center it
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Center the text in the fixed-size image
    text_x = (fixed_width - text_width) // 2 - bbox[0]
    text_y = (fixed_height - text_height) // 2 - bbox[1]
    
    # Draw text in red
    draw.text((text_x, text_y), text, font=font, fill=(0, 0, 255, 255))
    
    # Convert PIL image to OpenCV format
    cv_image = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    
    return cv_image

# Letter class
class Letter:
    def __init__(self, x, y, letter):
        self.x = x
        self.y = y
        self.speed = random.randint(3, 7)
        self.letter = letter
        self.size = 40  # Font size
        # Create image for this letter
        self.image = create_hebrew_image(letter, font_size=80)
        
    def update(self):
        self.y += self.speed
        
    def draw(self, frame):
        x, y = int(self.x), int(self.y)
        
        # Get image dimensions
        img_height, img_width = self.image.shape[:2]
        
        # Calculate position (centered on x, y)
        x1 = max(0, x - img_width // 2)
        y1 = max(0, y - img_height // 2)
        x2 = min(frame.shape[1], x1 + img_width)
        y2 = min(frame.shape[0], y1 + img_height)
        
        # Adjust if goes out of bounds
        img_x1 = 0 if x - img_width // 2 >= 0 else img_width // 2 - x
        img_y1 = 0 if y - img_height // 2 >= 0 else img_height // 2 - y
        img_x2 = img_x1 + (x2 - x1)
        img_y2 = img_y1 + (y2 - y1)
        
        # Check if image has alpha channel
        if self.image.shape[2] == 4:
            # Extract alpha channel
            alpha_channel = self.image[img_y1:img_y2, img_x1:img_x2, 3] / 255.0
            
            # Get the region of interest
            roi = frame[y1:y2, x1:x2]
            img_rgb = self.image[img_y1:img_y2, img_x1:img_x2, :3]
            
            # Make sure shapes match
            if roi.shape[:2] == img_rgb.shape[:2] == alpha_channel.shape:
                # Overlay using alpha blending
                for c in range(3):
                    roi[:, :, c] = (
                        alpha_channel * img_rgb[:, :, c] +
                        (1 - alpha_channel) * roi[:, :, c]
                    )
                frame[y1:y2, x1:x2] = roi
        else:
            # No alpha channel, just overlay
            frame[y1:y2, x1:x2] = self.image[img_y1:img_y2, img_x1:img_x2, :3]
        
    def is_off_screen(self, height):
        return self.y > height + 50

def main():
    print("Loading YOLO Nano Segmentation model...")
    print("This may take 30-60 seconds on first run...")
    
    # Load YOLO Nano segmentation model
    model = YOLO('yolov8n-seg.pt')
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
    print("\nStarting game...")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    fps = 0
    prev_time = time.time()
    collected_word = ""
    letters = []
    
    # Spawn letter timer
    last_letter_spawn = time.time()
    letter_spawn_interval = 1.5  # seconds
    
    # Create full screen window
    window_name = 'Hebrew Letter Game'
    cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    while True:
        # Calculate FPS
        current_time = time.time()
        time_delta = current_time - prev_time
        if time_delta > 0:
            fps = 1.0 / time_delta
        prev_time = current_time
        
        # Spawn new letter
        if current_time - last_letter_spawn > letter_spawn_interval:
            x_pos = random.randint(100, test_frame.shape[1] - 100)
            letter = random.choice(HEBREW_LETTERS)
            letters.append(Letter(x_pos, -50, letter))
            last_letter_spawn = current_time
        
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
        
        # Update and draw letters, check collisions
        letters_to_remove = []
        for letter in letters:
            letter.update()
            
            # Check collision with person mask
            letter_x, letter_y = int(letter.x), int(letter.y)
            if 0 <= letter_x < frame.shape[1] and 0 <= letter_y < frame.shape[0]:
                # Check if letter center is inside person mask
                if combined_person_mask[letter_y, letter_x] > 0:
                    collected_word += letter.letter
                    letters_to_remove.append(letter)
                    continue
            
            # Remove if off screen
            if letter.is_off_screen(frame.shape[0]):
                letters_to_remove.append(letter)
            else:
                letter.draw(frame)
        
        # Remove caught/missed letters
        for letter in letters_to_remove:
            letters.remove(letter)
        
        # Add FPS counter (top left)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Draw the collected word at the bottom of the screen
        if collected_word:
            # Create image for the word using PIL
            word_image = create_hebrew_image(collected_word, font_size=120)
            word_height, word_width = word_image.shape[:2]
            
            # Center the word at the bottom
            word_x = (frame.shape[1] - word_width) // 2
            word_y = frame.shape[0] - word_height - 30
            
            # Make sure it fits on screen
            if word_x >= 0 and word_y >= 0 and word_x + word_width <= frame.shape[1]:
                # Draw black background
                padding = 20
                cv2.rectangle(frame,
                             (word_x - padding, word_y - padding),
                             (word_x + word_width + padding, word_y + word_height + padding),
                             (0, 0, 0), -1)
                
                # Overlay the word image
                if word_image.shape[2] == 4:
                    alpha_channel = word_image[:, :, 3] / 255.0
                    roi = frame[word_y:word_y + word_height, word_x:word_x + word_width]
                    img_rgb = word_image[:, :, :3]
                    
                    if roi.shape[:2] == img_rgb.shape[:2] == alpha_channel.shape:
                        for c in range(3):
                            roi[:, :, c] = (
                                alpha_channel * img_rgb[:, :, c] +
                                (1 - alpha_channel) * roi[:, :, c]
                            )
                        frame[word_y:word_y + word_height, word_x:word_x + word_width] = roi
                else:
                    frame[word_y:word_y + word_height, word_x:word_x + word_width] = word_image[:, :, :3]
        
        # Display the frame
        cv2.imshow(window_name, frame)
        
        # Break loop on 'q' key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):  # Press 'c' to clear the word
            collected_word = ""
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Program terminated.")
    print(f"Final word: {collected_word}")


if __name__ == "__main__":
    main()
