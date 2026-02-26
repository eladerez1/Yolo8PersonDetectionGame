# Person Detection with YOLO Nano

This program uses YOLO Nano to detect persons from a USB camera and displays bounding boxes in real-time.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python person_detector.py
```

## Controls

- Press `q` to quit the program

## Features

- Real-time person detection using YOLOv8 Nano
- Displays bounding boxes around detected persons
- Shows confidence scores for each detection
- Optimized for speed with YOLO Nano model

## Notes

- The program uses camera index 0 by default (usually the built-in or first USB camera)
- If you have multiple cameras, you can change the camera index in the code
- The YOLOv8 Nano model will be automatically downloaded on first run
