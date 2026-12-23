# Face Detection System

Detects and counts human faces from a webcam or a photo.

**Technologies:** Python, OpenCV, Computer Vision

## Install
    python -m pip install -r requirements.txt

## Run
    python face_detect.py              # live webcam
    python face_detect.py photo.jpg    # a photo, saves result.jpg

In the webcam window: `s` saves a screenshot, `q` quits.

## How it works
1. Read a frame from the camera.
2. Convert it to grayscale and balance the brightness.
3. The Haar Cascade model searches the image for face patterns at different sizes.
4. Draw a box around each face and show the count.

## Limitations
Works best with front-facing, well-lit faces. It detects faces but does not recognise who they are.
