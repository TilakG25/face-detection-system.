"""Face Detection System using Python and OpenCV.

Webcam:   python face_detect.py
On photo: python face_detect.py photo.jpg
Keys: s = save screenshot, q = quit
"""
import sys
import time

import cv2

# Ready-trained Haar Cascade face model that comes with OpenCV
face_model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(frame):
    """Draw a box around each face and return how many were found."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # helps in poor lighting
    faces =    face_model.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8, minSize=(100, 100))

    for x, y, w, h in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    return len(faces)


def run_photo(path):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Could not open image: {path}")
    print("Faces found:", detect_faces(frame))
    cv2.imwrite("result.jpg", frame)
    print("Saved result.jpg")


def run_webcam():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("No webcam found. Close other camera apps and try again.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read from the webcam.")
            break

        detect_faces(frame)
        cv2.imshow("Face Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            name = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(name, frame)
            print("Saved", name)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_photo(sys.argv[1])
    else:
        run_webcam()
