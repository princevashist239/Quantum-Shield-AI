from fastapi import APIRouter
import cv2

from backend.models.image_detector import ImageDetector

router = APIRouter(
    prefix="/webcam",
    tags=["Webcam Detection"]
)

# Load the same detector used by image detection
detector = ImageDetector()


@router.get("/start")
def start_webcam():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return {
            "error": "Webcam not found"
        }

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        result = detector.predict(frame)

        label = result["status"]
        score = result["score"]

        color = (0, 255, 0)

        if label == "FAKE":
            color = (0, 0, 255)

        elif label == "No Face Detected":
            color = (0, 255, 255)

        cv2.putText(
            frame,
            f"{label} ({score:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.imshow(
            "DeepShield AI Webcam",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    return {
        "message": "Webcam session ended"
    }