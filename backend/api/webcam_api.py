from fastapi import APIRouter
import cv2

from backend.models.image_detector import ImageDetector


router = APIRouter(
    prefix="/webcam",
    tags=["Webcam Detection"]
)

detector = ImageDetector()


@router.get("/start")
def start_webcam():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return {
            "status": "error",
            "message": "Webcam not found"
        }

    frame_counter = 0
    status = "INITIALIZING"
    score = 0.0
    color = (255, 255, 255)

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_counter += 1

            # Analyze every 3rd frame for better performance
            if frame_counter % 3 == 0:

                result = detector.predict(frame)

                status = result.get(
                    "status",
                    "UNKNOWN"
                )

                score = result.get(
                    "score",
                    0.0
                )

                if status == "FAKE":
                    color = (0, 0, 255)

                elif status == "REAL":
                    color = (0, 255, 0)

                else:
                    color = (0, 255, 255)

            confidence = score * 100

            cv2.putText(
                frame,
                f"{status} | {confidence:.2f}%",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "DeepShield Webcam Scanner",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

    return {
        "status": "success",
        "message": "Webcam session ended",
        "frames_processed": frame_counter
    }