import cv2
from backend.models.image_detector import ImageDetector


class VideoDetector:
    def __init__(self):
        self.image_detector = ImageDetector()

    def predict(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                "status": "Error",
                "message": "Unable to open video",
                "confidence": 0,
                "frames_analyzed": 0
            }

        probabilities = []
        frame_count = 0
        MAX_FRAMES = 50

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1
            # Analyze every 5th frame
            if frame_count % 5 != 0:
                continue

            try:
                result = self.image_detector.predict(frame)

                if "raw_probability" in result:
                    probabilities.append(result["raw_probability"])
                elif "score" in result:
                    probabilities.append(result["score"])

                # Cap applies regardless of which key the result used
                if len(probabilities) >= MAX_FRAMES:
                    break

            except Exception as e:
                print(f"Frame {frame_count} Error: {e}")
                continue

        cap.release()

        if len(probabilities) == 0:
            return {
                "status": "No Face Detected",
                "confidence": 0,
                "frames_analyzed": 0
            }

        avg_probability = sum(probabilities) / len(probabilities)
        prediction = "REAL" if avg_probability >= 0.5 else "FAKE"
        confidence = (
            avg_probability * 100
            if avg_probability >= 0.5
            else (1 - avg_probability) * 100
        )

        return {
            "status": prediction,
            "confidence": round(confidence, 2),
            "frames_analyzed": len(probabilities),
            "raw_probability": round(avg_probability, 4)
        }