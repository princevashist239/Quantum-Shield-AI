from mtcnn import MTCNN

detector = MTCNN()

def extract_faces(frame):
    if frame is None:
        return []
    faces = detector.detect_faces(frame)
    return faces