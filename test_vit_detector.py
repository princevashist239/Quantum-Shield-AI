import cv2

from backend.models.vit_detector import ViTImageDetector

detector = ViTImageDetector()

print("ViT Detector Loaded")

image = cv2.imread("backend/test.jpg")

score = detector.predict(image)

print("Score:", score)