import os

from explainable_ai.gradcam import DeepfakeGradCAM


cam = DeepfakeGradCAM()

# Put a test image inside backend folder
IMAGE_PATH = "test.jpg"

OUTPUT_PATH = "heatmap.jpg"

if not os.path.exists(IMAGE_PATH):

    print(
        f"Error: {IMAGE_PATH} not found."
    )

    print(
        "Place a face image named test.jpg inside the backend folder."
    )

else:

    result = cam.generate(
        IMAGE_PATH,
        OUTPUT_PATH
    )

    print(
        f"Heatmap generated successfully: {result}"
    )