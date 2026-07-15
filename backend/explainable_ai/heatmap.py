import cv2
import numpy as np

def apply_gradcam(
    original_image,
    cam_mask
):

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam_mask),
        cv2.COLORMAP_JET
    )

    heatmap = np.float32(
        heatmap
    ) / 255

    original_image = np.float32(
        original_image
    ) / 255

    result = heatmap + original_image

    result = result / np.max(
        result
    )

    return np.uint8(
        255 * result
    )