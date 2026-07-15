import cv2
import numpy as np
from skimage.feature import local_binary_pattern

class FeatureExtractor:

    def extract_lbp(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        lbp = local_binary_pattern(
            gray,
            P=8,
            R=1,
            method="uniform"
        )

        hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, 11),
            range=(0, 10)
        )

        hist = hist.astype("float")
        hist /= (
            hist.sum() + 1e-6
        )

        return hist

    def extract_texture_score(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        return float(
            np.var(gray)
        )

    def extract_edge_density(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            100,
            200
        )

        density = (
            np.sum(edges > 0)
            / edges.size
        )

        return float(density)