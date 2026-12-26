import cv2
import numpy as np

SIZE = 224

def preprocess(gray, clahe=True):
    """Grayscale X-ray -> 224x224x3 float image (0..255). Used by training AND the app."""
    g = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return np.repeat(g[..., None], 3, axis=2).astype("float32")
