"""Classify images with a saved model."""
import numpy as np
import tensorflow as tf
from PIL import Image

from .constants import CLASSES


def predict_images(model_path, image_paths):
    """Classify ``image_paths`` with the model at ``model_path``.

    Images are resized to the resolution the model was trained on.
    Returns a list of ``(path, predicted_class, probability)`` tuples.
    """
    model = tf.keras.models.load_model(model_path)
    size = model.input_shape[1]
    X = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
        for p in image_paths
    ])
    probs = model.predict(X, verbose=0)
    results = []
    for path, pr in zip(image_paths, probs):
        k = int(np.argmax(pr))
        results.append((path, CLASSES[k], float(pr[k])))
    return results
