"""Loading images and splitting them into train / validation / test sets."""
import os

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from .constants import CLASSES, IMAGE_EXTENSIONS, DEFAULT_SEED


def load_images(data_dir, img_size):
    """Load every image under ``data_dir/<Class>/``, resized to ``img_size`` x ``img_size``.

    Returns ``(X, y)``: float32 pixel values in [0, 255] and integer labels (index into CLASSES).
    """
    paths, labels = [], []
    for k, c in enumerate(CLASSES):
        d = os.path.join(data_dir, c)
        for n in sorted(os.listdir(d)):
            if n.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(d, n))
                labels.append(k)
    X = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR), dtype=np.float32)
        for p in paths
    ])
    return X, np.array(labels)


def load_split(data_dir, img_size, seed=DEFAULT_SEED):
    """Stratified, fixed 70% train / 15% validation / 15% test split.

    Returns ``(X_train, y_train), (X_val, y_val), (X_test, y_test)``.
    """
    X, y = load_images(data_dir, img_size)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te)
