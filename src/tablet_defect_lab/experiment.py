"""Train and evaluate the CNN at one input resolution."""
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

from .constants import CLASSES, DEFAULT_SEED
from .data import load_split
from .model import build_cnn
from . import plots


def run_experiment(img_size, data_dir, out_dir, epochs=150, batch_size=16, seed=DEFAULT_SEED,
                   save_model=True, use_saved=False, show=False):
    """Train (or load) the CNN for ``img_size``, evaluate it on the test set and save figures.

    Writes ``confusion_matrix_<size>.png`` and ``misclassified_<size>.png`` to ``out_dir`` and,
    unless ``save_model=False``, the model to ``out_dir/models/cnn_<size>.keras``.
    Returns a dict with ``img_size``, ``accuracy``, ``macro_f1``, ``weighted_f1`` and ``cm``.
    """
    print(f"\n================ RESOLUTION: {img_size}x{img_size} ================")
    tf.keras.utils.set_random_seed(seed)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = load_split(data_dir, img_size, seed)
    print(f"Split: {len(y_tr)} train / {len(y_val)} validation / {len(y_te)} test images")

    model_dir = os.path.join(out_dir, "models")
    model_path = os.path.join(model_dir, f"cnn_{img_size}.keras")
    if use_saved and os.path.exists(model_path):
        print("Using saved model:", model_path)
        model = tf.keras.models.load_model(model_path)
    else:
        model = build_cnn(img_size, num_classes=len(CLASSES))
        cbs = [
            callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
        ]
        model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=cbs,
            verbose=2,
        )
        if save_model:
            os.makedirs(model_dir, exist_ok=True)
            model.save(model_path)
            print("Saved model:", model_path)

    y_true = y_te
    y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n[{img_size}x{img_size}] Test accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"[{img_size}x{img_size}] Macro F1      : {macro_f1:.4f}")
    print(f"[{img_size}x{img_size}] Weighted F1   : {weighted_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    plots.save_misclassified(X_te, y_true, y_pred, img_size,
                             os.path.join(out_dir, f"misclassified_{img_size}.png"), show=show)
    plots.save_confusion_matrix(cm, img_size, macro_f1,
                                os.path.join(out_dir, f"confusion_matrix_{img_size}.png"), show=show)

    return {
        "img_size": img_size,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cm": cm,
    }
