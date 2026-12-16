"""Kaydedilmiş bir modelle tablet görsellerinin sınıfını tahmin eder.

Örnek:
    python tahmin_et.py tablet1.png tablet2.png
    python tahmin_et.py --model models/cnn_64.keras tablet.png
"""
import os
import argparse

import numpy as np
from PIL import Image
import tensorflow as tf

# Eğitimdeki sınıf sırasıyla aynı olmalı (sentez_veri_seti_2.py: CLASSES)
CLASSES = ["Normal", "Cracked", "Chipped", "Discolored", "Speckled"]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser(description="Kaydedilmiş modelle tablet görsellerini sınıflandırır.")
    p.add_argument("images", nargs="+", help="Sınıflandırılacak görsel dosyaları")
    p.add_argument("--model", default=os.path.join(SCRIPT_DIR, "models", "cnn_224.keras"),
                   help="Model dosyası (varsayılan: models/cnn_224.keras)")
    args = p.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model bulunamadı: {args.model}\n"
                         "Önce sentez_veri_seti_2.py ile modeli eğitin.")

    model = tf.keras.models.load_model(args.model)
    size = model.input_shape[1]  # model hangi çözünürlükle eğitildiyse o boyuta getirilir

    X = np.stack([
        np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
        for path in args.images
    ])
    probs = model.predict(X, verbose=0)

    print(f"Model: {args.model} ({size}x{size})")
    for path, pr in zip(args.images, probs):
        k = int(np.argmax(pr))
        print(f"{path}: {CLASSES[k]} (%{pr[k] * 100:.1f})")


if __name__ == "__main__":
    main()
