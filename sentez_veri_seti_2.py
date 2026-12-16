import os
import json
import shutil
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(
        description="Tablet kusur sınıflandırma: aynı CNN'i farklı çözünürlüklerde eğitip karşılaştırır.")
    p.add_argument("--sizes", type=int, nargs="+", default=[224, 64],
                   help="Denenecek giriş çözünürlükleri (varsayılan: 224 64)")
    p.add_argument("--epochs", type=int, default=150, help="En fazla epoch sayısı (varsayılan: 150)")
    p.add_argument("--batch-size", type=int, default=16, help="Yığın boyutu (varsayılan: 16)")
    p.add_argument("--images-per-class", type=int, default=200,
                   help="Sentetik veri üretilirse sınıf başına görsel sayısı (varsayılan: 200)")
    p.add_argument("--seed", type=int, default=42, help="Rastgele tohum (varsayılan: 42)")
    p.add_argument("--data-dir", default=os.path.join(SCRIPT_DIR, "dataset"),
                   help="Veri klasörü (varsayılan: ./dataset)")
    p.add_argument("--out-dir", default=SCRIPT_DIR,
                   help="Görsellerin ve modellerin kaydedileceği klasör (varsayılan: betiğin klasörü)")
    p.add_argument("--no-show", action="store_true",
                   help="Grafik penceresi açma; grafikleri yalnızca PNG olarak kaydet")
    p.add_argument("--no-save-model", action="store_true", help="Eğitilen modelleri kaydetme")
    p.add_argument("--use-saved", action="store_true",
                   help="Kaydedilmiş model varsa eğitmek yerine onu kullan")
    return p.parse_args()


ARGS = parse_args()

import numpy as np
import matplotlib
if ARGS.no_show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFilter
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

# Tekrarlanabilirlik için sabit tohum
SEED = ARGS.seed
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

CLASSES = ["Normal", "Cracked", "Chipped", "Discolored", "Speckled"]
DATA_DIR = os.path.abspath(ARGS.data_dir)
OUT_DIR = os.path.abspath(ARGS.out_dir)
MODEL_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)
USE_SYNTHETIC_IF_MISSING = True  # Gerçek veri klasörün yoksa True kalsın
IMAGES_PER_CLASS = ARGS.images_per_class
SYNTH_VERSION = 2  # Üreteç değişince eski sentetik veri otomatik yenilenir
MARKER = os.path.join(DATA_DIR, ".synthetic.json")


# ---------------------------------------------------------------------------
# 1) Sentetik veri seti
#    Eski üreteç 4 sınıfta 60 kez birebir aynı görseli üretiyordu; test kümesi
#    eğitim kümesinin kopyası oluyordu. Yeni üreteçte her görsel farklıdır.
# ---------------------------------------------------------------------------
def _tablet_image(cls, rng, size=224):
    bg = tuple(int(c) for c in np.clip(np.array([242, 240, 235]) + rng.integers(-12, 13, 3), 0, 255))
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # Tablet konumu, boyutu ve rengi her görselde değişir
    r = int(rng.integers(62, 82))
    cx = int(size / 2 + rng.integers(-14, 15))
    cy = int(size / 2 + rng.integers(-14, 15))
    ry = int(r * rng.uniform(0.85, 1.0))  # hafif oval
    base = np.array([225, 232, 240]) + rng.integers(-10, 11, 3)
    if cls == "Discolored":
        # Sarımsı/kahverengimsi renk bozulması (yoğunluğu değişken)
        tint = np.array([210, 195, 145]) + rng.integers(-15, 16, 3)
        mix = rng.uniform(0.6, 1.0)
        base = base * (1 - mix) + tint * mix
    base = tuple(int(c) for c in np.clip(base, 0, 255))
    outline = tuple(int(c) for c in np.clip(np.array([140, 145, 150]) + rng.integers(-15, 16, 3), 0, 255))
    box = [cx - r, cy - ry, cx + r, cy + ry]
    draw.ellipse(box, fill=base, outline=outline, width=int(rng.integers(2, 4)))

    if cls == "Cracked":
        # Tabletin içinden geçen rastgele kırık çizgili çatlak
        ang = rng.uniform(0, np.pi)
        L = r * rng.uniform(0.9, 1.5)
        n = int(rng.integers(4, 7))
        pts = []
        for t in np.linspace(-0.5, 0.5, n):
            px = cx + np.cos(ang) * L * t + rng.normal(0, r * 0.08)
            py = cy + np.sin(ang) * L * t + rng.normal(0, r * 0.08)
            pts.append((float(px), float(py)))
        col = tuple(int(c) for c in rng.integers(40, 80, 3))
        draw.line(pts, fill=col, width=int(rng.integers(2, 4)), joint="curve")
    elif cls == "Chipped":
        # Kenarın rastgele bir yerinden kopmuş parça
        a = rng.uniform(0, 2 * np.pi)
        span = rng.uniform(0.35, 0.6)
        depth = rng.uniform(0.25, 0.45)
        p1 = (cx + 1.15 * r * np.cos(a - span), cy + 1.15 * ry * np.sin(a - span))
        p2 = (cx + 1.15 * r * np.cos(a + span), cy + 1.15 * ry * np.sin(a + span))
        p3 = (cx + (1 - depth) * r * np.cos(a), cy + (1 - depth) * ry * np.sin(a))
        draw.polygon([p1, p3, p2], fill=bg)
    elif cls == "Speckled":
        # Yüzeyde küçük koyu lekeler
        for _ in range(int(rng.integers(10, 25))):
            rr = r * np.sqrt(rng.uniform(0, 0.7))
            th = rng.uniform(0, 2 * np.pi)
            sx, sy = cx + rr * np.cos(th), cy + rr * np.sin(th) * ry / r
            s = int(rng.integers(2, 5))
            col = tuple(int(c) for c in rng.integers(50, 95, 3))
            draw.ellipse([sx - s, sy - s, sx + s, sy + s], fill=col)

    # Kamera etkileri: hafif bulanıklık, parlaklık ve gürültü
    if rng.uniform() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.8)))
    arr = np.asarray(img).astype(np.float32)
    arr = arr * rng.uniform(0.9, 1.1) + rng.normal(0, 3.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def create_synthetic_dataset(base_dir=DATA_DIR, images_per_class=IMAGES_PER_CLASS):
    """Gerçek veri seti yoksa 5 sınıflı, çeşitlendirilmiş sentetik tablet görselleri üretir."""
    if os.path.isdir(base_dir):
        shutil.rmtree(base_dir)
    os.makedirs(base_dir)
    rng = np.random.default_rng(SEED)
    for cls in CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir)
        for i in range(images_per_class):
            _tablet_image(cls, rng).save(os.path.join(cls_dir, f"{cls}_{i:03d}.png"))
    with open(MARKER, "w") as f:
        json.dump({"version": SYNTH_VERSION, "images_per_class": images_per_class}, f)


def _synthetic_is_current():
    try:
        with open(MARKER) as f:
            m = json.load(f)
        return m.get("version") == SYNTH_VERSION and m.get("images_per_class") == IMAGES_PER_CLASS
    except (OSError, ValueError):
        return False


has_data = os.path.isdir(DATA_DIR) and all(
    os.path.isdir(os.path.join(DATA_DIR, c)) and len(os.listdir(os.path.join(DATA_DIR, c))) > 0
    for c in CLASSES
)
is_synthetic = os.path.exists(MARKER) or (has_data and all(
    # eski üretecin bıraktığı veri (işaret dosyası yok, adlar <Sınıf>_NNN.png)
    all(n.startswith(c + "_") for n in os.listdir(os.path.join(DATA_DIR, c))) for c in CLASSES
))

if not has_data or (is_synthetic and not _synthetic_is_current()):
    if USE_SYNTHETIC_IF_MISSING:
        print(f"Sentetik tablet veri seti oluşturuluyor ({IMAGES_PER_CLASS} görsel/sınıf)...")
        create_synthetic_dataset()
    else:
        raise FileNotFoundError("Lütfen 'dataset/' altında 5 sınıf klasörünü oluşturun.")
else:
    print("Mevcut veri seti kullanılıyor:", DATA_DIR)


def save_sample_grid(per_class=6, path=os.path.join(OUT_DIR, "ornek_gorseller.png")):
    """Her sınıftan birkaç görseli tek bir tabloda kaydeder (satır = sınıf)."""
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(per_class * 1.6, len(CLASSES) * 1.75))
    for r, c in enumerate(CLASSES):
        d = os.path.join(DATA_DIR, c)
        names = sorted(n for n in os.listdir(d) if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        for k in range(per_class):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(names):
                ax.imshow(Image.open(os.path.join(d, names[k])).convert("RGB"))
        axes[r, 0].text(-0.08, 0.5, c, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("Veri setinden örnek görseller", fontsize=13)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Örnek görseller kaydedildi:", path)


def save_misclassified(X, y_true, y_pred, img_size, max_show=20):
    """Yanlış tahmin edilen test görsellerini başlıklarıyla birlikte kaydeder."""
    path = os.path.join(OUT_DIR, f"yanlis_tahminler_{img_size}.png")
    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong) == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{img_size}x{img_size}: Tüm test görselleri doğru tahmin edildi ({len(y_true)}/{len(y_true)})",
                ha="center", va="center", fontsize=11)
    else:
        shown = wrong[:max_show]
        cols = min(5, len(shown))
        rows = int(np.ceil(len(shown) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), shown):
            ax.imshow(X[i].astype(np.uint8))
            ax.set_title(f"Gerçek: {CLASSES[y_true[i]]}\nTahmin: {CLASSES[y_pred[i]]}", fontsize=9, color="#b00020")
        fig.suptitle(f"Yanlış tahminler ({img_size}x{img_size}): {len(wrong)} / {len(y_true)} test görseli"
                     + (f" (ilk {max_show})" if len(wrong) > max_show else ""), fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Yanlış tahminler kaydedildi:", path)


save_sample_grid()


# ---------------------------------------------------------------------------
# 2) Veri: görseller bir kez yüklenir, sınıf dengesi korunarak (stratified)
#    %70 eğitim / %15 doğrulama / %15 test olarak sabit biçimde bölünür.
# ---------------------------------------------------------------------------
def load_split(img_size):
    paths, labels = [], []
    for k, c in enumerate(CLASSES):
        d = os.path.join(DATA_DIR, c)
        for n in sorted(os.listdir(d)):
            if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                paths.append(os.path.join(d, n))
                labels.append(k)
    X = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR), dtype=np.float32)
        for p in paths
    ])
    y = np.array(labels)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te)


# ---------------------------------------------------------------------------
# 3) Model
# ---------------------------------------------------------------------------
def build_cnn(img_size, num_classes=5):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    # NOT: BatchNormalization ve Random* veri artırma katmanları kullanılmıyor.
    # Bu kurulumda (TensorFlow 2.22 / Python 3.14) BatchNormalization ile model
    # eğitim modunda ~%83, tahmin modunda ~%32 doğruluk verdi; veri artırma
    # açıkken de Normal/Cracked/Chipped ayrımı öğrenilemedi.

    # Büyük görselde bir blok fazla: son öznitelik haritası ~7-8 piksel kalır
    filters = [32, 64, 128, 128, 256] if img_size >= 128 else [32, 64, 128, 128]
    for f in filters:
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)

    # GAP + GMP: küçük, yerel kusurlar (çatlak, kırık) ortalamada kaybolmasın
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"CNN_{img_size}x{img_size}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment(img_size, epochs=150, batch_size=16):
    print(f"\n================ ÇÖZÜNÜRLÜK: {img_size}x{img_size} ================")
    tf.keras.utils.set_random_seed(SEED)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = load_split(img_size)
    print(f"Bölme: {len(y_tr)} eğitim / {len(y_val)} doğrulama / {len(y_te)} test görseli")

    model_path = os.path.join(MODEL_DIR, f"cnn_{img_size}.keras")
    if ARGS.use_saved and os.path.exists(model_path):
        print("Kaydedilmiş model kullanılıyor:", model_path)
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
        if not ARGS.no_save_model:
            os.makedirs(MODEL_DIR, exist_ok=True)
            model.save(model_path)
            print("Model kaydedildi:", model_path)

    y_true = y_te
    y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n[{img_size}x{img_size}] Test Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"[{img_size}x{img_size}] Macro F1-Score: {macro_f1:.4f}")
    print(f"[{img_size}x{img_size}] Weighted F1   : {weighted_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3, zero_division=0))
    save_misclassified(X_te, y_true, y_pred, img_size)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )
    plt.title(f"Wahrheitsmatrix ({img_size}x{img_size}) - Macro F1: {macro_f1:.2f}")
    plt.xlabel("Vorhergesagte Klasse")
    plt.ylabel("Tatsächliche Klasse")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"wahrheitsmatrix_{img_size}.png"), dpi=150)
    if ARGS.no_show:
        plt.close()
    else:
        plt.show()

    return {
        "img_size": img_size,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cm": cm,
    }


results = [run_experiment(s, epochs=ARGS.epochs, batch_size=ARGS.batch_size) for s in ARGS.sizes]

print("\n=== ÖZET KARŞILAŞTIRMA ===")
for r in results:
    print(
        f"{r['img_size']}x{r['img_size']} -> Accuracy: {r['accuracy']*100:.2f}%, "
        f"Macro F1: {r['macro_f1']:.3f}, Weighted F1: {r['weighted_f1']:.3f}"
    )
