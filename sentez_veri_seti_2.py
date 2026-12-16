import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

# Tekrarlanabilirlik için sabit tohum
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASSES = ["Normal", "Cracked", "Chipped", "Discolored", "Speckled"]
DATA_DIR = "dataset"
USE_SYNTHETIC_IF_MISSING = True  # Gerçek veri klasörün yoksa True kalsın


def create_synthetic_dataset(base_dir="dataset", images_per_class=60):
    """Gerçek veri seti yoksa hızlı test için 5 sınıflı örnek tablet görselleri üretir."""
    os.makedirs(base_dir, exist_ok=True)
    for cls in CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(images_per_class):
            img = Image.new("RGB", (224, 224), (242, 240, 235))
            draw = ImageDraw.Draw(img)

            # Temel tablet gövdesi
            bg_color = (225, 232, 240)
            if cls == "Discolored":
                bg_color = (210, 195, 145)
            draw.ellipse([37, 37, 187, 187], fill=bg_color, outline=(140, 145, 150), width=3)

            if cls == "Cracked":
                # İnce çatlak çizgisi
                draw.line([(65, 90), (112, 115), (155, 105), (170, 130)], fill=(60, 55, 55), width=2)
            elif cls == "Chipped":
                # Kenar kırığı (eksik parça)
                draw.polygon([(145, 48), (185, 70), (165, 105)], fill=(242, 240, 235))
            elif cls == "Speckled":
                # Yüzeyde küçük koyu lekeler
                rng = np.random.default_rng(SEED + i)
                for _ in range(18):
                    cx = int(rng.integers(65, 160))
                    cy = int(rng.integers(65, 160))
                    r = int(rng.integers(2, 5))
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(70, 65, 65))

            img.save(os.path.join(cls_dir, f"{cls}_{i:03d}.png"))


# Veri seti kontrolü
has_real_data = os.path.isdir(DATA_DIR) and all(
    os.path.isdir(os.path.join(DATA_DIR, c)) and len(os.listdir(os.path.join(DATA_DIR, c))) > 0
    for c in CLASSES
)

if not has_real_data:
    if USE_SYNTHETIC_IF_MISSING:
        print("Gerçek dataset bulunamadı; test için örnek sentetik tablet veri seti oluşturuluyor...")
        create_synthetic_dataset(DATA_DIR, images_per_class=60)
    else:
        raise FileNotFoundError("Lütfen 'dataset/' altında 5 sınıf klasörünü oluşturun.")


# Data Augmentation bloğu
# (Her model için yeniden oluşturulur; tek bir global blok ilk kullanımda
#  224x224'e kilitlenip 64x64 modelinde hata veriyordu.)
def make_data_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")


def build_cnn(img_size, num_classes=5):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    # Veri artırma kaldırıldı: açıkken model Normal/Cracked/Chipped sınıflarını ayıramıyordu
    # x = make_data_augmentation()(x)

    for filters in [32, 64, 128]:
        x = layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        # momentum=0.9: küçük veri setinde tahmin sırasındaki ortalamalar daha hızlı otursun
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.MaxPooling2D((2, 2))(x)

    # Flatten yerine GAP: 224x224'te ~12.8M parametrelik Dense katmanını önler
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"CNN_{img_size}x{img_size}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_experiment(img_size, epochs=30, batch_size=16):
    print(f"\n================ ÇÖZÜNÜRLÜK: {img_size}x{img_size} ================")
    full_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=(img_size, img_size),
        batch_size=None,
        shuffle=False,
    )

    # Görseller bir kez, sabit tohumla karıştırılır; böylece eğitim/doğrulama/test
    # kümeleri her epoch'ta değişip birbirine karışmaz.
    n_total = int(tf.data.experimental.cardinality(full_ds).numpy())
    full_ds = full_ds.shuffle(n_total, seed=SEED, reshuffle_each_iteration=False)
    n_val = int(0.15 * n_total)
    n_test = int(0.15 * n_total)
    n_train = n_total - n_val - n_test
    print(f"Bölme: {n_train} eğitim / {n_val} doğrulama / {n_test} test görseli")

    train_ds = (full_ds.take(n_train)
                .shuffle(n_train, seed=SEED)
                .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    rest_ds = full_ds.skip(n_train)
    val_ds = rest_ds.take(n_val).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = rest_ds.skip(n_val).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_cnn(img_size, num_classes=len(CLASSES))
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)

    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n[{img_size}x{img_size}] Test Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"[{img_size}x{img_size}] Macro F1-Score: {macro_f1:.4f}")
    print(f"[{img_size}x{img_size}] Weighted F1   : {weighted_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3, zero_division=0))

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
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"wahrheitsmatrix_{img_size}.png"), dpi=150)
    plt.show()

    return {
        "img_size": img_size,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cm": cm,
    }


res_224 = run_experiment(224, epochs=30, batch_size=16)
res_64 = run_experiment(64, epochs=30, batch_size=16)

print("\n=== ÖZET KARŞILAŞTIRMA ===")
for r in [res_224, res_64]:
    print(
        f"{r['img_size']}x{r['img_size']} -> Accuracy: {r['accuracy']*100:.2f}%, "
        f"Macro F1: {r['macro_f1']:.3f}, Weighted F1: {r['weighted_f1']:.3f}"
    )