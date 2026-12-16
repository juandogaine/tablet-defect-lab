"""The CNN used in all experiments."""
import tensorflow as tf
from tensorflow.keras import layers, models

from .constants import CLASSES


def build_cnn(img_size, num_classes=len(CLASSES), learning_rate=1e-3):
    """Build and compile the CNN for ``img_size`` x ``img_size`` RGB input."""
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    # NOTE: no BatchNormalization and no Random* augmentation layers.
    # With TensorFlow 2.22 / Keras 3.16 / Python 3.14, a model with BatchNormalization
    # reached ~83% accuracy in training mode but only ~32% in inference mode on the
    # same images, and with augmentation enabled Normal/Cracked/Chipped were not learned.

    # One extra block for large inputs, so the last feature map stays around 7-8 pixels
    filters = [32, 64, 128, 128, 256] if img_size >= 128 else [32, 64, 128, 128]
    for f in filters:
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)

    # Average + max pooling: small, local defects (cracks, chips) are not averaged away
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"CNN_{img_size}x{img_size}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
