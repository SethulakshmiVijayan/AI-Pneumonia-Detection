import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# First training stage
INITIAL_EPOCHS = 10

# Fine-tuning stage
FINE_TUNE_EPOCHS = 10

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"


# ============================================================
# LOAD TRAINING DATA
# ============================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)


# ============================================================
# CHECK CLASS NAMES
# ============================================================

print("\n==============================")
print("CLASS INFORMATION")
print("==============================")

print("Classes:", train_ds.class_names)

print("\nClass Mapping:")
for index, class_name in enumerate(train_ds.class_names):
    print(index, "=", class_name)


# ============================================================
# PERFORMANCE OPTIMIZATION
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([

    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        0.03
    ),

    layers.RandomZoom(
        0.08
    ),

    layers.RandomContrast(
        0.1
    )

], name="data_augmentation")


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

# NORMAL = 0
# PNEUMONIA = 1

# Count labels from training dataset

train_labels = []

for images, labels in train_ds:
    train_labels.extend(
        labels.numpy().flatten()
    )

train_labels = np.array(
    train_labels
).astype(int)


class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight
    in zip(
        np.unique(train_labels),
        class_weights_array
    )
}


print("\n==============================")
print("CLASS WEIGHTS")
print("==============================")

print(class_weights)


# ============================================================
# LOAD PRETRAINED EFFICIENTNETB0
# ============================================================

base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)


# Freeze pretrained layers initially

base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3)
)


# Data augmentation

x = data_augmentation(
    inputs
)


# EfficientNet

x = base_model(
    x,
    training=False
)


# Global pooling

x = layers.GlobalAveragePooling2D()(
    x
)


# Dropout

x = layers.Dropout(
    0.4
)(
    x
)


# Additional dense layer

x = layers.Dense(
    128,
    activation="relu"
)(
    x
)


x = layers.Dropout(
    0.3
)(
    x
)


# Binary classification output

outputs = layers.Dense(
    1,
    activation="sigmoid",
    name="pneumonia_prediction"
)(
    x
)


model = models.Model(
    inputs,
    outputs
)


# ============================================================
# COMPILE MODEL - STAGE 1
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(
            name="precision"
        ),
        tf.keras.metrics.Recall(
            name="recall"
        )
    ]

)


print("\n==============================")
print("MODEL SUMMARY")
print("==============================")

model.summary()


# ============================================================
# CALLBACKS - STAGE 1
# ============================================================

callbacks_stage1 = [

    EarlyStopping(

        monitor="val_loss",

        patience=3,

        restore_best_weights=True

    ),

    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=2,

        min_lr=1e-6

    ),

    ModelCheckpoint(

        "pneumonia_model_stage1.keras",

        monitor="val_accuracy",

        save_best_only=True

    )

]


# ============================================================
# STAGE 1 TRAINING
# ============================================================

print("\n==============================")
print("STAGE 1: TRAINING CLASSIFIER")
print("==============================")


history_stage1 = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=INITIAL_EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks_stage1

)


# ============================================================
# STAGE 2: FINE-TUNING
# ============================================================

print("\n==============================")
print("STAGE 2: FINE-TUNING")
print("==============================")


# Unfreeze EfficientNet

base_model.trainable = True


# Freeze most layers
# Only fine-tune the last 30 layers

for layer in base_model.layers[:-30]:

    layer.trainable = False


# Keep BatchNormalization layers frozen

for layer in base_model.layers:

    if isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = False


# ============================================================
# COMPILE FOR FINE-TUNING
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=1e-5

    ),

    loss="binary_crossentropy",

    metrics=[

        "accuracy",

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="recall"
        )

    ]

)


# ============================================================
# CALLBACKS - STAGE 2
# ============================================================

callbacks_stage2 = [

    EarlyStopping(

        monitor="val_loss",

        patience=4,

        restore_best_weights=True

    ),

    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=2,

        min_lr=1e-7

    ),

    ModelCheckpoint(

        "pneumonia_model.keras",

        monitor="val_accuracy",

        save_best_only=True

    )

]


# ============================================================
# FINE-TUNE MODEL
# ============================================================

history_stage2 = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=FINE_TUNE_EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks_stage2

)


# ============================================================
# LOAD BEST MODEL
# ============================================================

model = tf.keras.models.load_model(

    "pneumonia_model.keras"

)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")


test_results = model.evaluate(

    test_ds,

    return_dict=True

)


for metric_name, value in test_results.items():

    print(

        f"{metric_name}: {value:.4f}"

    )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(

    "pneumonia_model.keras"

)


print("\n==============================")
print("TRAINING COMPLETED")
print("==============================")

print(

    "Improved model saved as: "
    "pneumonia_model.keras"

)