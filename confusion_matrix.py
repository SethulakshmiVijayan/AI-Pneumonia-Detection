import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns


# ==============================
# SETTINGS
# ==============================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

TEST_DIR = "dataset/test"


# ==============================
# LOAD TEST DATASET
# ==============================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("Classes:", test_ds.class_names)


# ==============================
# LOAD TRAINED MODEL
# ==============================

model = tf.keras.models.load_model(
    "pneumonia_model.keras"
)

print("Model loaded successfully!")


# ==============================
# GET TRUE LABELS
# ==============================

y_true = []

for images, labels in test_ds:
    y_true.extend(labels.numpy().flatten())

y_true = np.array(y_true)


# ==============================
# GET PREDICTIONS
# ==============================

predictions = model.predict(test_ds)

y_pred = (predictions >= 0.5).astype(int).flatten()


# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

print(cm)


# ==============================
# CLASSIFICATION REPORT
# ==============================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=test_ds.class_names
    )
)


# ==============================
# DISPLAY CONFUSION MATRIX
# ==============================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=test_ds.class_names,
    yticklabels=test_ds.class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Pneumonia Detection - Confusion Matrix")

plt.tight_layout()

plt.show()