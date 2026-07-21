import tensorflow as tf
import numpy as np
from pathlib import Path

# Load model
model = tf.keras.models.load_model("pneumonia_model.keras")

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(224, 224),
    batch_size=1,
    shuffle=False,
    label_mode="binary"
)

print("\nClasses:", test_ds.class_names)

# Get predictions
predictions = model.predict(test_ds, verbose=1)

# Get true labels
true_labels = np.concatenate(
    [y.numpy() for x, y in test_ds],
    axis=0
).flatten()

print("\n==============================")
print("MODEL OUTPUT CHECK")
print("==============================")

print("Minimum prediction:", predictions.min())
print("Maximum prediction:", predictions.max())
print("Average prediction:", predictions.mean())

print("\n==============================")
print("FIRST 20 PREDICTIONS")
print("==============================")

for i in range(20):

    print(
        f"Actual: {int(true_labels[i])} | "
        f"Model Output: {float(predictions[i][0]):.4f}"
    )