"""Train a leaf disease classifier with Google Drive-safe recovery.

Example:
python train.py --data PlantVillage-Dataset/raw/color \
  --epochs 8 --fine_epochs 4 \
  --output /content/drive/MyDrive/Leaf_Doctor
"""
import argparse
import json
import pathlib

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight


parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--fine_epochs", type=int, default=4)
parser.add_argument("--weights", default="imagenet")
parser.add_argument("--output", default=".")
args = parser.parse_args()

tf.keras.utils.set_random_seed(42)

root = pathlib.Path(args.data)
out_dir = pathlib.Path(args.output)
out_dir.mkdir(parents=True, exist_ok=True)

if not root.is_dir():
    raise SystemExit(f"Dataset folder not found: {root}")

classes = sorted(p.name for p in root.iterdir() if p.is_dir())
if len(classes) < 2:
    raise SystemExit("Expected at least two class folders in the dataset.")

files, labels = [], []
for i, class_name in enumerate(classes):
    class_files = [
        f for f in sorted((root / class_name).iterdir())
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    if len(class_files) < 10:
        raise SystemExit(
            f"Class '{class_name}' has only {len(class_files)} images; "
            "at least 10 are required for stratified splitting."
        )
    files.extend(str(f) for f in class_files)
    labels.extend([i] * len(class_files))

print(f"Found {len(files):,} images across {len(classes)} classes.")

# 70% train, 15% validation, 15% test; preserve class proportions.
tr, rest, ytr, yrest = train_test_split(
    files, labels, test_size=0.30, stratify=labels, random_state=42
)
va, te, yva, yte = train_test_split(
    rest, yrest, test_size=0.50, stratify=yrest, random_state=42
)

def load_image(path, label):
    image = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (224, 224))
    return image, label

def make_dataset(paths, targets, shuffle=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, targets))
    if shuffle:
        dataset = dataset.shuffle(len(paths), reshuffle_each_iteration=True)
    return dataset.map(
        load_image, num_parallel_calls=tf.data.AUTOTUNE
    ).batch(32).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(tr, ytr, shuffle=True)
val_ds = make_dataset(va, yva)
test_ds = make_dataset(te, yte)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=np.asarray(ytr)
)
class_weights = dict(enumerate(class_weights_array))

# Build the same model architecture every time this script is restarted.
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights=None if args.weights == "none" else args.weights,
)
base.trainable = False

inputs = layers.Input((224, 224, 3))
x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.1)(x)
x = layers.RandomZoom(0.1)(x)
x = layers.RandomContrast(0.1)(x)
x = layers.Rescaling(1 / 127.5, offset=-1, name="rescale")(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D(name="pool")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(
    len(classes), activation="softmax", name="head"
)(x)
model = tf.keras.Model(inputs, outputs)

stage1_weights = out_dir / "stage1.weights.h5"
stage1_done = out_dir / "stage1.done"
stage1_history_file = out_dir / "stage1_history.json"
fine_done = out_dir / "fine_tune.done"
fine_backup = out_dir / "fine_tune_backup"

def save_history(history, path):
    with open(path, "w") as file:
        json.dump(
            {key: [float(v) for v in values]
             for key, values in history.items()},
            file
        )

def read_history(path):
    if path.exists():
        with open(path) as file:
            return json.load(file)
    return {}

def compile_model(learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

# Phase 1: train the classification head. Each epoch's weights go to Drive.
if stage1_done.exists() and stage1_weights.exists():
    print("Stage 1 already completed. Restoring its saved weights.")
    model.load_weights(stage1_weights)
    history1 = read_history(stage1_history_file)
else:
    print("Starting/resuming stage 1 (frozen MobileNetV2 base).")
    compile_model(1e-3)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(stage1_weights),
            save_weights_only=True,
            save_best_only=False,
            save_freq="epoch",
        ),
        tf.keras.callbacks.CSVLogger(
            str(out_dir / "stage1_training_log.csv"), append=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
    ]
    history_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    history1 = history_obj.history
    # Save the final stage-1 weights (including EarlyStopping's restored best).
    model.save_weights(stage1_weights)
    save_history(history1, stage1_history_file)
    stage1_done.write_text("completed")

# Phase 2: fine-tune the top 30 MobileNetV2 layers.
history2 = {}
if args.fine_epochs > 0:
    if fine_done.exists():
        print("Fine-tuning already completed. Skipping phase 2.")
        history2 = read_history(out_dir / "fine_tune_history.json")
    else:
        print("Starting/resuming fine-tuning phase.")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        compile_model(1e-5)
        callbacks = [
            tf.keras.callbacks.BackupAndRestore(
                backup_dir=str(fine_backup),
                save_freq="epoch",
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(out_dir / "fine_tune.weights.h5"),
                save_weights_only=True,
                save_best_only=False,
                save_freq="epoch",
            ),
            tf.keras.callbacks.CSVLogger(
                str(out_dir / "fine_tune_training_log.csv"), append=True
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
        ]
        history_obj = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
        )
        history2 = history_obj.history
        model.save_weights(out_dir / "fine_tune.weights.h5")
        save_history(history2, out_dir / "fine_tune_history.json")
        fine_done.write_text("completed")

# If fine-tuning finished earlier, restore its final saved weights for evaluation.
if args.fine_epochs > 0 and fine_done.exists() and (out_dir / "fine_tune.weights.h5").exists():
    model.load_weights(out_dir / "fine_tune.weights.h5")

combined_history = {}
for key in set(history1) | set(history2):
    combined_history[key] = history1.get(key, []) + history2.get(key, [])

model.save(out_dir / "leaf_model.keras")
with open(out_dir / "classes.json", "w") as file:
    json.dump(classes, file, indent=2)

print("Evaluating on the held-out test set...")
predictions = model.predict(test_ds, verbose=1).argmax(axis=1)
report = classification_report(
    yte,
    predictions,
    labels=range(len(classes)),
    target_names=classes,
    zero_division=0,
)
print(report)
(out_dir / "report.txt").write_text(report)

plt.figure(figsize=(8, 5))
if combined_history.get("accuracy"):
    plt.plot(combined_history["accuracy"], label="train")
if combined_history.get("val_accuracy"):
    plt.plot(combined_history["val_accuracy"], label="validation")
plt.ylabel("accuracy")
plt.xlabel("epoch")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "history.png")
plt.close()

fig, ax = plt.subplots(figsize=(14, 14))
ConfusionMatrixDisplay.from_predictions(
    yte,
    predictions,
    labels=range(len(classes)),
    display_labels=classes,
    xticks_rotation=90,
    ax=ax,
    colorbar=False,
)
plt.tight_layout()
plt.savefig(out_dir / "confusion_matrix.png")
plt.close()

print("\nTraining and evaluation completed.")
print(f"All model files and reports saved in: {out_dir}")
