import glob, json, os, zipfile
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models, callbacks
from preprocess import preprocess

zips = glob.glob("*.zip")
assert zips, "Put the dataset zip in this folder"
for z in zips:
    zipfile.ZipFile(z).extractall("data")

X, labels = [], []
for p in glob.glob("data/**/*", recursive=True):
    if p.lower().endswith((".png", ".jpg", ".jpeg")) and "__MACOSX" not in p:
        g = cv2.imread(p, 0)
        if g is not None:
            X.append(preprocess(g))
            labels.append(os.path.basename(os.path.dirname(p)))
classes = sorted(set(labels))
X, y = np.stack(X), np.array([classes.index(n) for n in labels])
print("Images:", len(y), "Classes:", classes)

tr, te = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=42)
tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42)

inp = layers.Input((224, 224, 3))
base = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", input_tensor=inp)
base.trainable = False
h = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(base.output))
model = models.Model(inp, layers.Dense(len(classes), activation="softmax")(h))
weights = {i: len(tr) / (len(classes) * (y[tr] == i).sum()) for i in range(len(classes))}

def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=epochs, batch_size=16,
              class_weight=weights, callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

fit(1e-3, 12)
base.trainable = True
for i, layer in enumerate(base.layers):
    layer.trainable = i >= len(base.layers) - 80 and not isinstance(layer, layers.BatchNormalization)
fit(5e-5, 15)

pred = model.predict(X[te]).argmax(1)
print(classification_report(y[te], pred, target_names=classes))
model.compile()
model.save("dental_model.keras")
with open("info.json", "w") as f:
    json.dump({"classes": classes, "accuracy": float((pred == y[te]).mean())}, f)
print("DONE. Now run the app.")
