"""Shared helpers: pretrained feature extractor, image loading and calorie estimation."""
import os
import urllib.request

import numpy as np
import pandas as pd
import cv2

IMG_SIZE = 224
WEIGHTS_PATH = "models/mobilenet_v2_imagenet_notop.h5"
# ImageNet weights for MobileNetV2 (the file Keras originally used), hosted on GitHub
WEIGHTS_URL = ("https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/download/v1.1/"
               "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5")


def load_calorie_table(path="calories.csv"):
    """Calorie reference table: kcal per 100 g and a typical serving for each food."""
    table = pd.read_csv(path).set_index("food")
    table["kcal_per_serving"] = (table["kcal_per_100g"] * table["serving_g"] / 100).round().astype(int)
    return table


def build_feature_extractor(weights_path=WEIGHTS_PATH):
    """MobileNetV2 pretrained on ImageNet, without its classifier, returning a 1,280-value vector per image."""
    import keras
    if not os.path.exists(weights_path):
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        print("Downloading pretrained MobileNetV2 weights (9 MB) ...")
        urllib.request.urlretrieve(WEIGHTS_URL, weights_path)
    return keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
                                          weights=weights_path, pooling="avg")


def load_image(path, size=IMG_SIZE):
    """Read an image file as an RGB uint8 array resized to size x size."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)


def embed(extractor, images, batch_size=32, flip=False, chunk=256):
    """Feature vectors for RGB uint8 images (optionally mirrored left-right).

    Images are converted to float in chunks so memory stays small even for thousands of photos.
    """
    import keras
    feats = []
    for start in range(0, len(images), chunk):  # CHANGED: chunked to avoid running out of memory
        x = np.asarray(images[start:start + chunk], dtype=np.float32)
        if flip:
            x = x[:, :, ::-1]
        x = keras.applications.mobilenet_v2.preprocess_input(x)
        feats.append(extractor.predict(x, batch_size=batch_size, verbose=0))
    return np.concatenate(feats)


def estimate_calories(probs, class_names, table, portion_g=None, top_k=3):
    """Turn class probabilities into a calorie estimate.

    The predicted food's kcal per 100 g is multiplied by the portion weight (a typical serving if
    portion_g is None). The probability-weighted estimate averages the top foods by their probabilities.
    """
    order = np.argsort(probs)[::-1][:top_k]
    rows = []
    for i in order:
        food = class_names[i]
        grams = portion_g if portion_g is not None else table.loc[food, "serving_g"]
        rows.append({"food": food, "probability": float(probs[i]), "kcal_per_100g": int(table.loc[food, "kcal_per_100g"]),
                     "portion_g": float(grams), "kcal": round(table.loc[food, "kcal_per_100g"] * grams / 100)})
    top = rows[0]
    weights = np.array([r["probability"] for r in rows])
    expected = float(np.dot(weights / weights.sum(), [r["kcal"] for r in rows]))
    return {"food": top["food"], "confidence": top["probability"], "portion_g": top["portion_g"],
            "kcal": top["kcal"], "kcal_probability_weighted": round(expected), "top": rows}
