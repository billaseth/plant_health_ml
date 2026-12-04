import io
import json
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

BUNDLE_DIR = "weights_bundle"
IMG_SIZE = (160, 160)

with open(f"{BUNDLE_DIR}/models_meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

leaf_classes = meta["leaf_classes"]
fruit_veg_classes = meta["fruit_veg_classes"]

def build_and_load_model(npz_path: str, num_classes: int) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights=None,
    )
    model = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.build((None, IMG_SIZE[0], IMG_SIZE[1], 3))
    npz_data = np.load(npz_path, allow_pickle=True)
    weights = [npz_data[f"arr_{i}"] for i in range(len(model.weights))]
    model.set_weights(weights)
    return model

leaf_model = build_and_load_model(f"{BUNDLE_DIR}/leaf_weights.npz", len(leaf_classes))
fruit_veg_model = build_and_load_model(f"{BUNDLE_DIR}/fruit_veg_weights.npz", len(fruit_veg_classes))

app = FastAPI(title="Plant Health Guard ML API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def preprocess_image(image_bytes: bytes, prep: str = "mnet") -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    if prep == "mnet":
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    elif prep == "norm":
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "input_shape": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "leaf_classes_count": len(leaf_classes),
        "fruit_veg_classes_count": len(fruit_veg_classes),
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), mode: str = Form("leaf"), prep: str = Form("mnet")):
    image_bytes = await file.read()
    x = preprocess_image(image_bytes, prep=prep)
    if mode == "fruit_veg":
        preds = fruit_veg_model.predict(x, verbose=0)[0]
        labels = fruit_veg_classes
    else:
        preds = leaf_model.predict(x, verbose=0)[0]
        labels = leaf_classes
    top_indices = np.argsort(preds)[::-1][:3]
    top_3 = [
        {"label": labels[int(idx)], "confidence": round(float(preds[int(idx)]), 4)}
        for idx in top_indices
    ]
    print(f"[PREDICT mode={mode} prep={prep}] Top-3:", top_3)
    return {"mode": mode, "prep": prep, "top_prediction": top_3[0], "top_3": top_3}
