"""Single-image inference. Run: python -m src.predict path/to/leaf.jpg"""
import sys, time
from PIL import Image, ImageOps
from .config import MODEL_PATH, IMG_SIZE
from .data import eval_tf
from .gradcam import gradcam, overlay
from .model import load_trained
from .recommendations import pretty, recommend

LOW_CONFIDENCE = 0.70

def predict(model, classes, image, top=3):
    image = ImageOps.exif_transpose(image).convert("RGB")  # respect phone rotation
    t0 = time.perf_counter()
    probs, cam = gradcam(model, eval_tf(image).unsqueeze(0))
    ms = (time.perf_counter() - t0) * 1000
    p, i = probs.topk(top)
    label = classes[int(i[0])]
    return {"label": label, "crop": pretty(label)[0], "disease": pretty(label)[1],
            "confidence": float(p[0]), "advice": recommend(label),
            "top": [(classes[int(k)], float(v)) for v, k in zip(p, i)],
            "heatmap": overlay(image.resize((IMG_SIZE, IMG_SIZE)), cam), "latency_ms": ms}

if __name__ == "__main__":
    model, classes = load_trained(MODEL_PATH)
    r = predict(model, classes, Image.open(sys.argv[1]))
    print(f"{r['crop']} - {r['disease']}  ({r['confidence']:.1%}, {r['latency_ms']:.0f} ms)")
    for label, p in r["top"]:
        print(f"  {p:7.2%}  {label}")
    print(r["advice"])
