"""Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODEL_PATH, ROOT
from src.model import load_trained
from src.predict import predict, LOW_CONFIDENCE
from src.recommendations import pretty

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

@st.cache_resource
def get_model():
    return load_trained(MODEL_PATH)

model, classes = get_model()
st.title("🌿 Plant Disease Detector")
st.write("Upload a clear photo of **one leaf**, ideally on a plain background.")
crops = sorted({pretty(c)[0] for c in classes})
with st.expander("Supported crops"):
    st.write(", ".join(crops) + ". Other plants will give wrong answers.")

upload = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
camera = st.camera_input("Or take a photo") if st.toggle("Use camera") else None
samples = sorted((ROOT / "sample_images").glob("*.jpg"))
choice = st.selectbox("Or try a sample", ["—"] + [s.stem for s in samples])
source = upload or camera or (ROOT / "sample_images" / f"{choice}.jpg" if choice != "—" else None)

if source:
    try:
        image = Image.open(source)
        image.load()
    except Exception:
        st.error("That file could not be read as an image.")
        st.stop()
    r = predict(model, classes, image)
    a, b = st.columns(2)
    a.image(image, caption="Your image", width="stretch")
    b.image(r["heatmap"], caption="Grad-CAM: where the model looked", width="stretch")
    if r["confidence"] < LOW_CONFIDENCE:
        st.warning("Low confidence. Retake the photo (one leaf, good light, plain background) "
                   "or ask an expert. Best guess shown below.")
    st.subheader(f"{r['crop']}: {r['disease']}")
    st.metric("Confidence", f"{r['confidence']:.1%}")
    st.info(f"**Suggested action:** {r['advice']}")
    st.write("**Top 3**")
    for label, p in r["top"]:
        st.progress(p, text=f"{' - '.join(pretty(label))}: {p:.1%}")
    st.caption(f"Prediction time {r['latency_ms']:.0f} ms")

st.divider()
st.caption("Screening aid only, not a diagnosis. Trained on lab-style photos; confirm with your local "
           "agriculture officer or Krishi Vigyan Kendra and follow product labels before spraying.")
