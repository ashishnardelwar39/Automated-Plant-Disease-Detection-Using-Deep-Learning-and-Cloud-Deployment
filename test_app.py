"""Smoke tests (need the trained model). Run: pytest -q"""
import csv
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest
from src.config import MODEL_PATH, ROOT, DATA
from src.model import load_trained
from src.predict import predict
from src.recommendations import recommend

model, classes = load_trained(MODEL_PATH)

def test_every_class_has_advice():
    assert len(classes) == 38
    assert all(recommend(c) for c in classes)

@pytest.mark.parametrize("size", [(256, 256), (640, 480), (90, 300)])
def test_predict_any_size_and_mode(size):
    r = predict(model, classes, Image.new("L", size, 128))
    assert 0 <= r["confidence"] <= 1 and r["heatmap"].size == (224, 224)

def test_app_runs_with_sample():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select(at.selectbox[0].options[1]).run()
    assert not at.exception and at.metric[0].label == "Confidence"

@pytest.mark.skipif(not (DATA / "splits.csv").exists(), reason="splits not built")
def test_no_file_in_two_splits():
    paths = [r["path"] for r in csv.DictReader(open(DATA / "splits.csv"))]
    assert len(paths) == len(set(paths))
