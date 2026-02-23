import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from cnn_model import LeNetScratch

st.title("MNIST Digit Classifier")

@st.cache_resource
def load_model():
    model = LeNetScratch(num_classes=10)
    model.load("cnn_mnist_weights.npz")
    model.eval_mode()
    return model

model = load_model()

uploaded = st.file_uploader("Upload digit image", type=["png", "jpg", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("L")
    img = img.resize((28, 28))

    arr = np.array(img, dtype=np.float32)

    if arr.mean() > 127:
        img = ImageOps.invert(img)
        arr = np.array(img, dtype=np.float32)

    arr /= 255.0
    x = arr.reshape(1, 1, 28, 28)

    probs, pred = model.predict(x)

    st.image(img.resize((150,150)))
    st.write("Predicted Digit:", int(pred[0]))
    st.write("Confidence:", float(probs[0, pred[0]]))