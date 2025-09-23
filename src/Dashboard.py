import requests
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import load_digits

FASTAPI_BACKEND = "http://localhost:8000"  # adjust if running remotely

st.set_page_config(
    page_title="Digits Classifier Dashboard",
    page_icon="🔢",
    layout="wide",
)

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.title("🔧 Settings")
try:
    health = requests.get(f"{FASTAPI_BACKEND}/health")
    if health.status_code == 200:
        st.sidebar.success("Backend online ✅")
    else:
        st.sidebar.warning("Problem connecting 😕")
except Exception:
    st.sidebar.error("Backend offline ❌")

st.sidebar.markdown("**API Docs:** [Open Swagger UI](http://localhost:8000/docs)")
st.sidebar.info("Dataset: sklearn Digits (8x8 grayscale images, 0–9)")

# ---------------------------
# Main Content
# ---------------------------
st.title("🖼️ Handwritten Digits Classifier")

option = st.radio(
    "Choose input method:",
    ["Try Example Digits", "Upload Image"],
)

pixels = None

# ---------------------------
# Option 1: Example Digits
# ---------------------------
if option == "Try Example Digits":
    digits = load_digits()

    # Select digit (0–9)
    chosen_digit = st.selectbox("Select a digit (0–9):", list(range(10)))

    # Get all indices of that digit
    indices = np.where(digits.target == chosen_digit)[0]

    # Pick one example index
    example_idx = st.slider(
        f"Select example of digit {chosen_digit}", 
        0, len(indices) - 1, 0
    )
    actual_idx = indices[example_idx]

    img = digits.images[actual_idx]
    pixels = digits.data[actual_idx].astype(int).tolist()

    st.write(f"Example Digit Label: {digits.target[actual_idx]}")
    # Normalize to [0,1] and show smaller image
    st.image(
        img / 16.0, 
        caption=f"Digit {chosen_digit}, Example #{example_idx}", 
        width=150  # 👈 controls image size
    )



# ---------------------------
# Option 2: Upload Image
# ---------------------------
elif option == "Upload Image":
    img_file = st.file_uploader("Upload a digit image (png/jpg)", type=["png", "jpg", "jpeg"])
    if img_file:
        img = Image.open(img_file).convert("L")  # grayscale
        img_resized = img.resize((8, 8))         # resize to 8x8
        # Normalize pixel values to 0–16 (like sklearn Digits dataset)
        pixels = (np.array(img_resized) / 16).astype(int).flatten().tolist()

        st.image(img, caption="Uploaded Image", use_column_width=False)

# ---------------------------
# Prediction
# ---------------------------
if pixels and len(pixels) == 64:

    if st.button("🔮 Predict"):
        with st.spinner("Contacting model..."):
            try:
                response = requests.post(f"{FASTAPI_BACKEND}/predict_proba",
                                         json={"pixels": pixels})
                if response.status_code == 200:
                    result = response.json()
                    pred = result["prediction"]
                    probs = result["probabilities"]

                    st.success(f"### 🎯 Predicted Digit: **{pred}**")

                    st.subheader("Probability Distribution")
                    st.bar_chart(probs)

                else:
                    st.error(f"Server error: {response.text}")
            except Exception as e:
                st.error(f"Could not connect to backend: {e}")
