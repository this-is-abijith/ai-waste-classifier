import os
import torch
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

from model import load_model, CLASS_NAMES

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

# Hide sidebar completely
st.markdown("""
    <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="collapsedControl"] { display: none; }
        .block-container { padding-top: 2rem; max-width: 720px; }
    </style>
""", unsafe_allow_html=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'waste_model.pth'

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# Per-class disposal info
DISPOSAL_TIPS = {
    'cardboard': {'icon': '📦', 'type': 'Recyclable',    'color': '#1565c0'},
    'glass':     {'icon': '🫙', 'type': 'Recyclable',    'color': '#1565c0'},
    'metal':     {'icon': '🥫', 'type': 'Recyclable',    'color': '#1565c0'},
    'paper':     {'icon': '📄', 'type': 'Recyclable',    'color': '#1565c0'},
    'plastic':   {'icon': '🧴', 'type': 'Recyclable',    'color': '#1565c0'},
    'trash':     {'icon': '🗑️', 'type': 'General Waste', 'color': '#b71c1c'},
}


@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return load_model(MODEL_PATH, DEVICE)


def predict(model, image: Image.Image):
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0].cpu().numpy()
    top_idx   = int(np.argmax(probs))
    top_class = CLASS_NAMES[top_idx]
    top_conf  = float(probs[top_idx])
    return top_class, top_conf, probs


# ─── UI ───────────────────────────────────────────────────────────────────────
st.title("♻️ Smart Waste Classifier")
st.markdown(
    "<p style='color:gray;margin-top:-0.5rem;'>Upload a photo of waste to find out how to dispose of it correctly.</p>",
    unsafe_allow_html=True
)
st.divider()

model = get_model()

if model is None:
    st.error("Model file `waste_model.pth` not found. Run `python train.py` first.")
    st.stop()

uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns([1, 1.3])

    with col1:
        st.image(image, use_container_width=True)

    with col2:
        with st.spinner("Classifying..."):
            top_class, top_conf, probs = predict(model, image)

        info  = DISPOSAL_TIPS[top_class]
        color = info['color']

        # Result card
        st.markdown(f"""
        <div style="
            background:{color}12;
            border-left: 4px solid {color};
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 1rem;
        ">
            <div style="font-size:0.72rem;color:{color};font-weight:700;
                        text-transform:uppercase;letter-spacing:0.07em;">
                {info['type']}
            </div>
            <div style="font-size:1.6rem;font-weight:700;color:{color};line-height:1.2;">
                {info['icon']} {top_class.capitalize()}
            </div>
            <div style="font-size:0.85rem;color:{color}aa;margin-top:2px;">
                Confidence: {top_conf*100:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(top_conf)

    st.divider()

    # All class probabilities sorted highest to lowest
    st.markdown("#### Confidence across all classes")
    sorted_indices = np.argsort(probs)[::-1]

    for i in sorted_indices:
        cls    = CLASS_NAMES[i]
        prob   = float(probs[i])
        is_top = (i == int(np.argmax(probs)))
        bar_color = color if is_top else "#90a4ae"

        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:6px;'>"
            f"<span style='width:80px;font-size:13px;color:{'#111' if is_top else '#777'};"
            f"font-weight:{'600' if is_top else '400'};'>{cls}</span>"
            f"<div style='flex:1;background:#e8ecef;border-radius:4px;height:11px;'>"
            f"<div style='width:{prob*100:.1f}%;background:{bar_color};height:11px;border-radius:4px;'></div>"
            f"</div>"
            f"<span style='font-size:13px;width:46px;text-align:right;"
            f"color:{'#111' if is_top else '#999'};'>{prob*100:.1f}%</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Confidence warnings
    if top_conf < 0.50:
        st.warning(
            f"⚠️ Low confidence ({top_conf*100:.1f}%). The model is unsure — "
            "try a clearer image with better lighting and a single item in frame."
        )
    elif top_conf < 0.65:
        st.info(
            f"ℹ️ Moderate confidence ({top_conf*100:.1f}%). Result is likely correct "
            "but consider retaking with a cleaner background."
        )