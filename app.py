import streamlit as st
import cv2
import numpy as np
import os
import time
from pathlib import Path
from skimage.feature import hog, local_binary_pattern
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, confusion_matrix
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
matplotlib.use('Agg')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropShield AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background-color: #0a0f0a;
    color: #e8f5e9;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1f0d 0%, #0a1a0a 100%);
    border-right: 1px solid #1e3a1e;
}
section[data-testid="stSidebar"] * {
    color: #c8e6c9 !important;
}

/* Main header */
.main-header {
    background: linear-gradient(135deg, #0d2b0d 0%, #1a3d1a 50%, #0d2b0d 100%);
    border: 1px solid #2d5a2d;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(76,175,80,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.main-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #69f07a;
    margin: 0;
    letter-spacing: -1px;
}
.main-header p {
    color: #81c784;
    font-size: 1rem;
    margin: 0.4rem 0 0 0;
    font-weight: 300;
}

/* Cards */
.metric-card {
    background: #0d1f0d;
    border: 1px solid #1e3a1e;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #4caf50; }
.metric-card .label {
    font-size: 0.75rem;
    color: #66bb6a;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 500;
}
.metric-card .value {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #69f07a;
    line-height: 1.2;
}
.metric-card .sub {
    font-size: 0.8rem;
    color: #4caf50;
}

/* Result box */
.result-box {
    background: #0d2b0d;
    border: 1.5px solid #2d5a2d;
    border-radius: 16px;
    padding: 1.8rem;
    margin-top: 1rem;
}
.result-box h2 {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 0.3rem 0;
}
.result-box .confidence {
    font-size: 0.9rem;
    color: #81c784;
}

/* Disease badge */
.badge-healthy   { color: #69f07a; }
.badge-severe    { color: #ff6b6b; }
.badge-moderate  { color: #ffa726; }
.badge-mild      { color: #ffee58; }

/* Insurance card */
.insurance-card {
    background: #071407;
    border: 1px solid #1e3a1e;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
}
.insurance-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.6rem 0;
    border-bottom: 1px solid #1a301a;
    font-size: 0.9rem;
}
.insurance-row:last-child { border-bottom: none; }
.insurance-row .key { color: #81c784; }
.insurance-row .val {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    color: #e8f5e9;
}
.payout-amount {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #69f07a;
    text-align: center;
    padding: 1rem 0 0.5rem 0;
}
.payout-label {
    text-align: center;
    color: #66bb6a;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

/* Model comparison table */
.model-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.7rem 1rem;
    background: #0d1f0d;
    border: 1px solid #1e3a1e;
    border-radius: 8px;
    margin-bottom: 0.5rem;
}
.model-name { color: #c8e6c9; font-size: 0.9rem; }
.model-pred {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    color: #69f07a;
    font-size: 0.9rem;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2e7d32, #43a047) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.7rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #43a047, #66bb6a) !important;
    transform: translateY(-1px) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #0d1f0d !important;
    border: 2px dashed #2d5a2d !important;
    border-radius: 12px !important;
}

/* Number input */
.stNumberInput > div > div > input {
    background: #0d1f0d !important;
    border: 1px solid #2d5a2d !important;
    color: #e8f5e9 !important;
    border-radius: 8px !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: #0d1f0d !important;
    border: 1px solid #2d5a2d !important;
    color: #e8f5e9 !important;
    border-radius: 8px !important;
}

/* Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #2e7d32, #69f07a) !important;
}

/* Divider */
hr { border-color: #1e3a1e !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0f0a; }
::-webkit-scrollbar-thumb { background: #2d5a2d; border-radius: 3px; }

/* Status messages */
.stSuccess { background: #0d2b0d !important; border: 1px solid #2d5a2d !important; }
.stInfo    { background: #0d1f2b !important; border: 1px solid #1e2d3a !important; }
.stWarning { background: #2b1f0d !important; border: 1px solid #3a2d1e !important; }
.stError   { background: #2b0d0d !important; border: 1px solid #3a1e1e !important; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ──────────────────────────────────────────────────────────────
IMG_SIZE    = 128
MAX_IMAGES  = 800

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
TEST_TRAIN_DIR = TEST_DIR / "train"

if TRAIN_DIR.exists():
    BASE_PATH = TRAIN_DIR
elif TEST_TRAIN_DIR.exists():
    BASE_PATH = TEST_TRAIN_DIR
elif TEST_DIR.exists():
    BASE_PATH = TEST_DIR
else:
    BASE_PATH = TRAIN_DIR

CLASSES = {
    "Healthy"        : BASE_PATH / "Tomato___healthy",
    "Early Blight"   : BASE_PATH / "Tomato___Early_blight",
    "Late Blight"    : BASE_PATH / "Tomato___Late_blight",
    "Leaf Mold"      : BASE_PATH / "Tomato___Leaf_Mold",
    "Spider Mites"   : BASE_PATH / "Tomato___Spider_mites Two-spotted_spider_mite",
    "Bacterial Spot" : BASE_PATH / "Tomato___Bacterial_spot",
}

INSURANCE_TABLE = {
    "Healthy"        : {"severity": "None",     "severity_class": "badge-healthy",  "damage": 0,  "payout": 0,  "treatment": "No treatment needed"},
    "Early Blight"   : {"severity": "Moderate", "severity_class": "badge-moderate", "damage": 40, "payout": 50, "treatment": "Apply fungicide, remove infected leaves"},
    "Late Blight"    : {"severity": "Severe",   "severity_class": "badge-severe",   "damage": 75, "payout": 80, "treatment": "Immediate fungicide + isolate crop section"},
    "Leaf Mold"      : {"severity": "Mild",     "severity_class": "badge-mild",     "damage": 25, "payout": 30, "treatment": "Improve ventilation, apply copper fungicide"},
    "Spider Mites"   : {"severity": "Moderate", "severity_class": "badge-moderate", "damage": 45, "payout": 55, "treatment": "Apply miticide, increase humidity"},
    "Bacterial Spot" : {"severity": "Moderate", "severity_class": "badge-moderate", "damage": 35, "payout": 45, "treatment": "Copper-based bactericide, remove affected parts"},
}

# ─── FEATURE EXTRACTION ─────────────────────────────────────────────────────
def extract_features(img_input):
    if isinstance(img_input, str):
        img = cv2.imread(img_input)
    else:
        img = img_input
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img / 255.0

    hist_r = np.histogram(img_norm[:,:,0], bins=32, range=(0,1))[0]
    hist_g = np.histogram(img_norm[:,:,1], bins=32, range=(0,1))[0]
    hist_b = np.histogram(img_norm[:,:,2], bins=32, range=(0,1))[0]

    hsv    = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_h = np.histogram(hsv[:,:,0], bins=32, range=(0,180))[0]
    hist_s = np.histogram(hsv[:,:,1], bins=32, range=(0,256))[0]
    hist_v = np.histogram(hsv[:,:,2], bins=32, range=(0,256))[0]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feat, _ = hog(gray, pixels_per_cell=(16,16),
                      cells_per_block=(2,2), visualize=True)

    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp, bins=32, range=(0,32))

    gray_small = cv2.resize(gray, (64, 64))
    glcm = graycomatrix(gray_small, distances=[1], angles=[0],
                        levels=256, symmetric=True, normed=True)
    glcm_feats = [
        graycoprops(glcm, 'contrast')[0,0],
        graycoprops(glcm, 'correlation')[0,0],
        graycoprops(glcm, 'energy')[0,0],
        graycoprops(glcm, 'homogeneity')[0,0],
    ]

    stats = []
    for c in range(3):
        ch = img_norm[:,:,c]
        stats += [ch.mean(), ch.std(), float(np.mean((ch - ch.mean())**3))]

    return np.concatenate([hist_r, hist_g, hist_b,
                           hist_h, hist_s, hist_v,
                           hog_feat, lbp_hist, glcm_feats, stats])

# ─── HELPER FUNCTION FOR SPECIFICITY ───────────────────────────────────────
def compute_specificity(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    specificities = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        if tn + fp == 0:
            specificities.append(0)
        else:
            specificities.append(tn / (tn + fp))
    return np.mean(specificities)  # Macro average

# ─── TRAIN MODEL ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_model():
    X, y = [], []
    for label, path in CLASSES.items():
        if not os.path.exists(path):
            continue
        files = [f for f in os.listdir(path)
                 if f.lower().endswith(('.jpg','.png','.jpeg'))][:MAX_IMAGES]
        for f in files:
            try:
                feat = extract_features(os.path.join(path, f))
                X.append(feat)
                y.append(label)
            except:
                pass

    X = np.array(X)
    y = np.array(y)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    pca = PCA(n_components=100)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    lr = LogisticRegression(max_iter=2000, C=10, random_state=42)
    lr.fit(X_train_pca, y_train)

    dt = DecisionTreeClassifier(max_depth=10, min_samples_split=5, random_state=42)
    dt.fit(X_train_pca, y_train)

    rf = RandomForestClassifier(n_estimators=300, max_depth=20,
                                min_samples_split=5, min_samples_leaf=2,
                                max_features='sqrt', random_state=42, n_jobs=-1)
    rf.fit(X_train_pca, y_train)

    lr_acc = accuracy_score(y_test, lr.predict(X_test_pca))
    dt_acc = accuracy_score(y_test, dt.predict(X_test_pca))
    rf_acc = accuracy_score(y_test, rf.predict(X_test_pca))

    lr_pred = lr.predict(X_test_pca)
    dt_pred = dt.predict(X_test_pca)
    rf_pred = rf.predict(X_test_pca)

    num_classes = len(le.classes_)

    lr_precision = precision_score(y_test, lr_pred, average='macro', zero_division=0)
    lr_recall = recall_score(y_test, lr_pred, average='macro', zero_division=0)
    lr_specificity = compute_specificity(y_test, lr_pred, num_classes)

    dt_precision = precision_score(y_test, dt_pred, average='macro', zero_division=0)
    dt_recall = recall_score(y_test, dt_pred, average='macro', zero_division=0)
    dt_specificity = compute_specificity(y_test, dt_pred, num_classes)

    rf_precision = precision_score(y_test, rf_pred, average='macro', zero_division=0)
    rf_recall = recall_score(y_test, rf_pred, average='macro', zero_division=0)
    rf_specificity = compute_specificity(y_test, rf_pred, num_classes)

    lr_cm = confusion_matrix(y_test, lr_pred)
    dt_cm = confusion_matrix(y_test, dt_pred)
    rf_cm = confusion_matrix(y_test, rf_pred)

    return lr, dt, rf, le, scaler, pca, lr_acc, dt_acc, rf_acc, len(X), lr_precision, lr_recall, lr_specificity, dt_precision, dt_recall, dt_specificity, rf_precision, rf_recall, rf_specificity, lr_cm, dt_cm, rf_cm

# ─── PREDICT ────────────────────────────────────────────────────────────────
def predict(img_bgr, lr, dt, rf, le, scaler, pca):
    feat      = extract_features(img_bgr)
    f_scaled  = scaler.transform([feat])
    f_pca     = pca.transform(f_scaled)

    lr_pred = le.inverse_transform(lr.predict(f_pca))[0]
    dt_pred = le.inverse_transform(dt.predict(f_pca))[0]
    rf_pred = le.inverse_transform(rf.predict(f_pca))[0]
    rf_conf = max(rf.predict_proba(f_pca)[0]) * 100
    probs   = dict(zip(le.classes_, rf.predict_proba(f_pca)[0] * 100))

    return lr_pred, dt_pred, rf_pred, rf_conf, probs

# ─── SIDEBAR ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem 0;'>
        <div style='font-size:3rem;'>🌿</div>
        <div style='font-family:Syne,sans-serif; font-size:1.3rem;
                    font-weight:800; color:#69f07a;'>CropShield AI</div>
        <div style='font-size:0.75rem; color:#66bb6a; margin-top:0.3rem;'>
            Crop Insurance Assessment System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='color:#66bb6a; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>Farm Details</p>", unsafe_allow_html=True)

    farm_size   = st.number_input("Farm Size (acres)", min_value=0.1, value=2.0, step=0.5)
    crop_value  = st.number_input("Crop Value per Acre (₹)", min_value=1000, value=50000, step=5000)

    st.markdown("---")
    st.markdown("<p style='color:#66bb6a; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>Supported Diseases</p>", unsafe_allow_html=True)
    diseases = ["✅ Healthy", "🟡 Early Blight", "🔴 Late Blight",
                "🟠 Leaf Mold", "🟠 Spider Mites", "🟡 Bacterial Spot"]
    for d in diseases:
        st.markdown(f"<p style='font-size:0.85rem; color:#a5d6a7; margin:0.2rem 0;'>{d}</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='font-size:0.75rem; color:#4caf50; text-align:center;'>Based on PlantVillage Dataset<br>Classical ML — Random Forest</p>", unsafe_allow_html=True)

# ─── MAIN HEADER ────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌾 CropShield AI</h1>
    <p>AI-powered crop disease detection & insurance assessment system</p>
</div>
""", unsafe_allow_html=True)

# ─── LOAD / TRAIN MODEL ─────────────────────────────────────────────────────
if not any(os.path.exists(p) for p in CLASSES.values()):
    st.error("❌ Dataset not found! Make sure your dataset folder is set up correctly.")
    st.info("Expected structure examples: `dataset/train/Tomato___healthy/`, `dataset/test/train/Tomato___healthy/`, or `dataset/test/Tomato___healthy/`.")
    st.stop()

with st.spinner("🌱 Training models on your dataset... This takes 2–3 minutes on first run."):
    lr, dt, rf, le, scaler, pca, lr_acc, dt_acc, rf_acc, total_imgs, lr_precision, lr_recall, lr_specificity, dt_precision, dt_recall, dt_specificity, rf_precision, rf_recall, rf_specificity, lr_cm, dt_cm, rf_cm = train_model()

# ─── TABS ───────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Prediction", "Statistics"])

with tab1:
    # ─── MODEL STATS ────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Total Images</div>
            <div class="value">{total_imgs:,}</div>
            <div class="sub">training data</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Logistic Regression</div>
            <div class="value">{lr_acc*100:.1f}%</div>
            <div class="sub">accuracy</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Decision Tree</div>
            <div class="value">{dt_acc*100:.1f}%</div>
            <div class="sub">accuracy</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Random Forest ⭐</div>
            <div class="value">{rf_acc*100:.1f}%</div>
            <div class="sub">best model</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── UPLOAD + PREDICT ───────────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1.4], gap="large")

    with col_left:
        st.markdown("<p style='color:#81c784; font-size:0.85rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.5rem;'>Upload Crop Image</p>", unsafe_allow_html=True)
        uploaded = st.file_uploader("", type=["jpg","jpeg","png"],
                                     label_visibility="collapsed")

        if uploaded:
            pil_img = Image.open(uploaded).convert("RGB")
            st.image(pil_img, use_column_width=True,
                     caption="Uploaded leaf image")

            analyze_btn = st.button("🔍 Analyze Crop")
        else:
            st.markdown("""
            <div style='border: 2px dashed #2d5a2d; border-radius:12px;
                        padding: 3rem 1rem; text-align:center; color:#4caf50;'>
                <div style='font-size:2.5rem;'>🍃</div>
                <div style='font-size:0.9rem; margin-top:0.5rem;'>
                    Drop a tomato leaf image here
                </div>
            </div>
            """, unsafe_allow_html=True)
            analyze_btn = False

    with col_right:
        if uploaded and analyze_btn:
            with st.spinner("Analyzing..."):
                img_np  = np.array(pil_img)
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                lr_pred, dt_pred, rf_pred, rf_conf, probs = predict(
                    img_bgr, lr, dt, rf, le, scaler, pca)
                info = INSURANCE_TABLE[rf_pred]

            # ── Result ──
            severity_colors = {
                "None": "#69f07a", "Mild": "#ffee58",
                "Moderate": "#ffa726", "Severe": "#ff6b6b"
            }
            sev_color = severity_colors[info["severity"]]

            st.markdown(f"""
            <div class="result-box">
                <div style='font-size:0.75rem; color:#66bb6a; text-transform:uppercase;
                            letter-spacing:1.5px; margin-bottom:0.5rem;'>Detection Result</div>
                <h2 style='color:{sev_color};'>{rf_pred}</h2>
                <div class="confidence">Confidence: <strong>{rf_conf:.1f}%</strong> &nbsp;|&nbsp;
                    Severity: <strong style='color:{sev_color};'>{info["severity"]}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── All 3 models ──
            st.markdown("<br><p style='color:#66bb6a; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>All Model Predictions</p>", unsafe_allow_html=True)
            for mname, mpred in [("Logistic Regression", lr_pred),
                                  ("Decision Tree", dt_pred),
                                  ("Random Forest ⭐", rf_pred)]:
                st.markdown(f"""
                <div class="model-row">
                    <span class="model-name">{mname}</span>
                    <span class="model-pred">{mpred}</span>
                </div>""", unsafe_allow_html=True)

            # ── Probability bars ──
            st.markdown("<br><p style='color:#66bb6a; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px;'>Confidence per disease</p>", unsafe_allow_html=True)
            for disease, prob in sorted(probs.items(), key=lambda x: -x[1]):
                st.markdown(f"<p style='font-size:0.8rem; color:#a5d6a7; margin:0.2rem 0;'>{disease}</p>", unsafe_allow_html=True)
                st.progress(int(prob))

            # ── Treatment ──
            st.markdown(f"""
            <div style='background:#071a07; border:1px solid #1e3a1e; border-radius:10px;
                        padding:1rem 1.2rem; margin-top:1rem;'>
                <div style='font-size:0.75rem; color:#66bb6a; text-transform:uppercase;
                            letter-spacing:1px; margin-bottom:0.4rem;'>Recommended Treatment</div>
                <div style='color:#c8e6c9; font-size:0.9rem;'>{info["treatment"]}</div>
            </div>
            """, unsafe_allow_html=True)

        elif not uploaded:
            st.markdown("""
            <div style='height:100%; display:flex; align-items:center; justify-content:center;
                        padding: 4rem 2rem; text-align:center;'>
                <div>
                    <div style='font-size:3rem; margin-bottom:1rem;'>📊</div>
                    <div style='color:#4caf50; font-size:0.95rem;'>
                        Upload a tomato leaf image on the left<br>to see analysis results here
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─── INSURANCE SECTION ──────────────────────────────────────────────────────
if uploaded and analyze_btn:
    st.markdown("---")
    st.markdown("<p style='color:#81c784; font-size:1rem; font-family:Syne,sans-serif; font-weight:700;'>Insurance Assessment</p>", unsafe_allow_html=True)

    total_value  = farm_size * crop_value
    damage_amt   = total_value * (info["damage"] / 100)
    payout_amt   = total_value * (info["payout"] / 100)

    ins1, ins2, ins3, ins4 = st.columns(4)
    with ins1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Total Crop Value</div>
            <div class="value" style='font-size:1.4rem;'>₹{total_value:,.0f}</div>
            <div class="sub">{farm_size} acres × ₹{crop_value:,}</div>
        </div>""", unsafe_allow_html=True)
    with ins2:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Damage %</div>
            <div class="value" style='color:#ffa726;'>{info["damage"]}%</div>
            <div class="sub">crop loss estimate</div>
        </div>""", unsafe_allow_html=True)
    with ins3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">Estimated Loss</div>
            <div class="value" style='font-size:1.4rem; color:#ff6b6b;'>₹{damage_amt:,.0f}</div>
            <div class="sub">crop destroyed</div>
        </div>""", unsafe_allow_html=True)
    with ins4:
        st.markdown(f"""<div class="metric-card" style='border-color:#4caf50;'>
            <div class="label">Recommended Payout</div>
            <div class="value" style='font-size:1.4rem;'>₹{payout_amt:,.0f}</div>
            <div class="sub">{info["payout"]}% of total value</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background:#071a07; border:1px solid #2d5a2d; border-radius:12px;
                padding:1rem 1.5rem; margin-top:1rem; text-align:center;'>
        <span style='color:#81c784; font-size:0.8rem;'>Based on PM Fasal Bima Yojana guidelines &nbsp;·&nbsp;
        Disease: <strong style='color:#69f07a;'>{rf_pred}</strong> &nbsp;·&nbsp;
        Severity: <strong style='color:{sev_color};'>{info["severity"]}</strong></span>
    </div>
    """, unsafe_allow_html=True)

with tab2:
    st.markdown("### Model Performance Metrics")
    data = {
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
        'Accuracy': [lr_acc, dt_acc, rf_acc],
        'Precision': [lr_precision, dt_precision, rf_precision],
        'Sensitivity (Recall)': [lr_recall, dt_recall, rf_recall],
        'Specificity': [lr_specificity, dt_specificity, rf_specificity]
    }
    df = pd.DataFrame(data)
    st.dataframe(df.style.format({'Accuracy': '{:.3f}', 'Precision': '{:.3f}', 'Sensitivity (Recall)': '{:.3f}', 'Specificity': '{:.3f}'}))

    st.markdown("### Confusion Matrices")
    class_names = le.classes_
    cms = [('Logistic Regression', lr_cm), ('Decision Tree', dt_cm), ('Random Forest', rf_cm)]
    for model_name, cm in cms:
        st.subheader(f"{model_name}")
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
        ax.set_title(f'Confusion Matrix - {model_name}')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names)
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, cm[i, j], ha='center', va='center', 
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')
        st.pyplot(fig)
