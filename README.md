# 🌾 CropShield AI
### AI-Based Crop Image Analysis for Crop Insurance Assessment

![Python](https://img.shields.io/badge/Python-3.8+-green?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-brightgreen?style=flat-square&logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> A classical machine learning system that detects crop diseases from leaf images and automatically calculates insurance payout estimates for farmers.

---

## 📌 Problem Statement

Crop insurance assessment today relies on manual field inspections — slow, inconsistent, and sometimes biased. This project demonstrates how AI can automate preliminary damage assessment from a simple photograph.

**Farmer uploads photo → Disease detected → Insurance payout calculated instantly.**

---

## 🎯 Features

- 🔍 Detects **6 tomato leaf conditions** from uploaded images
- 🌿 Uses **classical ML only** — no deep learning required
- 💰 Calculates **insurance payout in ₹** based on disease severity
- 📊 Compares predictions from **3 ML models** side by side
- 🖥️ Clean **Streamlit web interface** with dark green theme

---

## 🦠 Supported Disease Classes

| Disease | Severity | Crop Damage |
|---|---|---|
| ✅ Healthy | None | 0% |
| 🟡 Early Blight | Moderate | 40% |
| 🔴 Late Blight | Severe | 75% |
| 🟠 Leaf Mold | Mild | 25% |
| 🟠 Spider Mites | Moderate | 45% |
| 🟡 Bacterial Spot | Moderate | 35% |

---

## 🧠 ML Pipeline

```
Raw Image
    ↓
Feature Extraction
  ├── Color Histogram (RGB + HSV)   → 192 features
  ├── HOG (edges & shapes)          → 1764 features
  ├── LBP (texture patterns)        → 32 features
  ├── GLCM (contrast, energy...)    → 4 features
  └── Statistical features          → 9 features
    ↓
StandardScaler (normalization)
    ↓
PCA — 1900+ features → 100 components
    ↓
3 Models trained:
  ├── Logistic Regression  (~72%)
  ├── Decision Tree        (~56%)
  └── Random Forest        (~77%) ⭐ best
    ↓
Insurance Calculator
  └── Disease → Damage % → Farm Size × Crop Value → ₹ Payout
```

---

## 🗂️ Project Structure

```
CropShield-AI/
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── .gitignore              ← Excludes dataset & cache
└── dataset/                ← ⚠️ NOT included (download below)
    └── test/
        ├── Tomato___healthy/
        ├── Tomato___Early_blight/
        ├── Tomato___Late_blight/
        ├── Tomato___Leaf_Mold/
        ├── Tomato___Spider_mites Two-spotted_spider_mite/
        └── Tomato___Bacterial_spot/
```

---

## 📥 Dataset Setup

This project uses the **PlantVillage Dataset** from Kaggle.

1. Download from: [New Plant Diseases Dataset — Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
2. Unzip the downloaded file
3. Create a `dataset/` folder in the project root
4. Place the `test/` folder inside `dataset/`
5. Your structure should match the tree above

---

## ⚙️ Installation & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/CropShield-AI.git
cd CropShield-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

App opens at: `http://localhost:8501`

> ⏳ First run takes 3–4 minutes to train models. After that it's instant (cached).

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| OpenCV | Image reading and resizing |
| scikit-image | HOG, LBP, GLCM feature extraction |
| scikit-learn | ML models, PCA, preprocessing |
| Streamlit | Web interface |
| NumPy | Feature array processing |
| Pillow | Image handling |

---

## 📊 Syllabus Topics Covered

| Topic | Where Used |
|---|---|
| Data Preprocessing | Resize, normalize, label encode |
| Feature Scaling | StandardScaler + Normalization |
| Encoding Categorical Data | LabelEncoder for class names |
| Logistic Regression | Model 1 — baseline |
| Decision Tree | Model 2 — interpretable rules |
| Random Forest + Ensemble | Model 3 — best accuracy |
| PCA | Dimensionality reduction |
| Supervised Learning | All 3 models |
| Unsupervised (PCA) | Feature reduction stage |

---

## 💡 Insurance Calculation Logic

```
Total Crop Value    = Farm Size (acres) × Crop Value per Acre (₹)
Estimated Loss      = Total Crop Value × Damage %
Recommended Payout  = Total Crop Value × Payout %
```

Payout % is slightly higher than Damage % to cover treatment costs and labour — based on PM Fasal Bima Yojana guidelines.

---

## 👩‍💻 Author

**Anushka** — Third Year, Electronics & Computer Science Engineering  
Vidyalankar Institute of Technology, Mumbai

---

## 📄 License

MIT License — free to use for educational purposes.
