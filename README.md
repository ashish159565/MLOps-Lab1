# 🔢 Digits Classifier with FastAPI & Streamlit

This project extends the **MLOps Lab** assignment by building a **machine learning model** to classify handwritten digits (0–9) from the [scikit-learn Digits dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#optical-recognition-of-handwritten-digits-dataset).  
It exposes the model as a REST API using **FastAPI** and provides a user-friendly frontend using **Streamlit**.


## 🚀 Features

### Backend (FastAPI)
- Trained a `RandomForestClassifier` on the sklearn Digits dataset.
- Implemented REST endpoints:
  - `/predict` → Predicts a digit from 64 pixel values.
  - `/predict_proba` → Returns prediction + probability distribution across all classes.
  - `/health` → Health check endpoint.
  - `/model_info` → Provides model type, dataset info, accuracy, and number of classes.
- Interactive API documentation available at `/docs`.

### Frontend (Streamlit)
- Select a digit (0–9) and browse real examples from the dataset.
- Upload handwritten digit images (PNG/JPG), automatically resized to 8×8 for prediction.
- Display predicted digit and probability distribution in a clean UI.
- Removed JSON upload and manual grid input for a simpler user experience.

## 📂 Project Structure

MLOps-Lab1/
├── models/
│   └── digits_model.pkl        # Saved trained model
├── src/
│   ├── train.py                # Script to train and save model
│   ├── predict.py              # Prediction utilities (load & run model)
│   ├── schemas.py              # Pydantic models for request/response
│   ├── main.py                 # FastAPI backend with endpoints
│   └── Dashboard.py            # Streamlit frontend
├── requirements.txt            # Dependencies
└── README.md                   # Project documentation

## ⚙️ Setup Instructions

### 1) Clone Repository & Install Dependencies
```bash
git clone <your-repo-url>
cd MLOps-Lab1
pip install -r requirements.txt
```
> Use Python **3.9.x** (tested on `3.9.23`).

---

### 2) Set PYTHONPATH
Export the project root to `PYTHONPATH` so local imports work:
```bash
export PYTHONPATH=$PWD
```

---

### 3) Train the Model
```bash
python src/train.py
```
This creates `models/digits_model.pkl`.

---

### 4) Run FastAPI Backend
```bash
uvicorn src.main:app --reload
```
- API: `http://127.0.0.1:8000`  
- Docs: `http://127.0.0.1:8000/docs`

---

### 5) Run Streamlit Frontend
```bash
streamlit run src/Dashboard.py
```
- Dashboard: `http://localhost:8501`

## ✨ Author

**Ashish Gajjela**  
Master of Science in Artificial Intelligence  
Northeastern University, Boston  
