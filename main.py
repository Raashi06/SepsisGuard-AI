from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import joblib
import xgboost as xgb

app = FastAPI(title="SepsisGuard AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "corrected_models"

MODEL_PATH = MODEL_DIR / "xgb_corrected_v1.json"
IMPUTER_PATH = MODEL_DIR / "median_imputer.pkl"
FEATURES_PATH = MODEL_DIR / "corrected_feature_names.txt"

model = None
imputer = None
feature_names = []

model_status = "not loaded"
model_error = None


def load_model_files():
    global model, imputer, feature_names
    global model_status, model_error

    try:
        model = xgb.XGBClassifier()
        model.load_model(str(MODEL_PATH))

        imputer = joblib.load(IMPUTER_PATH)

        with open(FEATURES_PATH, "r") as file:
            feature_names = [
                line.strip()
                for line in file
                if line.strip()
            ]

        model_status = "loaded successfully"
        model_error = None

    except Exception as e:
        model_status = "failed"
        model_error = str(e)


@app.on_event("startup")
def startup_event():
    load_model_files()


@app.get("/")
def home():
    return {
        "message": "SepsisGuard AI Backend is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "api": "running"
    }


@app.get("/model-status")
def get_model_status():
    return {
        "model_status": model_status,
        "model_loaded": model is not None,
        "imputer_loaded": imputer is not None,
        "feature_count": len(feature_names),
        "model_error": model_error
    }