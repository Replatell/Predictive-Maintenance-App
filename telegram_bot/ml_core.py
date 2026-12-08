"""Переиспользует артефакты десктоп-приложения (без переобучения)."""
import joblib
import numpy as np
import pandas as pd
from config import MODEL_DIR, FEATURES, TYPE_MAP, OLAP_PATH, CHARTS

MODEL_NAMES = {'LogisticRegression': 'Logistic Regression',
               'DecisionTreeClassifier': 'Decision Tree',
               'RandomForestClassifier': 'Random Forest',
               'GradientBoostingClassifier': 'Gradient Boosting',
               'KNeighborsClassifier': 'KNN'}
MODELS, SCALER = {}, None

def load():
    global MODELS, SCALER
    try:
        SCALER = joblib.load(MODEL_DIR / "scaler.pkl")
    except Exception:
        SCALER = None
    try:
        MODELS = joblib.load(MODEL_DIR / "all_models.pkl")
    except Exception:
        MODELS = {}
    if not MODELS:
        try:
            m = joblib.load(MODEL_DIR / "best_model.pkl")
            MODELS = {MODEL_NAMES.get(type(m).__name__, type(m).__name__): m}
        except Exception:
            MODELS = {}

def ready() -> bool:
    return bool(MODELS) and SCALER is not None

def olap():
    try:
        return pd.read_csv(OLAP_PATH, sep=None, engine="python")
    except Exception:
        return None

def default_model() -> str:
    df = olap()
    if df is not None and "F1-Score (macro)" in df.columns and len(df):
        best = df.loc[df["F1-Score (macro)"].idxmax(), "Model"]
        if best in MODELS:
            return best
    return next(iter(MODELS), None)

def metrics_for(name: str) -> str:
    df = olap()
    if df is None:
        return ""
    r = df[df["Model"] == name]
    if not len(r):
        return ""
    r = r.iloc[0]
    return f"Acc {r['Accuracy']:.3f} · F1 {r['F1-Score (macro)']:.3f} · AUC {r['ROC-AUC (ovr)']:.3f}"

def predict(model_name: str, vals: dict):
    model = MODELS[model_name]
    row = [TYPE_MAP[vals["type"]], vals["air"], vals["proc"],
           vals["rpm"], vals["torque"], vals["wear"]]
    X = pd.DataFrame([row], columns=FEATURES)
    proba = model.predict_proba(SCALER.transform(X))[0]
    probs = {cls: float(p) for cls, p in zip(model.classes_, proba)}
    best = max(probs, key=probs.get)
    return best, probs

def chart_path(i: int):
    p = MODEL_DIR / CHARTS[i][1]
    return p if p.exists() else None