"""
RAT v2.5 - Ranger Assessment Tool API
Hugging Face Spaces deployment
"""

import gradio as gr
import joblib
import numpy as np
import json
import os

# Load model and feature names
MODEL_PATH = "rat25_fitness_only_rf.joblib"
FEATURES_PATH = "rat25_fitness_only_feature_names.json"

model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, 'r') as f:
    feature_names = json.load(f)

print(f"Model loaded: {len(feature_names)} features")

def predict(
    deadlift: float,
    sdc_min: float,
    sdc_sec: float,
    hrp: float,
    plk_min: float,
    plk_sec: float,
    run2mi_min: float,
    run2mi_sec: float,
    ruck_hr: float,
    ruck_min: float,
    ruck_sec: float,
    run5mi_min: float,
    run5mi_sec: float,
    pullups: float,
    pushups: float,
    situps: float
):
    """Make a prediction based on fitness inputs."""
    
    # Convert times to seconds
    sdc_sec_total = (sdc_min or 0) * 60 + (sdc_sec or 0)
    plk_sec_total = (plk_min or 0) * 60 + (plk_sec or 0)
    run2mi_sec_total = (run2mi_min or 0) * 60 + (run2mi_sec or 0)
    ruck_sec_total = (ruck_hr or 0) * 3600 + (ruck_min or 0) * 60 + (ruck_sec or 0)
    run5mi_sec_total = (run5mi_min or 0) * 60 + (run5mi_sec or 0)
    
    # Build feature dict
    features = {
        "12-mi Time (h.mm)_sec": ruck_sec_total if ruck_sec_total > 0 else -1,
        "2MR RAW (mm.ss)_sec": run2mi_sec_total if run2mi_sec_total > 0 else -1,
        "Attempt 1 Score _pct": -1,
        "Attempt 2 Score _pct": -1,
        "Comp Exam Score _pct": -1,
        "Entrance Exam Score _norm20": -1,
        "Entrance Exam Score _pct_norm20": -1,
        "HRP RAW_num": hrp if hrp else -1,
        "Highest Score _pct": -1,
        "MDL RAW_num": deadlift if deadlift else -1,
        "OPORD 1 Points (25)_pct": -1,
        "OPORD 2 Points (75)_pct": -1,
        "OPORD 3 Points (100)_pct": -1,
        "PLK RAW (m.ss)_sec": plk_sec_total if plk_sec_total > 0 else -1,
        "Patrol_pct": -1,
        "RAT1 ACFT Score_sec": -1,
        "RPA 1 TOTAL_num": -1,
        "RPA2 5MI RUN_sec": run5mi_sec_total if run5mi_sec_total > 0 else -1,
        "RPA2 PULLUP_num": pullups if pullups else -1,
        "RPA2 Pushup_num": pushups if pushups else -1,
        "RPA2 SITUP_num": situps if situps else -1,
        "SDC RAW (m.ss)_sec": sdc_sec_total if sdc_sec_total > 0 else -1,
        "UTM Score_pct": -1,
        "Weight _num": -1,
        "already_ranger_num": 0,
        "class_num": 5,
        "primary_branch_num": 1,
        "prior_service_num": 0,
        "sex_num": 1
    }
    
    # Build feature array in correct order
    X = np.array([[features.get(f, -1) for f in feature_names]], dtype=np.float64)
    
    # Get probability
    proba = model.predict_proba(X)[0]
    prob_graduate = float(proba[1])
    
    # Generate assessment
    if prob_graduate >= 0.7:
        assessment = "HIGH LIKELIHOOD"
        color = "green"
    elif prob_graduate >= 0.5:
        assessment = "MODERATE LIKELIHOOD"
        color = "orange"
    else:
        assessment = "ADDITIONAL PREPARATION RECOMMENDED"
        color = "red"
    
    result = f"""
## Prediction: {prob_graduate*100:.0f}%

### {assessment}

Based on 1,061 historical IBOLC records. This is a statistical estimate, not a guarantee.

---
*Model: RAT v2.5 | RF Classifier | 5-Fold CV | No PII*
"""
    return result

# Create Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="3-Rep Max Deadlift (lbs)", value=None),
        gr.Number(label="Sprint-Drag-Carry (min)", value=None),
        gr.Number(label="Sprint-Drag-Carry (sec)", value=None),
        gr.Number(label="Hand-Release Push-Ups (reps)", value=None),
        gr.Number(label="Plank (min)", value=None),
        gr.Number(label="Plank (sec)", value=None),
        gr.Number(label="2-Mile Run (min)", value=None),
        gr.Number(label="2-Mile Run (sec)", value=None),
        gr.Number(label="12-Mile Ruck (hr)", value=None),
        gr.Number(label="12-Mile Ruck (min)", value=None),
        gr.Number(label="12-Mile Ruck (sec)", value=None),
        gr.Number(label="5-Mile Run (min)", value=None),
        gr.Number(label="5-Mile Run (sec)", value=None),
        gr.Number(label="Pull-Ups (reps)", value=None),
        gr.Number(label="Push-Ups (reps)", value=None),
        gr.Number(label="Sit-Ups (reps)", value=None),
    ],
    outputs=gr.Markdown(),
    title="Ranger Assessment Tool (R.A.T.) v2.5",
    description="Predicts Ranger School graduation probability from fitness metrics. Decision support only.",
    theme=gr.themes.Base(
        primary_hue="yellow",
        neutral_hue="gray",
    ),
    css="""
        .gradio-container {background-color: #0a0a0a}
        .gr-button-primary {background-color: #ffd700 !important; color: black !important}
    """
)

if __name__ == "__main__":
    demo.launch()
