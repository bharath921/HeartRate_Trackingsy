# utils/evaluation.py

from models.bio_model import train_bio_model
from utils.preprocessing import preprocess_input

def predict_risk(input_df):
    # Load trained model
    model, _, _ = train_bio_model()

    # Preprocess input if needed
    processed = preprocess_input(input_df)

    # Make prediction
    prediction = model.predict(processed)[0]
    probability = model.predict_proba(processed)[0][1]

    # Return result label and confidence
    result = 'Heart Disease Detected' if prediction == 1 else 'No Heart Disease'
    return result, probability
