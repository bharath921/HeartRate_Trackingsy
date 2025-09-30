
from flask import Flask, render_template, request
import pandas as pd
from models.bio_model import train_bio_model, predict_risk

app = Flask(__name__)

# Train model once when the server starts
model, X_test_df, y_test = train_bio_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        # Create DataFrame from input
        input_df = pd.DataFrame([input_features], columns=X_test_df.columns)

        # Get prediction and confidence
        prediction, confidence = predict_risk(model, input_df)
        result_text = "💓 Heart Disease Detected" if prediction == 1 else "✅ No Heart Disease Detected"

        return render_template('result.html',
                               prediction=result_text,
                               confidence=round(confidence * 100, 2))  # Convert to percentage
    except Exception as e:
        return f"Something went wrong: {e}"

if __name__ == '__main__':
    # Generate SHAP plots before launching Flask
    from models.shap_model import generate_shap_plots
    generate_shap_plots()
    
    app.run(debug=True)
