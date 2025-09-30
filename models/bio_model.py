import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

def load_data():
    # Load dataset
    data = pd.read_csv('data/heart.csv')

    # Features and target
    X = data.drop('target', axis=1)
    y = data['target']

    return X, y

def train_bio_model():
    X, y = load_data()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Save for SHAP and evaluation
    X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)

    return model, X_test_df, y_test

def predict_risk(model, input_data):
    # Make prediction and return probability
    prediction = model.predict(input_data)[0]
    confidence = model.predict_proba(input_data)[0][1] * 100
    return prediction, confidence
