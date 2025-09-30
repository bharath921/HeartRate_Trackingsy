import shap
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def generate_shap_plots():
    # Load dataset
    data = pd.read_csv('data/heart.csv')

    # Features and target
    X = data.drop('target', axis=1)
    y = data['target']

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    # SHAP Explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)

    # ✅ Save SHAP summary plot to static/
    shap.summary_plot(shap_values[1], X, show=False)
    plt.tight_layout()
    plt.savefig("static/shap_summary.png", bbox_inches="tight")
    plt.close()

    # ✅ Save SHAP force plot to static/
    shap_force = shap.force_plot(explainer.expected_value[1],
                                 shap_values[1][0],
                                 X.iloc[0],
                                 matplotlib=False)
    shap.save_html("static/shap_force_plot.html", shap_force)

    print("✅ SHAP plots saved to static folder.")
