import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from preprocessing import load_and_process_all
from evaluate import evaluate_model

# Step 1: Load datasets
X_train, y_train, X_val, y_val, X_test, y_test = load_and_process_all()

# Model training
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

y_test_pred = rf_model.predict(X_test)
y_test_prob = rf_model.predict_proba(X_test)[:, 1] 

evaluate_model(y_test, y_test_pred, y_prob=y_test_prob, save_prefix="RF")


# Save best model
save_path = "/local/data/best_rf_model.joblib"
joblib.dump(rf_model, save_path)
print(f"RF model saved to: {save_path}")