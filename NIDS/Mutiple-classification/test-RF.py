import joblib
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names

# === Step 1: Load datasets ===
_, _, _, _, X_test, y_test = load_and_process_all()

# === Step 2: Load the saved RandomForest model ===
rf_model = joblib.load("/local/data/best_rf_model.joblib")
print("RandomForest model loaded.")

# === Step 3: Predict on test set ===
y_test_pred = rf_model.predict(X_test)
y_test_prob = rf_model.predict_proba(X_test)

# === Step 4: Evaluate on test set ===
evaluate_model(
    y_test,
    y_test_pred,
    y_prob=y_test_prob,
    save_prefix="RF_TEST_multiclass",
    class_names=class_names
)
