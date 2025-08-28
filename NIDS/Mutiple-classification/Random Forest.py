import joblib
from sklearn.ensemble import RandomForestClassifier
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names


# Step 1: Load datasets
X_train, y_train, X_val, y_val, X_test, y_test = load_and_process_all()

# Step 2: Train RandomForest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

# Step 3: Predict
y_val_pred = rf_model.predict(X_val)
y_val_prob = rf_model.predict_proba(X_val)  

# Step 4: Evaluate
evaluate_model(y_val, y_val_pred, y_prob=y_val_prob, save_prefix="RF_VAL_multiclass", class_names=class_names)

# Step 5: Save model
joblib.dump(rf_model, "/local/data/best_rf_model.joblib")
print("RandomForest model saved.")
