
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, classification_report, roc_curve, auc
)

def evaluate_model(y_test, y_pred, y_prob=None, save_prefix="model"):
    # metrics
    cm = confusion_matrix(y_test, y_pred)
    TN, FP, FN, TP = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    tpr = TP / (TP + FN) if (TP + FN) != 0 else 0
    fpr = FP / (FP + TN) if (FP + TN) != 0 else 0

    print("\n===== Model Performance Evaluation Metrics =====")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision    : {prec:.4f}")
    print(f"Recall (TPR) : {rec:.4f}")
    print(f"F1-score     : {f1:.4f}")
    print(f"TPR          : {tpr:.4f}")
    print(f"FPR          : {fpr:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show
    plt.savefig(f"{save_prefix}_confusion_matrix.png")
    plt.close()

    # ROC curve 
    if y_prob is not None:
        fpr_curve, tpr_curve, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr_curve, tpr_curve)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr_curve, tpr_curve, color='darkorange', lw=2,
                 label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show
        plt.savefig(f"{save_prefix}_roc_curve.png")
        plt.close()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tpr": tpr,
        "fpr": fpr,
        "confusion_matrix": cm
    }