import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import matplotlib.colors as colors
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, classification_report, roc_curve, auc, roc_auc_score
)

class_names = [
    'Benign',                    # 0
    'Bot',                       # 1
    'Brute Force -Web',          # 2
    'Brute Force -XSS',          # 3
    'DDOS attack-HOIC',          # 4
    'DDOS attack-LOIC-UDP',      # 5
    'DDoS attacks-LOIC-HTTP',    # 6
    'DoS attacks-GoldenEye',     # 7
    'DoS attacks-Hulk',         # 8
    'DoS attacks-SlowHTTPTest', # 9
    'DoS attacks-Slowloris',    #10
    'FTP-BruteForce',           #11
    'Infilteration',             #12
    'SQL Injection',             #13
    'SSH-Bruteforce',            #14
]


def evaluate_model(y_test, y_pred, y_prob=None, save_prefix="model", class_names=class_names):
    # Basic metrics

# # 过滤 support=0 的类别
#     labels_present = sorted(set(y_test))
#     mask = [y in labels_present for y in y_test]

# # 取只包含实际类别的 y_test, y_pred
#     y_test_filtered = [y for y in y_test if y in labels_present]
#     y_pred_filtered = [p for (p, y) in zip(y_pred, y_test) if y in labels_present]

    # acc = accuracy_score(y_test_filtered, y_pred_filtered)
    # prec_macro = precision_score(y_test_filtered, y_pred_filtered, average='macro', zero_division=0)
    # rec_macro = recall_score(y_test_filtered, y_pred_filtered, average='macro', zero_division=0)
    # f1_macro = f1_score(y_test_filtered, y_pred_filtered, average='macro', zero_division=0)
    # prec_weighted = precision_score(y_test_filtered, y_pred_filtered, average='weighted', zero_division=0)
    # rec_weighted = recall_score(y_test_filtered, y_pred_filtered, average='weighted', zero_division=0)
    # f1_weighted = f1_score(y_test_filtered, y_pred_filtered, average='weighted', zero_division=0)

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    prec_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Confusion matrix
    labels = list(range(len(class_names))) 
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    print("\n===== Model Performance Evaluation Metrics (Multi-class) =====")
    print(f"Accuracy             : {acc:.4f}")
    print(f"Macro Precision      : {prec_macro:.4f}")
    print(f"Macro Recall         : {rec_macro:.4f}")
    print(f"Macro F1-score       : {f1_macro:.4f}")
    print(f"Weighted Precision   : {prec_weighted:.4f}")
    print(f"Weighted Recall      : {rec_weighted:.4f}")
    print(f"Weighted F1-score    : {f1_weighted:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, labels=list(range(len(class_names))), zero_division=0))

    # Plot Confusion Matrix
    plt.figure(figsize=(0.7 * num_classes + 3, 0.7 * num_classes + 3))
    cm_for_color = cm.astype(float).copy()
    cm_for_color[cm_for_color == 0] = 0.5  # 给 0 值一个很小的正数
    plt.figure(figsize=(0.7 * num_classes + 3, 0.7 * num_classes + 3))
    sns.heatmap(
        cm_for_color,                      
        annot=cm,                       
        fmt="d",                         
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        norm=colors.LogNorm(vmin=0.5, vmax=cm_for_color.max()),  # 对数缩放，增强对比
        cbar_kws={"label": "Log Scale Count"}
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_confusion_matrix.png")
    plt.close()

    # ROC Curves for multi-class
    if y_prob is not None and len(np.unique(y_test)) > 2:
        from sklearn.preprocessing import label_binarize
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        n_classes = y_test_bin.shape[1]

        plt.figure(figsize=(7, 6))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'Class {class_names[i]} (AUC = {roc_auc:.2f})')

        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve (One-vs-Rest)')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"{save_prefix}_roc_curve_multiclass.png")
        plt.close()

        # Overall macro AUC
        if y_prob.shape[1] != y_test_bin.shape[1]:
            print(f"[Warning] y_prob has {y_prob.shape[1]} classes but y_test_bin has {y_test_bin.shape[1]} classes. Trimming to match.")
            y_prob = y_prob[:, :y_test_bin.shape[1]]
        macro_auc = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
        print(f"\nMacro-Average AUC    : {macro_auc:.4f}")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm
    }
