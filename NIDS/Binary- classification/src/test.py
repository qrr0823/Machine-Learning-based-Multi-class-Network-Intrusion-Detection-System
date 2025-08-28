import torch
import numpy as np
import pandas as pd
import joblib
from torch.utils.data import DataLoader, TensorDataset
from evaluate import evaluate_model
from preprocessing import load_and_process_all
from CNN1D import CNN1D
from RNN_LSTM import LSTMModel
from CNNLSTMTIME import CNNLSTM  # 你的模型定义位置


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = torch.nn.CrossEntropyLoss()
seq_len = 25

# === Step 1: 加载数据 ===
train_df, y_train, val_df, y_val, test_df, y_test = load_and_process_all()

def create_sequence_data(features_df, labels, seq_len):
    X = features_df.values
    y = labels.values if isinstance(labels, pd.Series) else labels
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len + 1):
        X_seq.append(X[i:i + seq_len])
        y_seq.append(y[i + seq_len - 1])
    return np.array(X_seq), np.array(y_seq)

# 普通 tabular 用于 RF/CNN
X_test = test_df.values
y_test = y_test.values
# CNN1D 要用 2D 特征输入 (B, features)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)
cnn_test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=128)


# 序列数据用于 LSTM、CNN+LSTM
X_seq, y_seq = create_sequence_data(test_df, y_test, seq_len=seq_len)
X_seq_tensor = torch.tensor(X_seq, dtype=torch.float32)
y_seq_tensor = torch.tensor(y_seq, dtype=torch.long)
test_loader = DataLoader(TensorDataset(X_seq_tensor, y_seq_tensor), batch_size=128)

# === Step 2: 定义模型路径和类型 ===
model_configs = {
    "cnn": {
        "path": "/local/data/best_cnn1d_model.pth",
        "type": "torch",
        "class": CNN1D,
        "input_arg": "input_length",
        "input_shape": (X_test.shape[1],),
        "dataloader": cnn_test_loader   
    },
    "rnn": {
        "path": "/local/data/RNN(LSTM)_model.pth",
        "type": "torch",
        "class": LSTMModel,
        "input_arg": "input_size",  
        "input_shape": (seq_len, X_seq.shape[2])
    },
    "cnn_lstm": {
        "path": "/local/data/cnn_lstm_best_model.pth",
        "type": "torch",
        "class": CNNLSTM,
        "input_arg": "input_size",  
        "input_shape": (seq_len, X_seq.shape[2])
    },
    "rf": {
        "path": "/local/data/best_rf_model.joblib",
        "type": "sklearn"
    }
}

results = []

def evaluate_torch_model(model, dataloader):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = model(xb)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = outputs.argmax(1).cpu().numpy()
            all_labels.extend(yb.cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)
    return all_labels, all_preds, all_probs

# === Step 3: 加载并评估每个模型 ===
for name, cfg in model_configs.items():
    print(f"\n Evaluating model: {name}")

    if cfg["type"] == "torch":
        input_dim = cfg["input_shape"][-1]
        input_arg_name = cfg["input_arg"]
        model = cfg["class"](**{input_arg_name: input_dim}, num_classes=2).to(device)

        model.load_state_dict(torch.load(cfg["path"], map_location=device))
        model.eval()
        if name == "cnn" or name == "rf":
            y_true, y_pred, y_prob = evaluate_torch_model(model, cnn_test_loader)
        else:
            y_true, y_pred, y_prob = evaluate_torch_model(model, test_loader)

    elif cfg["type"] == "sklearn":
        model = joblib.load(cfg["path"])
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = np.zeros_like(y_pred)
        y_true = y_test[:len(y_pred)]

    # === Step 4: 通用评估 ===
    metrics = evaluate_model(
        y_test=np.array(y_true),
        y_pred=np.array(y_pred),
        y_prob=np.array(y_prob),
        save_prefix=name
    )

    results.append({
        "Model": name,
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1": metrics["f1"],

    })

# === Step 5: 汇总结果 ===
results_df = pd.DataFrame(results)
print("\n Model Comparison on Test Set:")
print(results_df.sort_values("F1", ascending=False).to_string(index=False))
