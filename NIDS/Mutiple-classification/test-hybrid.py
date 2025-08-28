import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names

# === 最优模型路径（与训练阶段保持一致）===
BEST_MODEL_PATH = "/local/data/cnn_lstm_best_model.pth"

# === 如果 CNNLSTM 定义在单独文件，请这样导入 ===
# from cnn_lstm import CNNLSTM
# 若没有单独文件，可在此粘贴与你训练时完全一致的 CNNLSTM 定义

# —— 与训练一致的 CNN+LSTM 模型（如你没有单独文件时，取消注释使用）——
import torch.nn as nn
import torch.nn.functional as F
class CNNLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CNNLSTM, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.5)
        self.lstm = nn.LSTM(input_size=64, hidden_size=200, batch_first=True)
        self.fc = nn.Linear(200, num_classes)

    def forward(self, x):  # x: (B, seq_len, features)
        x = x.permute(0, 2, 1)         # (B, features, seq_len)
        x = F.relu(self.conv1(x))      # (B, 64, seq_len)
        x = self.pool(x)               # (B, 64, seq_len//2)
        x = self.dropout(x)
        x = x.permute(0, 2, 1)         # (B, seq_len//2, 64)
        _, (hn, _) = self.lstm(x)      # hn: (num_layers, B, 200)
        out = self.fc(hn[-1])          # (B, num_classes)
        return out

# === 与 LSTM 测试脚本一致的序列重排函数 ===
def reshape_sequences(X_tensor, y_tensor, seq_len=25):
    total_len = len(X_tensor) - (len(X_tensor) % seq_len)
    X_seq = X_tensor[:total_len].reshape(-1, seq_len, X_tensor.shape[1])
    y_seq = y_tensor[seq_len - 1:total_len:seq_len]
    return X_seq, y_seq

def test_model(model_path, seq_len=25):
    """
    在测试集上评估保存的最优 CNN+LSTM 模型
    """
    # === 1. 加载测试集（保持与训练相同的预处理/排序）===
    _, _, _, _, X_test, y_test = load_and_process_all()

    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)
    X_test_seq, y_test_seq = reshape_sequences(X_test_tensor, y_test_tensor, seq_len)

    test_ds = TensorDataset(X_test_seq, y_test_seq)
    test_loader = DataLoader(test_ds, batch_size=128)

    # === 2. 构建模型并加载权重 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(class_names)
    input_size = X_test_seq.shape[2]  # 特征数

    model = CNNLSTM(input_size=input_size, num_classes=num_classes).to(device)

    map_loc = None if torch.cuda.is_available() else torch.device("cpu")
    state_dict = torch.load(model_path, map_location=map_loc)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded best CNN+LSTM model from: {model_path}")

    # === 3. 推理 ===
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())
            all_probs.extend(probs)

    # === 4. 评估（保存混淆矩阵/ROC/报告）===
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    assert len(class_names) == num_classes
    evaluate_model(
        y_test=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        save_prefix="cnn_lstm_test_multiclass",
        class_names=class_names
        # 如果你的 evaluate_model 支持 output_dir，可加：output_dir="results"
    )

if __name__ == "__main__":
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(f"Best model not found: {BEST_MODEL_PATH}")
    test_model(BEST_MODEL_PATH, seq_len=25)
