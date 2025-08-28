import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names
from RNN_LSTM import LSTMModel, INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS # 从训练文件导入模型参数

# 最优模型路径（保持和训练时一致）
BEST_MODEL_PATH = "/local/data/best_lstm_model.pth"

def reshape_sequences(X_tensor, y_tensor, seq_len = 25):
    total_len = len(X_tensor) - (len(X_tensor) % seq_len)
    X_seq = X_tensor[:total_len].reshape(-1, seq_len, X_tensor.shape[1])
    y_seq = y_tensor[seq_len - 1:total_len:seq_len]
    return X_seq, y_seq

def test_model(model_path, seq_len):
    """
    在测试集上评估保存的最优 LSTM 模型
    """
    # === 1. 加载测试集 ===
    _, _, _, _, X_test, y_test = load_and_process_all()

    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)
    X_test_seq, y_test_seq = reshape_sequences(X_test_tensor, y_test_tensor, seq_len)

    test_ds = TensorDataset(X_test_seq, y_test_seq)
    test_loader = DataLoader(test_ds, batch_size=128)

    # === 2. 加载模型 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, num_classes=len(class_names), dropout_prob=0.3).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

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

    # === 4. 评估 ===
    evaluate_model(
        y_test=np.array(all_labels),
        y_pred=np.array(all_preds),
        y_prob=np.array(all_probs),
        save_prefix="lstm_test_multiclass",
        class_names=class_names
    )

if __name__ == "__main__":
    test_model(BEST_MODEL_PATH, seq_len = 25)
