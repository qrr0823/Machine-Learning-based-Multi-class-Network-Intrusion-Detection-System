import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names

# Load datasets and reshape dataframe
train_df, y_train, val_df, y_val, _, _ = load_and_process_all()

seq_len = 25
# def create_sequence_data(features_df, labels, seq_len):
#     X = features_df.values
#     y = labels.values if isinstance(labels, pd.Series) else labels
#     total_len = len(X) - (len(X) % seq_len)
#     X_seq = X[:total_len].reshape(-1, seq_len, X.shape[1])
#     y_seq = y[seq_len - 1:total_len:seq_len]

#     return np.array(X_seq), np.array(y_seq)
def create_sequence_data(features_df, labels, seq_len):
    X = features_df.values
    y = labels.values if isinstance(labels, pd.Series) else labels
    total_len = len(X) - (len(X) % seq_len)

    X_seq, y_seq = [], []
    step = seq_len // 2   # 50% 覆盖
    for start in range(0, total_len - seq_len + 1, step):
        end = start + seq_len
        X_seq.append(X[start:end])
        y_seq.append(y[end - 1])  # 用最后一个 flow 的 label

    return np.array(X_seq), np.array(y_seq)


# -------------------------
# Define CNN+LSTM Model
# -------------------------
class CNNLSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CNNLSTM, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.5)

        self.lstm = nn.LSTM(input_size=64, hidden_size=200, batch_first=True)
        self.fc = nn.Linear(200, num_classes)

    def forward(self, x):  # x: (B, seq_len, features)
        x = x.permute(0, 2, 1)  # (B, features, seq_len)
        x = F.relu(self.conv1(x))  # (B, 64, seq_len)
        x = self.pool(x)           # (B, 64, seq_len//2)
        x = self.dropout(x)
        x = x.permute(0, 2, 1)     # (B, seq_len//2, 64)
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out

# -------------------------
# Train and Evaluate Loops
# -------------------------
def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss, total_correct, total_samples = 0, 0, 0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_correct += (preds.argmax(1) == yb).sum().item()
        total_samples += yb.size(0)
    return total_loss / len(dataloader), total_correct / total_samples

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = model(xb)
            probs = F.softmax(outputs, dim=1).cpu().numpy()  # ← 保留全部类别概率
            preds = outputs.argmax(1).cpu().numpy()
            loss = criterion(outputs, yb)
            total_loss += loss.item()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())
            all_probs.extend(probs)
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc, all_labels, all_preds, all_probs

# -------------------------
# Main Training Script
# -------------------------


# Load dataset
X_train_seq, y_train_seq = create_sequence_data(train_df, y_train, seq_len=seq_len)
X_val_seq,   y_val_seq   = create_sequence_data(val_df,   y_val,   seq_len=seq_len)

X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_seq, dtype=torch.long)
X_val_tensor   = torch.tensor(X_val_seq, dtype=torch.float32)
y_val_tensor   = torch.tensor(y_val_seq, dtype=torch.long)

train_ds = TensorDataset(X_train_tensor, y_train_tensor)
val_ds   = TensorDataset(X_val_tensor,   y_val_tensor)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=128)

# Initialize model
seq_len = X_train_tensor.shape[1]
input_size = X_train_tensor.shape[2]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = len(class_names)
model = CNNLSTM(input_size=X_train_tensor.shape[2], num_classes=NUM_CLASSES).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
best_val_acc = 0
counter = 0
patience = 15
best_model_path = "/local/data/cnn_lstm_best_model.pth"

# # Train model
# for epoch in range(1, 40):
#     train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
#     val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)

#     train_losses.append(train_loss)
#     val_losses.append(val_loss)
#     train_accuracies.append(train_acc)
#     val_accuracies.append(val_acc)

#     print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

#   # === Early Stopping and Best Model Saving ===
#     if val_acc > best_val_acc:
#         best_val_acc = val_acc
#         counter = 0
#         torch.save(model.state_dict(), best_model_path)
#         print(f"Saved best model at epoch {epoch} with Val Acc={val_acc:.4f}")
#     else:
#         counter += 1
#         if counter >= patience:
#             print(f"Early stopping triggered at epoch {epoch}. Best Val Acc={best_val_acc:.4f}")
#             break


# import matplotlib.pyplot as plt

# epochs = range(1, len(train_losses) + 1)
# plt.figure(figsize=(12, 5))
# plt.suptitle("CNN-LSTM Training Progress")

# # Left：Loss
# plt.subplot(1, 2, 1)
# plt.plot(epochs, train_losses, label="Train Loss")
# plt.plot(epochs, val_losses, label="Val Loss")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("Loss over Epochs")
# plt.legend()
# plt.grid(True)

# # Right：Accuracy
# plt.subplot(1, 2, 2)
# plt.plot(epochs, train_accuracies, label="Train Acc")
# plt.plot(epochs, val_accuracies, label="Val Acc")
# plt.xlabel("Epoch")
# plt.ylabel("Accuracy")
# plt.title("Accuracy over Epochs")
# plt.legend()
# plt.grid(True)

# plt.tight_layout(rect=[0, 0, 1, 0.95])
# plt.savefig("cnn_lstm_training_progress.png")


# # === Load best model before final evaluation ===
# model.load_state_dict(torch.load(best_model_path))
# model.eval()
# print("Loaded best model for final evaluation.")

# val_preds, val_labels = [], []
# all_probs = []
# with torch.no_grad():
#     for xb, yb in val_loader:
#         xb, yb = xb.to(device), yb.to(device)
#         logits = model(xb)
#         probs = torch.softmax(logits, dim=1).cpu().numpy()
#         preds = logits.argmax(1).cpu().numpy()

#         val_preds.extend(preds)
#         val_labels.extend(yb.cpu().numpy())
#         all_probs.extend(probs)

# y_true = np.array(val_labels)
# y_pred = np.array(val_preds)
# y_prob = np.array(all_probs)
# from evaluate import evaluate_model, class_names

# assert len(class_names) == NUM_CLASSES
# evaluate_model(
#     y_test=np.array(y_true),
#     y_pred=np.array(y_pred),
#     y_prob=np.array(y_prob),
#     save_prefix="lstm_multiclass",
#     class_names=class_names 
# )