import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from preprocessing import load_and_process_all
import numpy as np
from evaluate import evaluate_model, class_names
import matplotlib.pyplot as plt

# Input parameters
INPUT_SIZE = 20
HIDDEN_SIZE = 64
NUM_LAYERS = 2
LEARNING_RATE = 0.001

# Load datasets and reshape dataframe
X_train, y_train, X_val, y_val, _, _ = load_and_process_all()
print("Number of features in input:", X_train.shape[1])

def to_tensor(X, y):
    return torch.tensor(X.values, dtype=torch.float32), torch.tensor(y.values, dtype=torch.long)

# Calculate proper length of sequence based on average flow duration
avg_flow_duration = X_train['Flow Duration'].mean()  
seq_len = max(25, int(avg_flow_duration / 0.1)) 
# def reshape_sequences(X_tensor, y_tensor, seq_len):
#     total_len = len(X_tensor) - (len(X_tensor) % seq_len)
#     X_seq = X_tensor[:total_len].reshape(-1, seq_len, X_tensor.shape[1])
#     y_seq = y_tensor[seq_len - 1:total_len:seq_len]
#     return X_seq, y_seq

def reshape_sequences_with_stride(X_tensor, y_tensor, seq_len, stride=None):
    if stride is None: stride = seq_len // 2  # 50% 重叠
    X_np = X_tensor.numpy(); y_np = y_tensor.numpy()
    X_seq, y_seq = [], []
    for start in range(0, len(X_np) - seq_len + 1, stride):
        X_seq.append(X_np[start:start+seq_len])
        y_seq.append(y_np[start+seq_len-1])
    return torch.tensor(np.array(X_seq), dtype=torch.float32), torch.tensor(np.array(y_seq), dtype=torch.long)

X_train_tensor, y_train_tensor = to_tensor(X_train, y_train)
X_val_tensor, y_val_tensor = to_tensor(X_val, y_val)

X_train_seq, y_train_seq = reshape_sequences_with_stride(X_train_tensor, y_train_tensor, seq_len, stride=seq_len//2)
X_val_seq,   y_val_seq   = reshape_sequences_with_stride(X_val_tensor,   y_val_tensor,   seq_len, stride=seq_len//2)


# X_train_seq, y_train_seq = reshape_sequences(X_train_tensor, y_train_tensor, seq_len)
# X_val_seq, y_val_seq = reshape_sequences(X_val_tensor, y_val_tensor, seq_len)

train_ds = TensorDataset(X_train_seq, y_train_seq)
val_ds = TensorDataset(X_val_seq, y_val_seq)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128)

# Define RNN(LSTM) Model
class LSTMModel(nn.Module):
    def __init__(self, input_size=20, hidden_size=64, num_layers=2, num_classes=15, dropout_prob=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout_prob)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)

# Model training and evaluation
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, 15, 0.3).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

# EPOCHS = 40
# best_val_acc = 0
# patience = 10
# counter = 0
# best_model_path = "/local/data/best_lstm_model.pth"

# train_losses = []
# val_losses = []
# train_accuracies = []
# val_accuracies = []


# for epoch in range(1, EPOCHS + 1):
#     # === Training ===
#     model.train()
#     train_loss = 0
#     train_correct = 0
#     total_train = 0

#     for xb, yb in train_loader:
#         xb, yb = xb.to(device), yb.to(device)
#         optimizer.zero_grad()
#         out = model(xb)
#         loss = criterion(out, yb)
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item()

#         preds = out.argmax(1)
#         train_correct += (preds == yb).sum().item()
#         total_train += yb.size(0)

#     train_acc = train_correct / total_train
#     avg_train_loss = train_loss / len(train_loader)

#     # === Validation ===
#     model.eval()
#     val_loss = 0
#     val_correct = 0
#     total_val = 0
#     val_preds, val_labels = [], []

#     with torch.no_grad():
#         for xb, yb in val_loader:
#             xb, yb = xb.to(device), yb.to(device)
#             out = model(xb)
#             loss = criterion(out, yb)
#             val_loss += loss.item()

#             preds = out.argmax(1)
#             val_correct += (preds == yb).sum().item()
#             total_val += yb.size(0)

#             val_preds.extend(preds.cpu().numpy())
#             val_labels.extend(yb.cpu().numpy())

#     val_acc = val_correct / total_val
#     avg_val_loss = val_loss / len(val_loader)

#     train_losses.append(avg_train_loss)
#     val_losses.append(avg_val_loss)
#     train_accuracies.append(train_acc)
#     val_accuracies.append(val_acc)


#     print(f"Epoch {epoch:02d}: "
#           f"Train Loss = {avg_train_loss:.4f}, Train Acc = {train_acc:.4f} | "
#           f"Val Loss = {avg_val_loss:.4f}, Val Acc = {val_acc:.4f}")
#         # === Early Stopping and Best Model Saving ===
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

# epochs = range(1, len(train_losses) + 1)
# plt.figure(figsize=(12, 5))
# plt.suptitle("LSTM Training Progress")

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
# plt.savefig("lstm_training_progress.png")
# plt.show()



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

# evaluate_model(
#     y_test=np.array(y_true),
#     y_pred=np.array(y_pred),
#     y_prob=np.array(y_prob),
#     save_prefix="lstm_multiclass",
#     class_names=class_names 
# )




