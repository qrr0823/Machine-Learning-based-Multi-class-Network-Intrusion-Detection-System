import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from preprocessing import load_and_process_all
from evaluate import evaluate_model


# -------------------------
# Define CNN+LSTM Model
# -------------------------
class CNNLSTM(nn.Module):
    def __init__(self, input_length, num_classes):
        super(CNNLSTM, self).__init__()

        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.5)

        conv_output_length = input_length // 2  # after pooling
        self.lstm = nn.LSTM(input_size=64, hidden_size=200, batch_first=True)

        self.fc = nn.Linear(200, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, seq_len)
        x = F.relu(self.conv1(x))  # (B, 64, L)
        x = self.pool(x)           # (B, 64, L/2)
        x = self.dropout(x)
        x = x.permute(0, 2, 1)     # (B, L/2, 64) for LSTM
        output, (hn, cn) = self.lstm(x)  # (B, L/2, 200)
        out = self.fc(hn[-1])      # (B, num_classes)
        return out

# -------------------------
# Train and Evaluate Loops
# -------------------------
def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = model(xb)
            probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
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
X_train, y_train, X_val, y_val, _, _ = load_and_process_all()
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.long)

train_ds = TensorDataset(X_train_tensor, y_train_tensor)
val_ds = TensorDataset(X_val_tensor, y_val_tensor)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128)

# Initialize model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNLSTM(input_length=X_train_tensor.shape[1], num_classes=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss()

# Train model
for epoch in range(1, 30):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
    print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

# Final Evaluation
_, _, y_test, y_pred, y_prob = evaluate(model, val_loader, criterion, device)
metrics = evaluate_model(
    y_test=np.array(y_test),
    y_pred=np.array(y_pred),
    y_prob=np.array(y_prob),
    save_prefix="cnn_lstm"
)

save_path="/local/data/CNN+LSTM_model.pth"
torch.save(model.state_dict(), save_path)
print('MOdel is saved successfully!')