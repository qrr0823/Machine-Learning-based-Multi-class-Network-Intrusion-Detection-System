import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from preprocessing import load_and_process_all
from evaluate import evaluate_model
import matplotlib.pyplot as plt

# -------------------------
# Define CNN1D Model
# -------------------------
class CNN1D(nn.Module):
    def __init__(self, input_length, num_classes):
        super(CNN1D, self).__init__()

        self.conv1 = nn.Conv1d(1, 32, kernel_size=2)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=2)
        self.conv3 = nn.Conv1d(16, 16, kernel_size=2)
        self.conv4 = nn.Conv1d(16, 16, kernel_size=2)
        self.conv5 = nn.Conv1d(16, 16, kernel_size=2)

        self.dropout = nn.Dropout(p=0.5)
        self.pool = nn.MaxPool1d(kernel_size=2)

        # Compute flatten size dynamically
        def get_flattened_size():
            x = torch.zeros(1, 1, input_length)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            x = self.dropout(x)
            x = self.pool(x)
            return x.view(1, -1).size(1)
        
        flattened_size = get_flattened_size()

        self.fc1 = nn.Linear(flattened_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, seq_len)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))

        x = self.dropout(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x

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
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            outputs =  model(xb)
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
# Load datasets
X_train, y_train, X_val, y_val, _, _ = load_and_process_all()

# Convert to TensorDatasets
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.long)

train_ds = TensorDataset(X_train_tensor, y_train_tensor)
val_ds = TensorDataset(X_val_tensor, y_val_tensor)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128)

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN1D(input_length=X_train_tensor.shape[1], num_classes=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Train
# -------------------------
# Train with Early Stopping
# -------------------------
best_val_acc = 0
best_val_loss = float('inf')
patience = 10
counter = 0
best_model_path = "/local/data/best_cnn1d_model.pth"

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(1, 40):
    train_loss = train(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    _, train_acc, _, _, _ = evaluate(model, train_loader, criterion, device)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

    # Early stopping logic ...
    ...


    # Save best model based on validation accuracy
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f"Saved best model at epoch {epoch} with Val Acc={val_acc:.4f}")
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch}. Best Val Acc={best_val_acc:.4f}")
            break

# Load best model for final evaluation
model.load_state_dict(torch.load(best_model_path))
print("Loaded best model from early stopping.")

_, _, y_test, y_pred, y_prob = evaluate(model, val_loader, criterion, device)

metrics = evaluate_model(
    y_test=np.array(y_test),
    y_pred=np.array(y_pred),
    y_prob=np.array(y_prob),
    save_prefix="cnn1d"
)

epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(12, 5))
plt.suptitle("CNN1D Training Progress")

# Left：Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, label="Train Loss")
plt.plot(epochs, val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss over Epochs")
plt.legend()
plt.grid(True)

# Right：Accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracies, label="Train Acc")
plt.plot(epochs, val_accuracies, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy over Epochs")
plt.legend()
plt.grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("cnn1d_training_progress.png")
plt.show()
