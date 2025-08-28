import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
from preprocessing import load_and_process_all
from evaluate import evaluate_model, class_names
from CNN1D import CNN1D
import torch.nn as nn



# Step 1: Load test data
_, _, _, _, X_test, y_test = load_and_process_all()
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)
test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=128)

# Step 3: Define evaluation function
def evaluate(model, dataloader, criterion, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0
    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = model(xb)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(1).cpu().numpy()
            loss = criterion(outputs, yb)
            total_loss += loss.item()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())
            all_probs.extend(probs)
    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Loss: {total_loss / len(dataloader):.4f}, Test Acc: {acc:.4f}")
    return total_loss / len(dataloader), acc, all_labels, all_preds, all_probs

# Step 2: Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN1D(input_length=X_test_tensor.shape[1], num_classes=15).to(device)
model.load_state_dict(torch.load("/local/data/best_cnn1d_model.pth", map_location=device))
model.eval()
print("Model loaded.")

# Step 4: Run test evaluation
criterion = nn.CrossEntropyLoss()
_, _, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, device)

evaluate_model(
    y_test=np.array(y_true),
    y_pred=np.array(y_pred),
    y_prob=np.array(y_prob),
    save_prefix="cnn1d_test",
    class_names=class_names
)
