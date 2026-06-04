import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import warnings

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────
CSV_PATH    = "features_finals.csv"
TARGET_COL  = "point_diff"   # what we're predicting (regression)
DROP_COLS   = ["season", "game_num", "team_a", "team_b", "winner", TARGET_COL]

HIDDEN_DIMS = [64, 32, 16]   # change to add/remove layers
DROPOUT     = 0.3
LR          = 1e-3
EPOCHS      = 200
BATCH_SIZE  = 16


# NETWORK DEFINITION 
class NBAPredictor(nn.Module):
    """
    Simple MLP regressor.
    Input  → hidden layers → single output (predicted point differential).
    Positive output  →  team A wins.
    Negative output  →  team B wins.
    """
    def __init__(self, input_dim: int):
        super().__init__()

        layers = []
        in_dim = input_dim
        for h in HIDDEN_DIMS:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(DROPOUT),
            ]
            in_dim = h

        layers.append(nn.Linear(in_dim, 1))   # regression head
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# DATA LOADING
print("Loading features_finals.csv...")
df = pd.read_csv(CSV_PATH).dropna()

feature_cols = [c for c in df.columns if c not in DROP_COLS]
X = df[feature_cols].values.astype(np.float32)
y = df[TARGET_COL].values.astype(np.float32)
groups = df["season"].values   # keep full series in the same split


# TRAIN / TEST SPLIT 
# GroupShuffleSplit ensures no season leaks across train/test
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train_raw, X_test_raw = X[train_idx], X[test_idx]
y_train,     y_test     = y[train_idx], y[test_idx]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_test  = scaler.transform(X_test_raw).astype(np.float32)

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

print(f"Train: {len(train_ds)} games | Test: {len(test_ds)} games")
print(f"Features: {len(feature_cols)}")


# 4. TRAINING 
model     = NBAPredictor(input_dim=X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

print(f"\nTraining for {EPOCHS} epochs...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(xb)

    if epoch % 20 == 0:
        avg_loss = epoch_loss / len(train_ds)
        print(f"  Epoch {epoch:>3d}/{EPOCHS} — Loss: {avg_loss:.4f}")


#EVALUATION 
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for xb, yb in test_loader:
        preds = model(xb)
        all_preds.extend(preds.numpy())
        all_labels.extend(yb.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

mae           = mean_absolute_error(all_labels, all_preds)
winner_acc    = np.mean(np.sign(all_preds) == np.sign(all_labels)) * 100
baseline_mae  = mean_absolute_error(all_labels, np.zeros_like(all_labels))

print("\n")
print("  EVALUATION RESULTS")
print(f"  MAE (point diff)     : {mae:.2f} pts")
print(f"  Baseline MAE (zero)  : {baseline_mae:.2f} pts")
print(f"  Winner accuracy      : {winner_acc:.1f}%")


# SINGLE GAME PREDICTION 
def predict_game(features_dict: dict) -> dict:
    """
    Pass in a dict of features for a single matchup and get a prediction.

    Example:
        pred = predict_game({
            "a_pts_avg": 112.3, "b_pts_avg": 108.1,
            "delta_pts_avg": 4.2, "home_a": 1,
            ... (all feature_cols)
        })
        print(pred)
    """
    row = np.array([[features_dict[c] for c in feature_cols]], dtype=np.float32)
    row_scaled = scaler.transform(row).astype(np.float32)

    model.eval()
    with torch.no_grad():
        pred_diff = model(torch.tensor(row_scaled)).item()

    return {
        "predicted_point_diff": round(pred_diff, 2),
        "predicted_winner":     "team_a" if pred_diff > 0 else "team_b",
        "confidence":           round(abs(pred_diff), 2),
    }


# SAVE MODEL 
torch.save({
    "model_state":   model.state_dict(),
    "scaler_mean":   scaler.mean_,
    "scaler_scale":  scaler.scale_,
    "feature_cols":  feature_cols,
}, "nba_predictor.pt")
print("\nModel saved → nba_predictor.pt")