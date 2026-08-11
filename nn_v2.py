import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Parametres generaux
TARGET = "accident_risk"
ID_COL = "id"
SEED = 42
BATCH_SIZE = 4096
EPOCHS = 30
LR = 1e-3
# Chargement des donnees
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")
# Preparation des donnees
y = train_df[TARGET].astype(np.float32).to_numpy(copy=False)
X_train_df = train_df.drop(columns=[TARGET, ID_COL])
X_test_df  = test_df.drop(columns=[ID_COL])
# Encodage one hot commun train et test
X_all = pd.concat([X_train_df, X_test_df], axis=0, ignore_index=True)
cat_cols = X_all.select_dtypes(include=["object"]).columns
X_all = pd.get_dummies(X_all, columns=cat_cols)
bool_cols = X_all.select_dtypes(include=["bool"]).columns
X_all[bool_cols] = X_all[bool_cols].astype(np.int64)
X_train_all = X_all.iloc[:len(X_train_df)].copy()
X_test_all  = X_all.iloc[len(X_train_df):].copy()
# Normalisation avec statistiques du train uniquement
mu = X_train_all.mean(axis=0)
sigma = X_train_all.std(axis=0).replace(0, 1)
X_train_all = (X_train_all - mu) / sigma
X_test_all  = (X_test_all - mu) / sigma
# Separation train / validation
N = len(X_train_all)
rng = np.random.default_rng(SEED)
idx = rng.permutation(N)
split = int(0.8 * N)
tr_idx, va_idx = idx[:split], idx[split:]
# Conversion numpy rapide
X_train_np = X_train_all.to_numpy(dtype=np.float32, copy=False)
X_test_np  = X_test_all.to_numpy(dtype=np.float32, copy=False)
X_tr = X_train_np[tr_idx]
y_tr = y[tr_idx]
X_va = X_train_np[va_idx]
y_va = y[va_idx]
# Creation des tenseurs
device = "cpu"
X_tr_t = torch.from_numpy(X_tr)
y_tr_t = torch.from_numpy(y_tr).view(-1, 1)
X_va_t = torch.from_numpy(X_va)
y_va_t = torch.from_numpy(y_va).view(-1, 1)
X_te_t = torch.from_numpy(X_test_np)
# Modele reseau de neurones V2
# Architecture:
# Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear
class MLP_V2(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

model = MLP_V2(X_tr_t.shape[1]).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Boucle entrainement

def run_epoch_train():
    model.train()
    perm = torch.randperm(X_tr_t.size(0))
    total_loss = 0.0

    for i in range(0, X_tr_t.size(0), BATCH_SIZE):
        idxb = perm[i:i+BATCH_SIZE]
        xb = X_tr_t[idxb]
        yb = y_tr_t[idxb]

        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)

    return total_loss / X_tr_t.size(0)

@torch.no_grad()
def eval_loss():
    model.eval()
    pred = model(X_va_t)
    return criterion(pred, y_va_t).item()

print("Debut entrainement NN V2")

best_val = float("inf")
best_state = None
train_losses = []
val_losses = []

for ep in range(1, EPOCHS + 1):
    tr_loss = run_epoch_train()
    va_loss = eval_loss()

    if va_loss < best_val:
        best_val = va_loss
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    
    train_losses.append(tr_loss)
    val_losses.append(va_loss)
    

    print(f"Epoch {ep:02d} | train MSE={tr_loss:.6f} | val MSE={va_loss:.6f}")

model.load_state_dict(best_state)

print("NN V2 termine")
print("Meilleure MSE validation:", best_val)

# Prediction sur le jeu test (pour etape Kaggle plus tard)
@torch.no_grad()
def predict_test():
    model.eval()
    return model(X_te_t).view(-1).cpu().numpy()

preds_test = predict_test()
print("Taille predictions test:", preds_test.shape)
print("Fin du script")

# Creation du fichier submission.csv (format Kaggle)
#  borner les predictions entre 0 et 1 
preds_test = np.clip(preds_test, 0.0, 1.0)

submission = pd.DataFrame({
    "id": test_df[ID_COL].values,
    "accident_risk": preds_test
})

submission.to_csv("submission.csv", index=False)

print("submission.csv created", flush=True)
print(submission.head(), flush=True)

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Train MSE")
plt.plot(val_losses, label="Validation MSE")
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Courbe de tuning - NN V2")
plt.legend()
plt.grid(True)
plt.show()