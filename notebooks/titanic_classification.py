# %% [markdown]
# # YZM304 Derin Öğrenme – Proje Ödevi 1
# ## Titanic İkili Sınıflandırma
# **Ankara Üniversitesi | Yapay Zeka ve Veri Mühendisliği | 2025–2026 Bahar**
#
# ---
# ### İçindekiler
# 1. Kütüphane & Veri Yükleme
# 2. Keşifsel Veri Analizi (EDA)
# 3. Veri Ön İşleme
# 4. Model 1 – NumPy (1 Gizli Katman, Lab Modeli)
# 5. Model 2 – NumPy (2 Gizli Katman)
# 6. Model 3 – NumPy (Regularizasyon + Batch Norm)
# 7. Model Seçimi
# 8. Scikit-learn MLPClassifier
# 9. PyTorch
# 10. Model Karşılaştırması

# %% [markdown]
# ## 1. Kütüphane & Veri Yükleme

# %%
import sys
sys.path.append("../src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from neural_network import NeuralNetwork
from data_preprocessing import TitanicPreprocessor
from evaluation import (evaluate, plot_confusion_matrix,
                        plot_learning_curve, plot_roc_curve,
                        compare_models, select_best_model)

np.random.seed(42)
torch.manual_seed(42)
plt.style.use("seaborn-v0_8-whitegrid")

# %%
# Veri yükleme — Kaggle'dan indirilen titanic.csv dosyasını ../data/ klasörüne koyun
df = pd.read_csv("../data/titanic.csv")
print(f"Veri seti boyutu: {df.shape}")
df.head()

# %% [markdown]
# ## 2. Keşifsel Veri Analizi (EDA)

# %%
print("Veri türleri ve eksik değerler:")
print(df.info())
print("\nEksik değer sayıları:")
print(df.isnull().sum())

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Titanic – Keşifsel Veri Analizi", fontsize=14, fontweight="bold")

# Hayatta kalma dağılımı
df["Survived"].value_counts().plot(kind="bar", ax=axes[0, 0],
    color=["#e74c3c", "#2ecc71"], edgecolor="white")
axes[0, 0].set_title("Hayatta Kalma Dağılımı")
axes[0, 0].set_xticklabels(["Hayatta Kalmadı", "Hayatta Kaldı"], rotation=0)

# Cinsiyet & hayatta kalma
sns.countplot(data=df, x="Sex", hue="Survived", ax=axes[0, 1],
              palette=["#e74c3c", "#2ecc71"])
axes[0, 1].set_title("Cinsiyet & Hayatta Kalma")

# Pclass & hayatta kalma
sns.countplot(data=df, x="Pclass", hue="Survived", ax=axes[0, 2],
              palette=["#e74c3c", "#2ecc71"])
axes[0, 2].set_title("Sınıf & Hayatta Kalma")

# Yaş dağılımı
df["Age"].plot(kind="hist", bins=30, ax=axes[1, 0], color="#3498db", edgecolor="white")
axes[1, 0].set_title("Yaş Dağılımı"); axes[1, 0].set_xlabel("Yaş")

# Ücret dağılımı (log)
np.log1p(df["Fare"]).plot(kind="hist", bins=30, ax=axes[1, 1],
                           color="#9b59b6", edgecolor="white")
axes[1, 1].set_title("Log(Ücret) Dağılımı")

# Korelasyon ısı haritası (sayısal)
num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", ax=axes[1, 2])
axes[1, 2].set_title("Korelasyon Matrisi")

plt.tight_layout()
plt.savefig("../results/eda.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Veri Ön İşleme

# %%
preprocessor = TitanicPreprocessor(test_size=0.15, val_size=0.15, random_state=42)
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.fit_transform(df)

print(f"Train : X={X_train.shape}, y={y_train.shape}")
print(f"Val   : X={X_val.shape},   y={y_val.shape}")
print(f"Test  : X={X_test.shape},  y={y_test.shape}")
print(f"\nÖzellikler ({X_train.shape[0]}): {preprocessor.feature_cols}")
print(f"\nSınıf dengesi (train): "
      f"{int(y_train.sum())} hayatta kaldı / {y_train.shape[1]} toplam")

# %% [markdown]
# ## 4. Model 1 – 1 Gizli Katman (Laboratuvar Modeli)
# Mimari: 11 → 16 → 1

# %%
INPUT_DIM = X_train.shape[0]   # 11

model1 = NeuralNetwork(
    layer_dims    = [INPUT_DIM, 16, 1],
    learning_rate = 0.05,
    n_steps       = 3000,
    random_state  = 42,
    lambda_reg    = 0.0
)

model1.fit(X_train, y_train, X_val=X_val, Y_val=y_val, verbose=True)

# %%
y_pred1       = model1.predict(X_test)
y_proba1      = model1.predict_proba(X_test)
results_m1    = evaluate(y_test, y_pred1, y_proba1, "Model 1 (1 Gizli Katman)")

fig = plot_learning_curve(model1.costs, model1.train_accs, model1.val_accs, "Model 1")
plt.savefig("../results/model1_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plot_confusion_matrix(y_test, y_pred1, "Model 1", ax=axes[0])
plot_roc_curve(y_test, y_proba1, "Model 1", ax=axes[1])
plt.tight_layout()
plt.savefig("../results/model1_cm_roc.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Model 2 – 2 Gizli Katman (Daha Derin)
# Mimari: 11 → 32 → 16 → 1

# %%
model2 = NeuralNetwork(
    layer_dims    = [INPUT_DIM, 32, 16, 1],
    learning_rate = 0.05,
    n_steps       = 3000,
    random_state  = 42,
    lambda_reg    = 0.0
)

model2.fit(X_train, y_train, X_val=X_val, Y_val=y_val, verbose=True)

# %%
y_pred2    = model2.predict(X_test)
y_proba2   = model2.predict_proba(X_test)
results_m2 = evaluate(y_test, y_pred2, y_proba2, "Model 2 (2 Gizli Katman)")

fig = plot_learning_curve(model2.costs, model2.train_accs, model2.val_accs, "Model 2")
plt.savefig("../results/model2_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Model 3 – L2 Regülarizasyon + Batch Normalization
# Mimari: 11 → 32 → 16 → 1 | λ=0.01 | Batch Norm

# %%
model3 = NeuralNetwork(
    layer_dims    = [INPUT_DIM, 32, 16, 1],
    learning_rate = 0.05,
    n_steps       = 3000,
    random_state  = 42,
    lambda_reg    = 0.01,
    use_batch_norm = True
)

model3.fit(X_train, y_train, X_val=X_val, Y_val=y_val, verbose=True)

# %%
y_pred3    = model3.predict(X_test)
y_proba3   = model3.predict_proba(X_test)
results_m3 = evaluate(y_test, y_pred3, y_proba3, "Model 3 (L2 + Batch Norm)")

fig = plot_learning_curve(model3.costs, model3.train_accs, model3.val_accs, "Model 3")
plt.savefig("../results/model3_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Model Seçimi
# Accuracy ≥ %80 modeller arasından n_steps en düşük olanı seç.

# %%
model_summary = [
    {"name": "Model1 (1 gizli)",    "accuracy": results_m1["accuracy"], "n_steps": 3000},
    {"name": "Model2 (2 gizli)",    "accuracy": results_m2["accuracy"], "n_steps": 3000},
    {"name": "Model3 (Reg+BN)",     "accuracy": results_m3["accuracy"], "n_steps": 3000},
]

best = select_best_model(model_summary, acc_threshold=0.80)

# %% [markdown]
# ## 8. Scikit-learn MLPClassifier
# Aynı mimari, aynı hiperparametreler (SGD optimizer)

# %%
# (n, features) formatında
X_tr = X_train.T
X_v  = X_val.T
X_te = X_test.T
y_tr = y_train.ravel()
y_v  = y_val.ravel()
y_te = y_test.ravel()

mlp_sklearn = MLPClassifier(
    hidden_layer_sizes = (16,),          # Model 1 mimarisi
    activation         = "relu",
    solver             = "sgd",          # SGD
    learning_rate_init = 0.05,
    max_iter           = 3000,
    random_state       = 42,
    early_stopping     = True,
    validation_fraction = 0.15,
    n_iter_no_change   = 50,
    verbose            = False
)

mlp_sklearn.fit(X_tr, y_tr)

y_pred_sk  = mlp_sklearn.predict(X_te)
y_proba_sk = mlp_sklearn.predict_proba(X_te)[:, 1]
results_sk = evaluate(y_te, y_pred_sk, y_proba_sk, "Scikit-learn MLPClassifier")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plot_confusion_matrix(y_te, y_pred_sk, "Sklearn MLP", ax=axes[0])
plot_roc_curve(y_te, y_proba_sk, "Sklearn MLP", ax=axes[1])
plt.tight_layout()
plt.savefig("../results/sklearn_cm_roc.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. PyTorch
# Aynı mimari: 11 → 16 → 1, SGD, Binary Cross-Entropy

# %%
class TitanicNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# Tensor dönüşümü
def to_tensor(arr):
    return torch.FloatTensor(arr.T)    # (m, n)

X_tr_t = to_tensor(X_train); y_tr_t = torch.FloatTensor(y_train.T)
X_te_t = to_tensor(X_test);  y_te_t = torch.FloatTensor(y_test.T)

dataset    = TensorDataset(X_tr_t, y_tr_t)
loader     = DataLoader(dataset, batch_size=32, shuffle=True)

pt_model   = TitanicNet(INPUT_DIM, 16)
criterion  = nn.BCELoss()
optimizer  = optim.SGD(pt_model.parameters(), lr=0.05)

# %%
# Eğitim
pt_losses, pt_accs = [], []
N_EPOCHS = 200

for epoch in range(N_EPOCHS):
    pt_model.train()
    epoch_loss = 0

    for X_b, y_b in loader:
        optimizer.zero_grad()
        out  = pt_model(X_b)
        loss = criterion(out, y_b)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if epoch % 20 == 0:
        pt_model.eval()
        with torch.no_grad():
            out_tr = pt_model(X_tr_t)
            acc    = ((out_tr >= 0.5).float() == y_tr_t).float().mean().item()
        pt_losses.append(epoch_loss / len(loader))
        pt_accs.append(acc)
        print(f"Epoch {epoch:4d} | Loss: {epoch_loss/len(loader):.4f} | Train Acc: {acc:.4f}")

# %%
pt_model.eval()
with torch.no_grad():
    y_proba_pt = pt_model(X_te_t).numpy().ravel()

y_pred_pt  = (y_proba_pt >= 0.5).astype(int)
results_pt = evaluate(y_te, y_pred_pt, y_proba_pt, "PyTorch Model")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plot_confusion_matrix(y_te, y_pred_pt, "PyTorch", ax=axes[0])
plot_roc_curve(y_te, y_proba_pt, "PyTorch", ax=axes[1])
plt.tight_layout()
plt.savefig("../results/pytorch_cm_roc.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Model Karşılaştırması

# %%
all_results = {
    "NumPy (1 Gizli)"  : results_m1,
    "NumPy (2 Gizli)"  : results_m2,
    "NumPy (Reg+BN)"   : results_m3,
    "Sklearn MLP"      : results_sk,
    "PyTorch"          : results_pt,
}

fig = compare_models(all_results)
plt.savefig("../results/model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
print("\n📊 Özet Tablo:")
summary_df = pd.DataFrame(all_results).T[["accuracy", "precision", "recall", "f1", "auc"]]
summary_df = summary_df.round(4)
print(summary_df.to_string())
