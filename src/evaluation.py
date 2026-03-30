"""
Değerlendirme Metrikleri ve Görselleştirme
YZM304 - Derin Öğrenme
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (confusion_matrix, accuracy_score,
                              precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve)


def evaluate(y_true, y_pred, y_proba=None, model_name: str = "Model"):
    """
    Tüm temel metrikleri hesapla ve yazdır.

    Parameters
    ----------
    y_true  : (1, m) veya (m,) array
    y_pred  : (1, m) veya (m,) array  – ikili tahmin
    y_proba : (1, m) veya (m,) array  – olasılık (AUC için)
    """
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_proba.ravel()) if y_proba is not None else None

    print(f"\n{'='*45}")
    print(f"  {model_name}")
    print(f"{'='*45}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    if auc:
        print(f"  ROC-AUC   : {auc:.4f}")
    print(f"{'='*45}\n")

    return {"accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "auc": auc}


def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model",
                          ax=None):
    """Confusion matrix görselleştir."""
    cm = confusion_matrix(y_true.ravel(), y_pred.ravel())

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    classes = ["Not Survived (0)", "Survived (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks); ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(tick_marks); ax.set_yticklabels(classes)

    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight="bold")

    ax.set_ylabel("Gerçek Etiket", fontsize=11)
    ax.set_xlabel("Tahmin Edilen", fontsize=11)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=12, fontweight="bold")
    return ax


def plot_learning_curve(costs, train_accs, val_accs=None,
                        model_name: str = "Model"):
    """Kayıp & accuracy eğrisi çiz."""
    steps = [i * 100 for i in range(len(costs))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Öğrenme Eğrisi – {model_name}", fontsize=13, fontweight="bold")

    # Kayıp
    axes[0].plot(steps, costs, "b-o", markersize=3, label="Train Loss")
    axes[0].set_xlabel("Adım"); axes[0].set_ylabel("BCE Loss")
    axes[0].set_title("Kayıp (Loss)"); axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(steps, train_accs, "g-o", markersize=3, label="Train Acc")
    if val_accs:
        axes[1].plot(steps, val_accs, "r-o", markersize=3, label="Val Acc")
    axes[1].set_xlabel("Adım"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Doğruluk (Accuracy)"); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_roc_curve(y_true, y_proba, model_name: str = "Model", ax=None):
    """ROC eğrisi çiz."""
    fpr, tpr, _ = roc_curve(y_true.ravel(), y_proba.ravel())
    auc = roc_auc_score(y_true.ravel(), y_proba.ravel())

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Eğrisi"); ax.legend(); ax.grid(alpha=0.3)
    return ax


def compare_models(results: dict):
    """
    Birden fazla modeli karşılaştır.

    Parameters
    ----------
    results : {"ModelAdı": {"accuracy": .., "f1": .., ...}, ...}
    """
    metrics = ["accuracy", "precision", "recall", "f1"]
    names   = list(results.keys())
    x       = np.arange(len(metrics))
    width   = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(names):
        vals = [results[name].get(m, 0) for m in metrics]
        ax.bar(x + i * width, vals, width, label=name, alpha=0.85)

    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Skor")
    ax.set_title("Model Karşılaştırması", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def select_best_model(model_results: list, acc_threshold: float = 0.80):
    """
    Accuracy eşiğini geçen modeller arasından n_steps en düşük olanı seç.

    Parameters
    ----------
    model_results : [{"name": str, "accuracy": float, "n_steps": int, ...}]
    acc_threshold : Minimum accuracy eşiği

    Returns
    -------
    En iyi modelin dict'i
    """
    qualified = [r for r in model_results if r["accuracy"] >= acc_threshold]
    if not qualified:
        print(f"Uyarı: Eşiği ({acc_threshold}) geçen model yok. Tüm modeller değerlendiriliyor.")
        qualified = model_results

    best = min(qualified, key=lambda r: r["n_steps"])
    print(f"\nSeçilen En İyi Model: {best['name']}")
    print(f"  Accuracy : {best['accuracy']:.4f}")
    print(f"  n_steps  : {best['n_steps']}")
    return best
