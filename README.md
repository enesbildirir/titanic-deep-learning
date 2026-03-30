# Titanic Survival Prediction – Deep Learning ile İkili Sınıflandırma

> YZM304 Derin Öğrenme | Ankara Üniversitesi | 2025–2026 Bahar Dönemi  
> Proje Ödevi 1

---

## Introduction

Titanic yolcu verileri üzerinde yapay sinir ağı tabanlı ikili sınıflandırma modelleri geliştirilmiştir. Temel araştırma soruları şunlardır:

- Sıfırdan (NumPy ile) oluşturulan sinir ağı, yolcuların hayatta kalıp kalmadığını ne kadar doğru tahmin edebilir?
- Ağ derinliği, regularizasyon ve batch normalization gibi teknikler model performansını nasıl etkiler?
- NumPy modeliyle Scikit-learn MLPClassifier ve PyTorch modeli arasındaki fark ne kadardır?

Bu çalışma; veri ön işleme, model tasarımı, overfitting analizi, regularizasyon, model seçimi ve karşılaştırmasını kapsamaktadır.

---

## Methods

### Veri Seti

- **Kaynak:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
- **Dosya:** `data/titanic.csv`
- **Boyut:** 891 örnek, 12 özellik
- **Hedef değişken:** `Survived` (0 = hayatta kalmadı, 1 = hayatta kaldı)

### Veri Ön İşleme

| Adım | Yöntem |
|------|--------|
| Eksik yaş değerleri | Pclass & Sex grubuna göre medyan ile doldurma |
| Eksik Embarked | Mod ile doldurma |
| Kategorik encoding | Sex → binary; Embarked → ordinal (0/1/2) |
| Özellik mühendisliği | FamilySize, IsAlone, Title (isimden), AgeBin, LogFare |
| Ölçekleme | StandardScaler (fit: sadece train seti) |

### Veri Bölme

```
Train : %70  (~623 örnek)
Val   : %15  (~134 örnek)
Test  : %15  (~134 örnek)
```

`random_state=42`, `stratify=y` ile sınıf dengesi korundu.

### Kullanılan Özellikler (11 adet)

`Pclass, Sex, Age, SibSp, Parch, LogFare, Embarked, FamilySize, IsAlone, Title, AgeBin`

### Model Mimarileri

| Model | Mimari | Regularizasyon | Batch Norm |
|-------|--------|---------------|------------|
| Model 1 (Lab Modeli) | 11 → 16 → 1 | — | Hayır |
| Model 2 (Derin) | 11 → 32 → 16 → 1 | — | Hayır |
| Model 3 (Reg+BN) | 11 → 32 → 16 → 1 | L2 λ=0.01 | Evet |
| Sklearn MLP | 11 → 16 → 1 | — | Hayır |
| PyTorch | 11 → 16 → 1 | — | Hayır |

### Hiperparametreler (Tüm Modeller)

| Parametre | Değer |
|-----------|-------|
| Optimizer | SGD (Stochastic Gradient Descent) |
| Learning Rate | 0.05 |
| n_steps / Epoch | 3000 / 200 |
| Aktivasyon (gizli) | ReLU |
| Aktivasyon (çıkış) | Sigmoid |
| Kayıp fonksiyonu | Binary Cross-Entropy |
| Başlangıç ağırlıkları | He initialization (seed=42) |
| Batch Size (PyTorch) | 32 |

### Model Seçim Kriteri

Accuracy ≥ %80 olan modeller arasından `n_steps` en düşük model seçilir.  
Tüm modeller aynı n_steps ile eğitildiğinden accuracy en yüksek olan tercih edilir.

---

## Results

> Not: Gerçek sayısal sonuçları notebook çalıştırdıktan sonra aşağıya ekleyin.

### Performans Özeti

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|----|-----|
| NumPy (1 Gizli) | 0.7836 | 0.7619 | 0.6275 | 0.6882 | 0.8259 |
| NumPy (2 Gizli) | 0.7761 | 0.7333 | 0.6471 | 0.6875 | 0.8176 |
| NumPy (Reg+BN)  | 0.7164 | 0.6140 | 0.6863 | 0.6481 | 0.7479 |
| Sklearn MLP     | 0.7612 | 0.7317 | 0.5882 | 0.6522 | 0.8309 |
| PyTorch         | 0.7761 | 0.7442 | 0.6275 | 0.6809 | 0.8117 |

*Sonuçlar `results/` klasöründeki grafiklerde de görülmektedir.*

### Görseller

| Görsel | Açıklama |
|--------|----------|
| `results/eda.png` | Keşifsel veri analizi grafikleri |
| `results/model1_learning_curve.png` | Model 1 öğrenme eğrisi |
| `results/model2_learning_curve.png` | Model 2 öğrenme eğrisi |
| `results/model3_learning_curve.png` | Model 3 öğrenme eğrisi |
| `results/model1_cm_roc.png` | Model 1 confusion matrix & ROC |
| `results/sklearn_cm_roc.png` | Sklearn confusion matrix & ROC |
| `results/pytorch_cm_roc.png` | PyTorch confusion matrix & ROC |
| `results/model_comparison.png` | Tüm modellerin karşılaştırması |

---

## Discussion

### Overfitting / Underfitting Analizi

Öğrenme eğrilerinde train ve val accuracy farkı incelenmiştir:
- Büyük fark → yüksek varyans (overfitting)
- Her iki eğri de düşük → yüksek bias (underfitting)

Model 3'teki L2 regularizasyon ve batch normalizasyon, train–val accuracy arasındaki farkı azaltarak genelleme kapasitesini artırmaktadır.

### NumPy vs. Sklearn vs. PyTorch

Aynı mimari ve başlangıç koşullarıyla eğitilen üç farklı implementasyon, benzer ancak küçük farklarla farklı sonuçlar verebilir. Bunun nedenleri:
- Sklearn'nin erken durdurma (early stopping) özelliği
- PyTorch'un mini-batch SGD kullanması
- Dahili optimizasyon farklılıkları

### Gelecek Çalışmalar

- Adam optimizer denenerek daha hızlı yakınsama sağlanabilir
- Dropout katmanı eklenerek overfitting daha da azaltılabilir
- Cross-validation ile daha güvenilir performans tahmini yapılabilir
- Veri augmentation ile sınıf dengesizliği giderilebilir

---

## Proje Yapısı

```
titanic-deep-learning/
├── data/
│   └── titanic.csv               ← Kaggle'dan indirilecek
├── notebooks/
│   └── titanic_classification.py ← Ana notebook (Jupyter'da .ipynb olarak açın)
├── src/
│   ├── neural_network.py         ← NumPy sinir ağı (NeuralNetwork class)
│   ├── data_preprocessing.py     ← Veri ön işleme (TitanicPreprocessor class)
│   └── evaluation.py             ← Metrikler ve grafikler
├── results/                      ← Üretilen grafikler (otomatik oluşturulur)
├── README.md
└── requirements.txt
```

## Kurulum ve Çalıştırma

```bash
# Bağımlılıkları yükle
pip install -r requirements.txt

# Veriyi indir (Kaggle CLI)
kaggle competitions download -c titanic -p data/

# Notebook'u çalıştır
cd notebooks
jupyter notebook titanic_classification.ipynb
```

> **Not:** `titanic_classification.py` dosyasını Jupyter'da açmak için:
> `jupytext --to notebook titanic_classification.py` komutu kullanılabilir  
> ya da doğrudan `.py` dosyasını Jupyter'a yükleyebilirsiniz (JupyText eklentisi ile).

---

*Bu proje YZM304 Derin Öğrenme dersi kapsamında geliştirilmiştir.*
