"""
Titanic Veri Ön İşleme Modülü
YZM304 - Derin Öğrenme
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class TitanicPreprocessor:
    """
    Titanic veri setini nöral ağ için hazırlar.

    Adımlar:
      1. Eksik değer doldurma
      2. Kategorik encoding
      3. Özellik mühendisliği
      4. Standardizasyon
      5. Train / Dev / Test bölme
    """

    def __init__(self, test_size: float = 0.15, val_size: float = 0.15,
                 random_state: int = 42):
        self.test_size    = test_size
        self.val_size     = val_size
        self.random_state = random_state
        self.scaler       = StandardScaler()
        self.feature_cols = None

    # ------------------------------------------------------------------ #
    #  Public                                                             #
    # ------------------------------------------------------------------ #

    def fit_transform(self, df: pd.DataFrame):
        """
        Ham DataFrame'i alır; (X_train, X_val, X_test, y_*) döndürür.
        Tüm split'ler NumPy array, shape (n_features, m).
        """
        df = self._clean(df)
        df = self._engineer_features(df)
        X, y = self._select_features(df)

        # Train / Val / Test bölme
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y)

        val_ratio = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_ratio,
            random_state=self.random_state, stratify=y_train)

        # Standardizasyon (fit sadece train üzerinde)
        X_train = self.scaler.fit_transform(X_train)
        X_val   = self.scaler.transform(X_val)
        X_test  = self.scaler.transform(X_test)

        # Transpoz: (m, n) -> (n, m)  [sinir ağı formatı]
        return (X_train.T, X_val.T, X_test.T,
                y_train.reshape(1, -1),
                y_val.reshape(1, -1),
                y_test.reshape(1, -1))

    # ------------------------------------------------------------------ #
    #  Private – Temizlik                                                 #
    # ------------------------------------------------------------------ #

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Age: medyan ile doldur (Pclass & Sex grubuna göre)
        df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
            lambda x: x.fillna(x.median()))
        df["Age"].fillna(df["Age"].median(), inplace=True)

        # Embarked: mod ile doldur
        df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

        # Fare: medyan
        df["Fare"].fillna(df["Fare"].median(), inplace=True)

        return df

    # ------------------------------------------------------------------ #
    #  Private – Özellik Mühendisliği                                    #
    # ------------------------------------------------------------------ #

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Aile büyüklüğü
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

        # Başlık çıkar (Mr, Mrs, Miss vb.)
        df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
        rare_titles = ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
                       "Major", "Rev", "Sir", "Jonkheer", "Dona"]
        df["Title"] = df["Title"].replace(rare_titles, "Rare")
        df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss",
                                            "Mme": "Mrs"})
        title_map   = {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4}
        df["Title"] = df["Title"].map(title_map).fillna(0).astype(int)

        # Yaş grubu
        df["AgeBin"] = pd.cut(df["Age"],
                               bins=[0, 12, 18, 35, 60, 100],
                               labels=[0, 1, 2, 3, 4]).astype(int)

        # Ücret grubu (log dönüşümü)
        df["LogFare"] = np.log1p(df["Fare"])

        # Kategorik -> sayısal
        df["Sex"]      = (df["Sex"] == "male").astype(int)
        df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2}).fillna(0)

        return df

    # ------------------------------------------------------------------ #
    #  Private – Özellik Seçimi                                          #
    # ------------------------------------------------------------------ #

    def _select_features(self, df: pd.DataFrame):
        self.feature_cols = [
            "Pclass", "Sex", "Age", "SibSp", "Parch",
            "LogFare", "Embarked", "FamilySize", "IsAlone",
            "Title", "AgeBin"
        ]
        X = df[self.feature_cols].values
        y = df["Survived"].values
        return X, y
