"""
Sıfırdan NumPy ile İki Katmanlı Sinir Ağı (1 Gizli Katman)
YZM304 - Derin Öğrenme | Titanic İkili Sınıflandırma
"""

import numpy as np


class NeuralNetwork:
    """
    İkili sınıflandırma için tam bağlı sinir ağı.

    Mimari: Giriş -> [Gizli Katmanlar] -> Çıkış (Sigmoid)
    Kayıp  : Binary Cross-Entropy
    Optimizer: SGD (Stochastic Gradient Descent)
    """

    def __init__(self, layer_dims: list, learning_rate: float = 0.01,
                 n_steps: int = 1000, random_state: int = 42,
                 lambda_reg: float = 0.0, use_batch_norm: bool = False):
        """
        Parameters
        ----------
        layer_dims    : [input_dim, hidden1, hidden2, ..., 1]
        learning_rate : Öğrenme hızı
        n_steps       : Eğitim iterasyon sayısı
        random_state  : Tekrarlanabilirlik için seed
        lambda_reg    : L2 regülarizasyon katsayısı (0 = kapalı)
        use_batch_norm: Batch Normalization kullan
        """
        self.layer_dims    = layer_dims
        self.lr            = learning_rate
        self.n_steps       = n_steps
        self.random_state  = random_state
        self.lambda_reg    = lambda_reg
        self.use_batch_norm = use_batch_norm

        self.params        = {}
        self.bn_params     = {}   # gamma, beta, running_mean, running_var
        self.costs         = []
        self.train_accs    = []
        self.val_accs      = []

        self._init_weights()

    # ------------------------------------------------------------------ #
    #  Private – Başlangıç Ağırlıkları                                    #
    # ------------------------------------------------------------------ #

    def _init_weights(self):
        np.random.seed(self.random_state)
        L = len(self.layer_dims)

        for l in range(1, L):
            # He initialization (ReLU-uyumlu, sigmoid için de iyi başlangıç)
            scale = np.sqrt(2.0 / self.layer_dims[l - 1])
            self.params[f"W{l}"] = np.random.randn(
                self.layer_dims[l], self.layer_dims[l - 1]) * scale
            self.params[f"b{l}"] = np.zeros((self.layer_dims[l], 1))

            if self.use_batch_norm and l < L - 1:
                self.bn_params[f"gamma{l}"] = np.ones((self.layer_dims[l], 1))
                self.bn_params[f"beta{l}"]  = np.zeros((self.layer_dims[l], 1))
                self.bn_params[f"rm{l}"]    = np.zeros((self.layer_dims[l], 1))
                self.bn_params[f"rv{l}"]    = np.ones((self.layer_dims[l], 1))

    # ------------------------------------------------------------------ #
    #  Private – Aktivasyon Fonksiyonları                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _sigmoid(Z):
        return 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))

    @staticmethod
    def _relu(Z):
        return np.maximum(0, Z)

    @staticmethod
    def _relu_backward(dA, Z):
        dZ = np.array(dA, copy=True)
        dZ[Z <= 0] = 0
        return dZ

    # ------------------------------------------------------------------ #
    #  Private – Batch Normalization                                      #
    # ------------------------------------------------------------------ #

    def _batch_norm_forward(self, A, l, training=True):
        gamma = self.bn_params[f"gamma{l}"]
        beta  = self.bn_params[f"beta{l}"]
        eps   = 1e-8

        if training:
            mu  = np.mean(A, axis=1, keepdims=True)
            var = np.var(A, axis=1, keepdims=True)
            A_norm = (A - mu) / np.sqrt(var + eps)
            # Running stats (inference için)
            self.bn_params[f"rm{l}"] = 0.9 * self.bn_params[f"rm{l}"] + 0.1 * mu
            self.bn_params[f"rv{l}"] = 0.9 * self.bn_params[f"rv{l}"] + 0.1 * var
            # Her katman için ayrı cache
            if not hasattr(self, '_bn_cache'):
                self._bn_cache = {}
            self._bn_cache[l] = (A, A_norm, mu, var, eps, l)
        else:
            A_norm = (A - self.bn_params[f"rm{l}"]) / \
                     np.sqrt(self.bn_params[f"rv{l}"] + eps)

        return gamma * A_norm + beta

    def _batch_norm_backward(self, dout, l):
        A, A_norm, mu, var, eps, l = self._bn_cache[l]
        gamma = self.bn_params[f"gamma{l}"]
        m = A.shape[1]

        dgamma = np.sum(dout * A_norm, axis=1, keepdims=True)
        dbeta  = np.sum(dout, axis=1, keepdims=True)

        dA_norm  = dout * gamma
        dvar     = np.sum(dA_norm * (A - mu) * -0.5 *
                          (var + eps) ** (-1.5), axis=1, keepdims=True)
        dmu      = np.sum(dA_norm * -1 / np.sqrt(var + eps),
                          axis=1, keepdims=True) + dvar * np.mean(
                              -2 * (A - mu), axis=1, keepdims=True)
        dA       = (dA_norm / np.sqrt(var + eps) +
                    dvar * 2 * (A - mu) / m + dmu / m)

        self.bn_params[f"gamma{l}"] -= self.lr * dgamma
        self.bn_params[f"beta{l}"]  -= self.lr * dbeta
        return dA

    # ------------------------------------------------------------------ #
    #  Private – İleri Yayılım                                           #
    # ------------------------------------------------------------------ #

    def _forward(self, X, training=True):
        cache = {"A0": X}
        A = X
        L = len(self.layer_dims) - 1

        for l in range(1, L + 1):
            W, b = self.params[f"W{l}"], self.params[f"b{l}"]
            Z = W @ A + b
            cache[f"Z{l}"] = Z

            if l == L:
                A = self._sigmoid(Z)          # Çıkış katmanı
            else:
                A = self._relu(Z)             # Gizli katmanlar
                if self.use_batch_norm:
                    A = self._batch_norm_forward(A, l, training)

            cache[f"A{l}"] = A

        return A, cache

    # ------------------------------------------------------------------ #
    #  Private – Kayıp Hesaplama                                         #
    # ------------------------------------------------------------------ #

    def _compute_loss(self, AL, Y):
        m   = Y.shape[1]
        eps = 1e-8
        bce = -np.mean(Y * np.log(AL + eps) + (1 - Y) * np.log(1 - AL + eps))

        # L2 Regülarizasyon
        if self.lambda_reg > 0:
            L2 = sum(np.sum(self.params[f"W{l}"] ** 2)
                     for l in range(1, len(self.layer_dims)))
            bce += (self.lambda_reg / (2 * m)) * L2

        return bce

    # ------------------------------------------------------------------ #
    #  Private – Geri Yayılım                                            #
    # ------------------------------------------------------------------ #

    def _backward(self, AL, Y, cache):
        grads = {}
        m = Y.shape[1]
        L = len(self.layer_dims) - 1

        # Çıkış katmanı gradyanı
        dAL = -(Y / (AL + 1e-8)) + (1 - Y) / (1 - AL + 1e-8)
        dZ  = dAL * AL * (1 - AL)   # sigmoid türevi

        for l in reversed(range(1, L + 1)):
            A_prev = cache[f"A{l-1}"]
            W      = self.params[f"W{l}"]

            grads[f"dW{l}"] = (dZ @ A_prev.T) / m
            grads[f"db{l}"] = np.mean(dZ, axis=1, keepdims=True)

            # L2 regülarizasyon gradyanı
            if self.lambda_reg > 0:
                grads[f"dW{l}"] += (self.lambda_reg / m) * W

            if l > 1:
                dA = W.T @ dZ
                if self.use_batch_norm:
                    dA = self._batch_norm_backward(dA, l - 1)
                dZ = self._relu_backward(dA, cache[f"Z{l-1}"])

        return grads

    # ------------------------------------------------------------------ #
    #  Private – Parametre Güncelleme (SGD)                              #
    # ------------------------------------------------------------------ #

    def _update_params(self, grads):
        L = len(self.layer_dims) - 1
        for l in range(1, L + 1):
            self.params[f"W{l}"] -= self.lr * grads[f"dW{l}"]
            self.params[f"b{l}"] -= self.lr * grads[f"db{l}"]

    # ------------------------------------------------------------------ #
    #  Public – Model Eğitimi                                            #
    # ------------------------------------------------------------------ #

    def fit(self, X_train, Y_train, X_val=None, Y_val=None, verbose=True):
        """
        Parameters
        ----------
        X_train : (n_features, m_train)
        Y_train : (1, m_train)
        X_val   : (n_features, m_val)  – opsiyonel
        Y_val   : (1, m_val)           – opsiyonel
        verbose : Her 100 adımda kayıp yazdır
        """
        self.costs, self.train_accs, self.val_accs = [], [], []

        for i in range(self.n_steps):
            AL, cache = self._forward(X_train, training=True)
            cost      = self._compute_loss(AL, Y_train)
            grads     = self._backward(AL, Y_train, cache)
            self._update_params(grads)

            if i % 100 == 0:
                self.costs.append(cost)
                train_acc = self._accuracy(AL, Y_train)
                self.train_accs.append(train_acc)

                if X_val is not None:
                    val_pred  = self.predict(X_val)
                    val_acc   = self._accuracy(val_pred, Y_val)
                    self.val_accs.append(val_acc)

                if verbose and i % 500 == 0:
                    msg = f"Step {i:5d} | Loss: {cost:.4f} | Train Acc: {train_acc:.4f}"
                    if X_val is not None:
                        msg += f" | Val Acc: {val_acc:.4f}"
                    print(msg)

        return self

    # ------------------------------------------------------------------ #
    #  Public – Tahmin                                                   #
    # ------------------------------------------------------------------ #

    def predict_proba(self, X):
        """Olasılık döndür — shape: (1, m)"""
        AL, _ = self._forward(X, training=False)
        return AL

    def predict(self, X, threshold: float = 0.5):
        """İkili tahmin — shape: (1, m)"""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------------ #
    #  Private – Yardımcı                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _accuracy(preds, Y):
        return np.mean((preds >= 0.5).astype(int) == Y)