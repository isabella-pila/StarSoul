"""
StarSoul — Motor MLP para integração Django
Treina o modelo na inicialização e expõe função de predição.
Arquitetura: 3 → 50 → 50 → 6
Entradas: A_M, log(L), log(R)
Saída: 6 classes de estrelas
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════
# FUNÇÕES DE ATIVAÇÃO
# ═══════════════════════════════════════════════════════════════════


def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)


def leaky_relu_derivada(z, alpha=0.01):
    return np.where(z > 0, 1.0, alpha)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ═══════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ═══════════════════════════════════════════════════════════════════


def one_hot(y, n_classes):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh


def cross_entropy(y_pred, y_real_oh):
    eps = 1e-15
    return -np.sum(y_real_oh * np.log(np.clip(y_pred, eps, 1 - eps))) / len(y_real_oh)


def acuracia(y_pred_proba, y_real):
    return np.mean(np.argmax(y_pred_proba, axis=1) == y_real)


# ═══════════════════════════════════════════════════════════════════
# PRÉ-PROCESSAMENTO
# ═══════════════════════════════════════════════════════════════════


def carregar_dados(caminho):
    df = pd.read_csv(caminho)
    X = np.column_stack(
        [
            df["A_M"].values,
            np.log1p(df["L"].values),
            np.log1p(df["R"].values),
        ]
    )
    y = df["Type"].values
    return X, y


def dividir_estratificado(X, y, val=0.15, teste=0.15):
    idx_por_classe = {}
    for i, c in enumerate(y):
        idx_por_classe.setdefault(c, []).append(i)

    tr, vl, te = [], [], []
    for idxs in idx_por_classe.values():
        np.random.shuffle(idxs)
        n_te = max(1, int(len(idxs) * teste))
        n_val = max(1, int(len(idxs) * val))
        te += idxs[:n_te]
        vl += idxs[n_te : n_te + n_val]
        tr += idxs[n_te + n_val :]

    return X[tr], y[tr], X[vl], y[vl], X[te], y[te]


def normalizar(X_tr, X_val, X_te):
    mu = X_tr.mean(axis=0)
    std = X_tr.std(axis=0) + 1e-8
    return (X_tr - mu) / std, (X_val - mu) / std, (X_te - mu) / std, mu, std


# ═══════════════════════════════════════════════════════════════════
# PERCEPTRON MULTICAMADAS
# ═══════════════════════════════════════════════════════════════════


class MLP:
    def __init__(self, camadas, lr=0.02, momento=0.9, l2=1e-4, dropout=0.0):
        self.camadas = camadas
        self.lr = lr
        self.momento = momento
        self.l2 = l2
        self.dropout = dropout
        self.n_cam = len(camadas) - 1

        # Inicialização He
        self.W = {}
        self.b = {}
        for i in range(1, self.n_cam + 1):
            self.W[i] = np.random.randn(camadas[i - 1], camadas[i]) * np.sqrt(
                2.0 / camadas[i - 1]
            )
            self.b[i] = np.zeros((1, camadas[i]))

        # Velocidades para o momento
        self.vW = {i: np.zeros_like(self.W[i]) for i in self.W}
        self.vb = {i: np.zeros_like(self.b[i]) for i in self.b}

        self.hist = {"loss_tr": [], "loss_val": [], "acc_tr": [], "acc_val": []}

    def forward(self, X, treino=True):
        cache = {"A0": X}
        A = X
        for i in range(1, self.n_cam + 1):
            Z = A @ self.W[i] + self.b[i]
            cache[f"Z{i}"] = Z
            if i < self.n_cam:
                A = leaky_relu(Z)
                if treino and self.dropout > 0:
                    mask = np.random.rand(*A.shape) > self.dropout
                    A = A * mask / (1 - self.dropout)
                    cache[f"mask{i}"] = mask
            else:
                A = softmax(Z)
            cache[f"A{i}"] = A
        return cache, A

    def backward(self, cache, y_oh):
        grads = {}
        n = y_oh.shape[0]
        dA = (cache[f"A{self.n_cam}"] - y_oh) / n

        for i in range(self.n_cam, 0, -1):
            grads[f"dW{i}"] = cache[f"A{i-1}"].T @ dA + self.l2 * self.W[i]
            grads[f"db{i}"] = dA.sum(axis=0, keepdims=True)
            if i > 1:
                dA = dA @ self.W[i].T * leaky_relu_derivada(cache[f"Z{i-1}"])
                if self.dropout > 0 and f"mask{i-1}" in cache:
                    dA = dA * cache[f"mask{i-1}"] / (1 - self.dropout)
        return grads

    def atualizar(self, grads):
        for i in range(1, self.n_cam + 1):
            self.vW[i] = self.momento * self.vW[i] - self.lr * grads[f"dW{i}"]
            self.vb[i] = self.momento * self.vb[i] - self.lr * grads[f"db{i}"]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    def treinar(
        self,
        X_tr,
        y_tr,
        X_val,
        y_val,
        epocas=1000,
        batch=16,
        lr_decay=0.999,
        paciencia=100,
    ):

        y_tr_oh = one_hot(y_tr, self.camadas[-1])
        y_val_oh = one_hot(y_val, self.camadas[-1])
        n = len(X_tr)

        melhor_acc = 0
        melhor_W = None
        melhor_b = None
        sem_melhora = 0

        for ep in range(1, epocas + 1):
            idx = np.random.permutation(n)
            for s in range(0, n, batch):
                Xb = X_tr[idx[s : s + batch]]
                yb = y_tr_oh[idx[s : s + batch]]
                cache, _ = self.forward(Xb, treino=True)
                grads = self.backward(cache, yb)
                self.atualizar(grads)

            self.lr *= lr_decay

            _, p_tr = self.forward(X_tr, treino=False)
            _, p_val = self.forward(X_val, treino=False)

            lt = cross_entropy(p_tr, y_tr_oh)
            lv = cross_entropy(p_val, y_val_oh)
            at = acuracia(p_tr, y_tr)
            av = acuracia(p_val, y_val)

            self.hist["loss_tr"].append(lt)
            self.hist["loss_val"].append(lv)
            self.hist["acc_tr"].append(at)
            self.hist["acc_val"].append(av)

            if av > melhor_acc:
                melhor_acc = av
                melhor_W = {i: self.W[i].copy() for i in self.W}
                melhor_b = {i: self.b[i].copy() for i in self.b}
                sem_melhora = 0
            else:
                sem_melhora += 1

            if sem_melhora >= paciencia:
                break

        if melhor_W:
            self.W = melhor_W
            self.b = melhor_b

        epocas_usadas = ep
        print(f"[StarSoul] Modelo treinado — {epocas_usadas} épocas — Melhor acurácia validação: {melhor_acc*100:.2f}%")
        return epocas_usadas

    def predizer(self, X):
        _, p = self.forward(X, treino=False)
        return np.argmax(p, axis=1)

    def predizer_proba(self, X):
        _, p = self.forward(X, treino=False)
        return p


# ═══════════════════════════════════════════════════════════════════
# SINGLETON — Treina uma vez e mantém em memória
# ═══════════════════════════════════════════════════════════════════

NOMES = {
    0: "Anã Marrom",
    1: "Anã Vermelha",
    2: "Anã Branca",
    3: "Sequência Principal",
    4: "Supergigante",
    5: "Hipergigante",
}

DESCRICOES = {
    0: "Corpos subestelares com massa insuficiente para sustentar fusão de hidrogênio estável. Brilham fracamente no infravermelho, são os fantasmas do cosmos.",
    1: "As estrelas mais comuns do universo. Pequenas, frias e longevas — podem brilhar por trilhões de anos. São as sentinelas eternas da galáxia.",
    2: "Remanescentes compactos de estrelas que esgotaram seu combustível nuclear. Extremamente densas — uma colher de chá pesa toneladas.",
    3: "Estrelas na fase mais estável de suas vidas, fundindo hidrogênio em hélio. Nosso Sol é uma delas. São o coração pulsante das galáxias.",
    4: "Estrelas colossais com luminosidade centenas de milhares de vezes superior ao Sol. Vivem rápido e morrem em explosões espetaculares.",
    5: "As maiores estrelas conhecidas do universo. Tão massivas que desafiam os limites da física estelar. Verdadeiras divindades cósmicas.",
}

CORES_HEX = {
    0: "#a0522d",
    1: "#ff6347",
    2: "#e0e0ff",
    3: "#fff4ea",
    4: "#4d90fe",
    5: "#9b59b6",
}

_modelo = None
_mu = None
_std = None
_epocas_usadas = None


def _treinar_modelo():
    """Treina o modelo MLP usando Stars.csv."""
    global _modelo, _mu, _std, _epocas_usadas

    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Stars.csv")
    X, y = carregar_dados(csv_path)
    X_tr, y_tr, X_val, y_val, X_te, y_te = dividir_estratificado(X, y)
    X_tr, X_val, X_te, _mu, _std = normalizar(X_tr, X_val, X_te)

    _modelo = MLP(
        camadas=[3, 50, 50, 6],
        lr=0.02,
        momento=0.9,
        l2=1e-4,
        dropout=0.0,
    )
    _epocas_usadas = _modelo.treinar(
        X_tr, y_tr, X_val, y_val,
        epocas=1000, batch=16, lr_decay=0.999, paciencia=100,
    )

    # Acurácia final no teste
    acc_teste = acuracia(_modelo.predizer_proba(X_te), y_te)
    print(f"[StarSoul] Acurácia no teste: {acc_teste*100:.2f}%")


def get_modelo():
    """Retorna o modelo treinado (treina se necessário)."""
    global _modelo
    if _modelo is None:
        _treinar_modelo()
    return _modelo


def classificar_estrela(a_m, luminosidade, raio):
    """
    Classifica uma estrela com base nos 3 parâmetros de entrada.

    Args:
        a_m: Magnitude Absoluta
        luminosidade: Luminosidade (L☉)
        raio: Raio (R☉)

    Returns:
        dict com tipo, nome, descrição, cor, probabilidades
    """
    modelo = get_modelo()

    # Montar vetor de entrada (mesmo pré-processamento do treinamento)
    X_raw = np.array([[a_m, np.log1p(luminosidade), np.log1p(raio)]])
    X_norm = (X_raw - _mu) / _std

    # Predição
    proba = modelo.predizer_proba(X_norm)[0]
    tipo = int(np.argmax(proba))

    # Probabilidades por classe
    probs_dict = {NOMES[i]: round(float(proba[i]) * 100, 2) for i in range(6)}

    return {
        "tipo": tipo,
        "nome": NOMES[tipo],
        "descricao": DESCRICOES[tipo],
        "cor": CORES_HEX[tipo],
        "confianca": round(float(proba[tipo]) * 100, 2),
        "probabilidades": probs_dict,
        "epocas": _epocas_usadas,
    }
