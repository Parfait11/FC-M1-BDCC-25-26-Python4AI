import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integr

x = np.linspace(-3, 3, 600)

#1-Fonctions d'activation et dérivées
def relu(z):
    return np.maximum(0, z)

def d_relu(z):
    return (z > 0).astype(float)

def sigmoid(z):
    out = np.empty_like(z, dtype=float)
    pos = z > 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out

def d_sigmoid(a):  # a = sigmoid(z)
    return a * (1 - a)

def tanh(z):
    return np.tanh(z)

def d_tanh(a):  # a = tanh(z)
    return 1 - a ** 2

def leaky_relu(z, a=0.1):
    return np.where(z > 0, z, a * z)

def d_leaky_relu(z, a=0.1):
    return np.where(z > 0, 1.0, a)

def softplus(z):
    return np.logaddexp(0, z)

def elu(z, alpha=1.0):
    return np.where(z > 0, z, alpha * (np.exp(z) - 1))

activations = {
    "Relu": relu, "Sigmoid": sigmoid, "Tanh": tanh,
    "LeakyRelu": leaky_relu, "Softplus": softplus, "ELU": elu,
}
couleurs = {"Relu": "tab:blue", "Sigmoid": "tab:green", "Tanh": "tab:red",
            "LeakyRelu": "tab:orange", "Softplus": "tab:cyan", "ELU": "tab:pink"}
markers = {"Relu": "o", "Sigmoid": "s", "Tanh": "^",
           "LeakyRelu": "v", "Softplus": "+", "ELU": "*"}


def plot_comparatif(acts, title):
    plt.figure(figsize=(8, 6))
    for name, f in acts.items():
        plt.plot(x, f(x), label=name, color=couleurs[name],
                  marker=markers[name], markersize=5, markevery=50)
    plt.title(title); plt.xlabel("X"); plt.ylabel("Y=f(x)")
    plt.grid(True); plt.legend(); plt.show()


def plot_grille(acts, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), sharex=True)
    axes = np.array(axes).ravel()
    for ax, (name, f) in zip(axes, acts.items()):
        ax.plot(x, f(x), color=couleurs[name], marker=markers[name],
                markersize=4, markevery=50, label=name)
        ax.set_title(name); ax.grid(True); ax.legend()
    for ax in axes[len(acts):]:
        ax.axis("off")
    plt.tight_layout(); plt.show()



#2-Mini réseau de neurones (2 -> hidden -> 1) pour XOR


X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_XOR = np.array([[0], [1], [1], [0]], dtype=float)

act_hid, d_act_hid = tanh, d_tanh        # activation couche cachée
act_out, d_act_out = sigmoid, d_sigmoid  # activation couche de sortie


def init_params(input_dim, hidden_dim, output_dim, rng):
    W1 = rng.normal(0, 0.5, size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0, 0.5, size=(hidden_dim, output_dim))
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2


def forward(X, W1, b1, W2, b2, f_hid=act_hid, f_out=act_out):
    Z1 = X @ W1 + b1
    A1 = f_hid(Z1)
    Z2 = A1 @ W2 + b2
    y_hat = f_out(Z2)
    return y_hat, (X, Z1, A1, Z2, y_hat)


def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)


def backward(y, cache, W2, d_hid=d_act_hid, d_out=d_act_out):
    X, Z1, A1, Z2, y_hat = cache
    N = y.shape[0]
    dY = 2 * (y_hat - y) / N
    dZ2 = dY * d_out(y_hat)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * d_hid(A1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2


def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000,
          f_hid=act_hid, f_out=act_out, d_hid=d_act_hid, d_out=d_act_out, verbose=True):
    losses = []
    for epoch in range(epochs):
        y_hat, cache = forward(X, W1, b1, W2, b2, f_hid, f_out)
        L = mse(y_hat, y)
        losses.append(L)
        dW1, db1, dW2, db2 = backward(y, cache, W2, d_hid, d_out)
        W2 -= lr * dW2; b2 -= lr * db2
        W1 -= lr * dW1; b1 -= lr * db1
        if verbose and epoch % 400 == 0:
            print(f"epoch={epoch:4d}  loss={L:.6f}")
    return W1, b1, W2, b2, losses


def plot_loss(losses, title, log_scale=False):
    plt.figure(figsize=(7, 5))
    plt.plot(losses)
    plt.title(title); plt.xlabel("Epoch"); plt.ylabel("Loss")
    if log_scale:
        plt.yscale("log")
    plt.grid(True); plt.show()



#3-Influence des hyperparamètres 


def etude_learning_rate(X, y, lrs=(0.05, 0.2, 0.8, 2.0), epochs=3000):
    plt.figure(figsize=(8, 6))
    for lr in lrs:
        W1, b1, W2, b2 = init_params(2, 3, 1, np.random.default_rng(1))
        _, _, _, _, losses = train(X, y, W1, b1, W2, b2, lr=lr, epochs=epochs, verbose=False)
        plt.plot(losses, label=f"lr={lr}")
    plt.title("Influence du learning rate"); plt.yscale("log")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True); plt.legend(); plt.show()


def etude_hidden_size(X, y, sizes=(1, 2, 3, 8), lr=0.8, epochs=3000):
    plt.figure(figsize=(8, 6))
    for h in sizes:
        W1, b1, W2, b2 = init_params(2, h, 1, np.random.default_rng(2))
        _, _, _, _, losses = train(X, y, W1, b1, W2, b2, lr=lr, epochs=epochs, verbose=False)
        plt.plot(losses, label=f"hidden={h}")
    plt.title("Influence du nombre de neurones cachés"); plt.yscale("log")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True); plt.legend(); plt.show()


def etude_activation(X, y, lr=0.8, epochs=3000):
    configs = {"tanh": (tanh, d_tanh), "sigmoid": (sigmoid, d_sigmoid),
               "relu": (relu, d_relu), "leaky_relu": (leaky_relu, d_leaky_relu)}
    plt.figure(figsize=(8, 6))
    for name, (f_hid, d_hid) in configs.items():
        W1, b1, W2, b2 = init_params(2, 3, 1, np.random.default_rng(3))
        _, _, _, _, losses = train(X, y, W1, b1, W2, b2, lr=lr, epochs=epochs,
                                    f_hid=f_hid, d_hid=d_hid, verbose=False)
        plt.plot(losses, label=name)
    plt.title("Influence de l'activation (couche cachée)"); plt.yscale("log")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(True); plt.legend(); plt.show()



#4-Dataset XOR bruité + évaluation


def make_noisy_xor(n=50, noise=0.08, flip=0.05, seed=0):
    """Duplique les 4 points XOR `n` fois, ajoute du bruit gaussien et
    inverse aléatoirement une fraction `flip` des labels."""
    rng = np.random.default_rng(seed)
    coins = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([[0], [1], [1], [0]], dtype=float)
    x = np.repeat(coins, n, axis=0) + rng.normal(0, noise, (4 * n, 2))
    y = np.repeat(labels, n, axis=0)
    mask = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]
    return x, y


def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)); rng.shuffle(idx)
    cut = int((1 - test_ratio) * len(X))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = y_true.ravel(), y_pred.ravel()
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN


def plot_confusion_matrix(TP, TN, FP, FN):
    cm = np.array([[TP, FN], [FP, TN]])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues", alpha=0.5)
    plt.title("Matrice de confusion"); plt.colorbar()
    plt.xticks([0, 1], ["Prédit 1", "Prédit 0"])
    plt.yticks([0, 1], ["Réel 1", "Réel 0"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.xlabel("Classe prédite"); plt.ylabel("Classe réelle"); plt.show()


def classification_metrics(TP, TN, FP, FN):
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def roc_curve(y_true, y_score):
    TPR, FPR = [], []
    for t in np.linspace(1, 0, 200):
        TP, TN, FP, FN = confusion_matrix(y_true, (y_score >= t).astype(int))
        TPR.append(TP / (TP + FN) if (TP + FN) > 0 else 0.0)
        FPR.append(FP / (FP + TN) if (FP + TN) > 0 else 0.0)
    return np.array(FPR), np.array(TPR)


def plot_roc(FPR, TPR):
    plt.figure(figsize=(6, 6))
    plt.plot(FPR, TPR, label="ROC")
    plt.plot([0, 1], [0, 1], "--", color="tab:orange", label="Random")
    plt.title("ROC Curve"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.grid(True); plt.legend(); plt.show()


def compute_auc(FPR, TPR):
    order = np.argsort(FPR)
    return integr.trapezoid(TPR[order], FPR[order])



#5-Programme principal


def main():
    # -- Activations --
    plot_comparatif(activations, "Comparaison des fonctions d'activation")
    plot_grille(activations, 3, 2)

    # -- Réseau XOR --
    W1, b1, W2, b2 = init_params(2, 3, 1, np.random.default_rng(0))
    W1, b1, W2, b2, losses = train(X_XOR, y_XOR, W1, b1, W2, b2, lr=0.8, epochs=4000)
    y_pred, _ = forward(X_XOR, W1, b1, W2, b2)
    print("Classes prédites XOR :\n", (y_pred >= 0.5).astype(int))
    plot_loss(losses, "Convergence de la loss (MSE) - XOR pur")

    # -- Influence des hyperparamètres --
    etude_learning_rate(X_XOR, y_XOR)
    etude_hidden_size(X_XOR, y_XOR)
    etude_activation(X_XOR, y_XOR)

    # -- Dataset bruité + évaluation --
    X_noisy, y_noisy = make_noisy_xor(n=100, noise=0.05, flip=0.04, seed=0)
    X_train, X_test, y_train, y_test = split_dataset(X_noisy, y_noisy)

    W1, b1, W2, b2 = init_params(2, 3, 1, np.random.default_rng(7))
    W1, b1, W2, b2, losses = train(X_train, y_train, W1, b1, W2, b2, lr=0.5, epochs=8000)
    plot_loss(losses, "Convergence de la loss (dataset bruité)")

    y_score, _ = forward(X_test, W1, b1, W2, b2)
    y_pred_test = (y_score >= 0.5).astype(int)

    TP, TN, FP, FN = confusion_matrix(y_test, y_pred_test)
    plot_confusion_matrix(TP, TN, FP, FN)

    accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
    print(f"Accuracy={accuracy:.4f}  Precision={precision:.4f}  Recall={recall:.4f}  F1={f1:.4f}")

    FPR, TPR = roc_curve(y_test, y_score)
    plot_roc(FPR, TPR)
    print("AUC =", compute_auc(FPR, TPR))


if __name__ == "__main__":
    main()