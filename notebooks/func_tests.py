import sys, math, random
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
 
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from typing import Callable, List, Dict, Tuple, Optional

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from src.layers import ActivatedDenseLayer, DenseLayer, SoftmaxLayer
from src.mlp import MLP
from src.loss import cross_entropy


def load_dataset(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
) -> Tuple[List, List, List, List, List, List]:
    """
    Carrega qualquer dataset sklearn do tipo (X, y), normaliza e divide treino/val.
    """
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio deve ser < 1.0 para sobrar dados de teste")
 
    X_np, y_np = dataset_fn(**dataset_kwargs)
    scaler = StandardScaler()
    X_np = scaler.fit_transform(X_np)
 
    X = X_np.tolist()
    y = y_np.tolist()
    n = len(X)
 
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
 
    X_train, y_train = X[:n_train],              y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],        y[n_train+n_val:]
 
    return X_train, y_train, X_val, y_val, X_test, y_test


def build_model(layer_sizes: List[int]) -> MLP:
    """
    Constrói uma MLP com ActivatedDenseLayer (ReLU) nas camadas intermediárias
    e SoftmaxLayer na saída.
    """
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes precisa ter ao menos entrada e saída: ex [2, 2]")
 
    layers = []
    for i in range(len(layer_sizes) - 1):
        in_dim  = layer_sizes[i]
        out_dim = layer_sizes[i + 1]
        is_last_dense = (i == len(layer_sizes) - 2)
        if is_last_dense:
            layers.append(DenseLayer(in_dim, out_dim))
        else:
            layers.append(ActivatedDenseLayer(in_dim, out_dim))
 
    layers.append(SoftmaxLayer(layer_sizes[-1]))
    return MLP(layers)


def compute_accuracy(model: MLP, X: List, y: List) -> float:
    probs = model.forward(X)
    correct = sum(1 for i, row in enumerate(probs) if row.index(max(row)) == y[i])
    return correct / len(y)


def train(
    model: MLP,
    X_train: List, y_train: List,
    X_val:   List, y_val:   List,
    batch_size: int = None,
    n_epochs: int   = 200,
    learning_rate: float = 0.05,
    verbose: bool   = True,
) -> Dict[str, List]:
    """
    Treina a MLP e coleta métricas a cada época.
    """
    n          = len(X_train)
    batch_size = batch_size or n          # None → batch completo
    batch_size = min(batch_size, n)       # nunca maior que o dataset
 
    history = {"loss_train": [], "loss_val": [], "acc_train": [], "acc_val": []}
 
    def record():
        lt = cross_entropy(model.forward(X_train), y_train)
        lv = cross_entropy(model.forward(X_val),   y_val)
        at = compute_accuracy(model, X_train, y_train)
        av = compute_accuracy(model, X_val,   y_val)
        history["loss_train"].append(lt)
        history["loss_val"].append(lv)
        history["acc_train"].append(at)
        history["acc_val"].append(av)
        return lt, lv, at, av
 
    # estado antes de treinar (época 0)
    lt, lv, at, av = record()
 
    if verbose:
        mode = f"batch={batch_size}" if batch_size < n else "batch completo"
        print(f"  Modo: {mode}")
        print(f"  {'Época':>6}  {'Loss train':>11}  {'Loss val':>9}  {'Acc val':>8}")
        print(f"  {'─'*6}  {'─'*11}  {'─'*9}  {'─'*8}")
        print(f"  {'0 (init)':>6}  {lt:>11.4f}  {lv:>9.4f}  {av:>8.1%}")
 
    checkpoints = set(range(0, n_epochs + 1, max(1, n_epochs // 10))) | {n_epochs}
    indices     = list(range(n))
 
    for epoch in range(1, n_epochs + 1):
        # embaralha os índices a cada época para variar a ordem dos mini-batches
        random.shuffle(indices)
 
        for start in range(0, n, batch_size):
            batch_idx  = indices[start : start + batch_size]
            X_batch    = [X_train[i] for i in batch_idx]
            y_batch    = [y_train[i] for i in batch_idx]
            model.forward(X_batch)
            model.backward(y_batch, learning_rate=learning_rate)
 
        lt, lv, at, av = record()
 
        if verbose and epoch in checkpoints:
            print(f"  {epoch:>6}  {lt:>11.4f}  {lv:>9.4f}  {av:>8.1%}")
 
    return history


