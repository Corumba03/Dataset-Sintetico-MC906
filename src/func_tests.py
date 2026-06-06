"""Utilitários do pipeline de treino e avaliação usados no notebook de demonstração.

Este módulo concentra carregamento de dataset, construção do modelo e métricas simples.
O loop de treino fica em `src.training`.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

from src.layers import ActivatedDenseLayer, DenseLayer, SoftmaxLayer
from src.mlp import MLP


def load_dataset(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List, List, List, List, List, List]:
    """Carrega um dataset sklearn do tipo (X, y), normaliza e divide treino/val/teste."""
    from sklearn.preprocessing import StandardScaler

    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio deve ser < 1.0 para sobrar dados de teste")

    X_np, y_np = dataset_fn(**dataset_kwargs)
    scaler = StandardScaler()
    X_np = scaler.fit_transform(X_np)

    X = X_np.tolist()
    y = y_np.tolist()
    n = len(X)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_model(layer_sizes: List[int]) -> MLP:
    """Constrói uma MLP com ReLU nas camadas intermediárias e Softmax na saída."""
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes precisa ter ao menos entrada e saída: ex [2, 2]")

    layers = []
    for i in range(len(layer_sizes) - 1):
        in_dim = layer_sizes[i]
        out_dim = layer_sizes[i + 1]
        is_last_dense = i == len(layer_sizes) - 2
        if is_last_dense:
            layers.append(DenseLayer(in_dim, out_dim))
        else:
            layers.append(ActivatedDenseLayer(in_dim, out_dim))

    layers.append(SoftmaxLayer(layer_sizes[-1]))
    return MLP(layers)


def compute_accuracy(model: MLP, X: List, y: List) -> float:
    """Retorna a acurácia top-1 em um conjunto de exemplos."""
    probs = model.forward(X)
    correct = sum(1 for i, row in enumerate(probs) if row.index(max(row)) == y[i])
    return correct / len(y)
