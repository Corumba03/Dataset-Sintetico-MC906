"""Loop de treino da MLP e helpers de acompanhamento de métricas."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from src.func_tests import compute_accuracy
from src.loss import cross_entropy, cross_entropy_gradient
from src.mlp import MLP


def _record_metrics(model: MLP, X_train: List, y_train: List, X_val: List, y_val: List, history: Dict[str, List]) -> Tuple[float, float, float, float]:
    """Calcula e armazena loss/acurácia para treino e validação."""
    lt = cross_entropy(model.forward(X_train), y_train)
    lv = cross_entropy(model.forward(X_val), y_val)
    at = compute_accuracy(model, X_train, y_train)
    av = compute_accuracy(model, X_val, y_val)
    history["loss_train"].append(lt)
    history["loss_val"].append(lv)
    history["acc_train"].append(at)
    history["acc_val"].append(av)
    return lt, lv, at, av


def _format_progress(epoch_label: str, lt: float, lv: float, av: float) -> str:
    return f"  {epoch_label:>6}  {lt:>11.4f}  {lv:>9.4f}  {av:>8.1%}"


def train(
    model: MLP,
    X_train: List,
    y_train: List,
    X_val: List,
    y_val: List,
    batch_size: int = None,
    n_epochs: int = 200,
    learning_rate: float = 0.05,
    seed: int = None,
    verbose: bool = True,
) -> Dict[str, List]:
    """Treina a MLP e coleta métricas a cada época."""
    n = len(X_train)
    batch_size = batch_size or n
    batch_size = min(batch_size, n)
    rng = random.Random(seed)

    history = {"loss_train": [], "loss_val": [],
               "acc_train": [], "acc_val": []}

    # estado antes de treinar (época 0)
    lt, lv, at, av = _record_metrics(
        model, X_train, y_train, X_val, y_val, history)

    if verbose:
        mode = f"batch={batch_size}" if batch_size < n else "batch completo"
        print(f"  Modo: {mode}")
        print(f"  {'Época':>6}  {'Loss train':>11}  {'Loss val':>9}  {'Acc val':>8}")
        print(f"  {'─'*6}  {'─'*11}  {'─'*9}  {'─'*8}")
        print(_format_progress("0 (init)", lt, lv, av))

    checkpoints = set(
        range(0, n_epochs + 1, max(1, n_epochs // 10))) | {n_epochs}
    indices = list(range(n))

    for epoch in range(1, n_epochs + 1):
        rng.shuffle(indices)

        for start in range(0, n, batch_size):
            batch_idx = indices[start: start + batch_size]
            X_batch = [X_train[i] for i in batch_idx]
            y_batch = [y_train[i] for i in batch_idx]
            probs = model.forward(X_batch)
            d_out = cross_entropy_gradient(probs, y_batch)
            model.backward(d_out)
            for layer in model.layers:
                if hasattr(layer, "update_params"):
                    layer.update_params(learning_rate)

        lt, lv, at, av = _record_metrics(
            model, X_train, y_train, X_val, y_val, history)

        if verbose and epoch in checkpoints:
            print(_format_progress(str(epoch), lt, lv, av))

    return history
