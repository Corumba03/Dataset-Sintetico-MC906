"""Utilitários de hiperparâmetros para reutilização em notebooks.

Este módulo concentra tudo que não é plot: carga de dados, construção de modelo,
treino e rotinas de comparação de hiperparâmetros.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import random
from statistics import mean, pstdev
from typing import Callable, Dict, List, Tuple

from src.func_tests import build_model, compute_accuracy
from src.loss import cross_entropy
from src.training import train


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


def _describe_architecture(layer_sizes: List[int]) -> str:
    return "→".join(str(size) for size in layer_sizes)


def _n_params(layer_sizes: List[int]) -> int:
    return sum(layer_sizes[i] * layer_sizes[i + 1] + layer_sizes[i + 1] for i in range(len(layer_sizes) - 1))


def _record_metrics(model, X_train, y_train, X_val, y_val, history: Dict[str, List]) -> Tuple[float, float, float, float]:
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


def train_with_history(
    model,
    X_train: List,
    y_train: List,
    X_val: List,
    y_val: List,
    batch_size: int = None,
    n_epochs: int = 200,
    learning_rate: float = 0.05,
    verbose: bool = True,
) -> Dict[str, List]:
    """Treina a MLP e coleta métricas a cada época."""
    n = len(X_train)
    batch_size = batch_size or n
    batch_size = min(batch_size, n)

    history = {"loss_train": [], "loss_val": [], "acc_train": [], "acc_val": []}

    lt, lv, at, av = _record_metrics(model, X_train, y_train, X_val, y_val, history)

    if verbose:
        mode = f"batch={batch_size}" if batch_size < n else "batch completo"
        print(f"  Modo: {mode}")
        print(f"  {'Época':>6}  {'Loss train':>11}  {'Loss val':>9}  {'Acc val':>8}")
        print(f"  {'─'*6}  {'─'*11}  {'─'*9}  {'─'*8}")
        print(_format_progress("0 (init)", lt, lv, av))

    checkpoints = set(range(0, n_epochs + 1, max(1, n_epochs // 10))) | {n_epochs}
    indices = list(range(n))

    for epoch in range(1, n_epochs + 1):
        random.shuffle(indices)

        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            X_batch = [X_train[i] for i in batch_idx]
            y_batch = [y_train[i] for i in batch_idx]
            model.forward(X_batch)
            model.backward(y_batch, learning_rate=learning_rate)

        lt, lv, at, av = _record_metrics(model, X_train, y_train, X_val, y_val, history)

        if verbose and epoch in checkpoints:
            print(_format_progress(str(epoch), lt, lv, av))

    return history


def run_experiment(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    layer_sizes: List[int] = None,
    n_epochs: int = 200,
    learning_rate: float = 0.05,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    plot_dataset_fn=None,
    plot_boundary_fn=None,
    plot_curves_fn=None,
    gridspec_module=None,
    plt_module=None,
) -> Dict:
    """Pipeline completo sem plots: carrega dados, treina e retorna artefatos."""
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        dataset_fn, dataset_kwargs, train_ratio, val_ratio
    )
    n_features = len(X_train[0])
    n_classes = len(set(y_train))

    if layer_sizes is None:
        layer_sizes = [n_features, 8, 4, n_classes]

    print(f"\n{'='*55}")
    print(f"  {dataset_fn.__name__} | lr={learning_rate} | épocas={n_epochs}")
    print(f"  Arquitetura : {layer_sizes}")
    print(f"  Splits      : treino={len(X_train)} | val={len(X_val)} | teste={len(X_test)}")
    print(f"{'='*55}")

    model = build_model(layer_sizes)
    history = train_with_history(
        model, X_train, y_train, X_val, y_val,
        n_epochs=n_epochs, learning_rate=learning_rate
    )

    acc_val = history["acc_val"][-1]
    acc_test = compute_accuracy(model, X_test, y_test)

    print(f"\n  Acurácia val  : {acc_val:.1%}")
    print(f"  Acurácia teste: {acc_test:.1%}  ← resultado final")

    result = {
        "model": model,
        "history": history,
        "data": (X_train, y_train, X_val, y_val, X_test, y_test),
        "acc_test": acc_test,
    }

    if plot_dataset_fn is not None and plot_boundary_fn is not None and plot_curves_fn is not None and gridspec_module is not None and plt_module is not None:
        fig = plt_module.figure(figsize=(16, 4))
        gs = gridspec_module.GridSpec(1, 4, figure=fig)
        plot_dataset_fn(X_train, y_train, X_test, y_test, title="Dataset (treino + teste)", ax=fig.add_subplot(gs[0]))
        plot_boundary_fn(model, X_train, y_train, X_test, y_test, title="Fronteira de decisão", ax=fig.add_subplot(gs[1]))
        plot_curves_fn(history, title="", ax_loss=fig.add_subplot(gs[2]), ax_acc=fig.add_subplot(gs[3]))
        fig.suptitle(
            f"{dataset_fn.__name__} | lr={learning_rate} | épocas={n_epochs} | acc_val={acc_val:.1%} | acc_teste={acc_test:.1%}",
            fontsize=12, y=1.02,
        )
        plt_module.tight_layout()
        plt_module.show()

    return result


def compare_lr(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    learning_rates: List[float] = None,
    layer_sizes: List[int] = None,
    n_epochs: int = 200,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    plot_boundary_fn=None,
    plot_curves_fn=None,
    plt_module=None,
) -> Dict[float, Dict]:
    """Treina a mesma arquitetura para diferentes learning rates e compara resultados."""
    if learning_rates is None:
        learning_rates = [0.001, 0.01, 0.05, 0.1]

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        dataset_fn, dataset_kwargs, train_ratio, val_ratio
    )
    n_features = len(X_train[0])
    n_classes = len(set(y_train))

    if layer_sizes is None:
        layer_sizes = [n_features, 8, 4, n_classes]

    print(f"\n{'='*55}")
    print(f"  Comparação de Learning Rates — {dataset_fn.__name__}")
    print(f"  Arquitetura: {layer_sizes} | épocas: {n_epochs}")
    print(f"  Splits: treino={len(X_train)} | val={len(X_val)} | teste={len(X_test)}")
    print(f"  LRs testados: {learning_rates}")
    print(f"{'='*55}")

    results = {}
    n_lr = len(learning_rates)

    if plot_boundary_fn is not None and plot_curves_fn is not None and plt_module is not None:
        fig, axes = plt_module.subplots(n_lr, 3, figsize=(14, 4 * n_lr))
        if n_lr == 1:
            axes = [axes]
    else:
        axes = None

    for row, lr in enumerate(learning_rates):
        print(f"\n  ── lr = {lr} ──")
        model = build_model(layer_sizes)
        history = train_with_history(model, X_train, y_train, X_val, y_val, n_epochs=n_epochs, learning_rate=lr, verbose=False)
        acc_val = history["acc_val"][-1]
        print(f"  Acc val   : {acc_val:.1%}")

        results[lr] = {"model": model, "history": history}

        if axes is not None:
            row_title = f"lr={lr} | acc_val={acc_val:.1%}"
            plot_boundary_fn(model, X_train, y_train, X_val, y_val, title=f"Fronteira ({row_title})", ax=axes[row][0])
            plot_curves_fn(history, title=row_title, ax_loss=axes[row][1], ax_acc=axes[row][2])

    best_lr = max(results, key=lambda lr: results[lr]["history"]["acc_val"][-1])
    acc_test = compute_accuracy(results[best_lr]["model"], X_test, y_test)
    print(f"\n  Melhor lr (val): {best_lr}")
    print(f"  Acurácia TESTE do melhor modelo: {acc_test:.1%}  ← resultado final")

    if plt_module is not None and axes is not None:
        fig.suptitle(f"Comparação de Learning Rates — {dataset_fn.__name__} | {n_epochs} épocas", fontsize=13, y=1.01)
        plt_module.tight_layout()
        plt_module.show()

        fig_line, ax_line = plt_module.subplots(figsize=(7, 4))
        lrs = list(results.keys())
        accs_val = [results[lr]["history"]["acc_val"][-1] * 100 for lr in lrs]
        accs_tr = [results[lr]["history"]["acc_train"][-1] * 100 for lr in lrs]
        accs_tst = [compute_accuracy(results[lr]["model"], X_test, y_test) * 100 for lr in lrs]
        ax_line.plot(lrs, accs_tr, "o-", color="#4C72B0", label="Treino", linewidth=2, markersize=7)
        ax_line.plot(lrs, accs_val, "o-", color="#DD8452", label="Validação", linewidth=2, markersize=7)
        ax_line.plot(lrs, accs_tst, "s--", color="#2ca02c", label="Teste", linewidth=2, markersize=7)
        ax_line.plot(best_lr, acc_test * 100, "*", color="#2ca02c", markersize=16, zorder=5, label=f"Melhor (lr={best_lr})")
        ax_line.set_xscale("log")
        ax_line.set_xlabel("Learning Rate (escala log)", fontsize=11)
        ax_line.set_ylabel("Acurácia (%)", fontsize=11)
        ax_line.set_ylim(0, 110)
        ax_line.set_title(f"Acurácia final por Learning Rate — {dataset_fn.__name__} | {n_epochs} épocas", fontsize=11)
        ax_line.legend(fontsize=10)
        ax_line.grid(True, which="both", linestyle="--", alpha=0.5)
        plt_module.tight_layout()
        plt_module.show()

    return results


def _run_lr_trial(payload: Dict) -> Dict:
    lr = payload["lr"]
    run_idx = payload["run_idx"]
    seed = payload["seed"]
    layer_sizes = payload["layer_sizes"]
    n_epochs = payload["n_epochs"]
    X_train = payload["X_train"]
    y_train = payload["y_train"]
    X_val = payload["X_val"]
    y_val = payload["y_val"]
    X_test = payload["X_test"]
    y_test = payload["y_test"]

    random.seed(seed)
    model = build_model(layer_sizes)
    history = train(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        n_epochs=n_epochs,
        learning_rate=lr,
        seed=seed,
        verbose=False,
    )

    return {
        "lr": lr,
        "run_idx": run_idx,
        "seed": seed,
        "history": history,
        "acc_val": history["acc_val"][-1],
        "acc_test": compute_accuracy(model, X_test, y_test),
        "loss_val": history["loss_val"][-1],
        "loss_test": cross_entropy(model.forward(X_test), y_test),
    }


def compare_lr_many(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    learning_rates: List[float] = None,
    layer_sizes: List[int] = None,
    n_epochs: int = 200,
    n_runs_per_lr: int = 5,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    base_seed: int = 0,
    parallel: bool = True,
    max_workers: int = None,
) -> Dict[float, Dict]:
    """Executa vários treinos por learning rate e resume média/desvio padrão."""
    if learning_rates is None:
        learning_rates = [0.001, 0.01, 0.05, 0.1]
    if n_runs_per_lr < 1:
        raise ValueError("n_runs_per_lr deve ser >= 1")

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        dataset_fn, dataset_kwargs, train_ratio, val_ratio
    )
    n_features = len(X_train[0])
    n_classes = len(set(y_train))

    if layer_sizes is None:
        layer_sizes = [n_features, 8, 4, n_classes]

    print(f"\n{'='*60}")
    print(f"  Repetições por Learning Rate — {dataset_fn.__name__}")
    print(f"  Arquitetura: {layer_sizes} | épocas: {n_epochs} | runs/lr: {n_runs_per_lr}")
    print(f"  Splits: treino={len(X_train)} | val={len(X_val)} | teste={len(X_test)}")
    print(f"  LRs testados: {learning_rates}")
    print(f"  Execução: {'paralela' if parallel else 'sequencial'}")
    print(f"{'='*60}")

    trials = []
    for lr_idx, lr in enumerate(learning_rates):
        for run_idx in range(n_runs_per_lr):
            seed = base_seed + lr_idx * 10_000 + run_idx
            trials.append(
                {
                    "lr": lr,
                    "run_idx": run_idx,
                    "seed": seed,
                    "layer_sizes": layer_sizes,
                    "n_epochs": n_epochs,
                    "X_train": X_train,
                    "y_train": y_train,
                    "X_val": X_val,
                    "y_val": y_val,
                    "X_test": X_test,
                    "y_test": y_test,
                }
            )

    results_by_lr = {lr: [] for lr in learning_rates}

    if parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_run_lr_trial, trial) for trial in trials]
            for future in as_completed(futures):
                trial_result = future.result()
                results_by_lr[trial_result["lr"]].append(trial_result)
    else:
        for trial in trials:
            trial_result = _run_lr_trial(trial)
            results_by_lr[trial_result["lr"]].append(trial_result)

    summary = {}
    for lr in learning_rates:
        lr_trials = sorted(results_by_lr[lr], key=lambda item: item["run_idx"])
        val_accs = [trial["acc_val"] for trial in lr_trials]
        test_accs = [trial["acc_test"] for trial in lr_trials]
        best_trial = max(lr_trials, key=lambda trial: trial["acc_val"])
        summary[lr] = {
            "trials": lr_trials,
            "acc_val_mean": mean(val_accs),
            "acc_val_std": pstdev(val_accs) if len(val_accs) > 1 else 0.0,
            "acc_test_mean": mean(test_accs),
            "acc_test_std": pstdev(test_accs) if len(test_accs) > 1 else 0.0,
            "best_trial": best_trial,
        }

    best_lr = max(summary, key=lambda lr: summary[lr]["acc_val_mean"])
    best_trial = summary[best_lr]["best_trial"]

    print("\n  Resumo por lr:")
    for lr in learning_rates:
        item = summary[lr]
        print(
            f"  lr={lr:<8}  val={item['acc_val_mean']:.1%} ± {item['acc_val_std']:.1%}  "
            f"teste={item['acc_test_mean']:.1%} ± {item['acc_test_std']:.1%}"
        )

    print(f"\n  Melhor lr pela média de validação: {best_lr}")
    print(
        f"  Melhor run desse lr: seed={best_trial['seed']} | "
        f"acc_val={best_trial['acc_val']:.1%} | acc_teste={best_trial['acc_test']:.1%}"
    )

    return summary


def compare_architectures(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    architectures: List[List[int]] = None,
    n_epochs: int = 200,
    learning_rate: float = 0.05,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    plot_boundary_fn=None,
    plot_curves_fn=None,
    plt_module=None,
) -> Dict[str, Dict]:
    """Treina o mesmo dataset com diferentes arquiteturas e compara resultados."""
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        dataset_fn, dataset_kwargs, train_ratio, val_ratio
    )
    n_features = len(X_train[0])
    n_classes = len(set(y_train))

    if architectures is None:
        architectures = [
            [n_features, 4, n_classes],
            [n_features, 8, 4, n_classes],
            [n_features, 16, 8, n_classes],
            [n_features, 16, 16, n_classes],
        ]

    for arch in architectures:
        if arch[0] != n_features:
            raise ValueError(f"Arquitetura {arch}: entrada ({arch[0]}) != n_features ({n_features})")
        if arch[-1] != n_classes:
            raise ValueError(f"Arquitetura {arch}: saída ({arch[-1]}) != n_classes ({n_classes})")

    def label(arch):
        return _describe_architecture(arch)

    print(f"\n{'='*55}")
    print(f"  Comparação de Arquiteturas — {dataset_fn.__name__}")
    print(f"  lr={learning_rate} | épocas: {n_epochs}")
    print(f"  Arquiteturas testadas:")
    for arch in architectures:
        total = _n_params(arch)
        print(f"    {label(arch):25s}  ({total} parâmetros)")
    print(f"{'='*55}")

    results = {}
    n_archs = len(architectures)

    if plot_boundary_fn is not None and plot_curves_fn is not None and plt_module is not None:
        fig, axes = plt_module.subplots(n_archs, 3, figsize=(14, 4 * n_archs))
        if n_archs == 1:
            axes = [axes]
    else:
        axes = None

    for row, arch in enumerate(architectures):
        lbl = label(arch)
        print(f"\n  ── {lbl} ──")

        model = build_model(arch)
        history = train_with_history(model, X_train, y_train, X_val, y_val, n_epochs=n_epochs, learning_rate=learning_rate, verbose=False)

        acc_val = history["acc_val"][-1]
        acc_tr = history["acc_train"][-1]
        loss_val = history["loss_val"][-1]
        n_params = _n_params(arch)

        print(f"  Parâmetros  : {n_params}")
        print(f"  Acc treino  : {acc_tr:.1%}")
        print(f"  Acc val     : {acc_val:.1%}")
        print(f"  Loss val    : {loss_val:.4f}")

        results[lbl] = {"model": model, "history": history, "arch": arch, "n_params": n_params}

        if axes is not None:
            row_title = f"{lbl} | {n_params} params | acc_val={acc_val:.1%}"
            plot_boundary_fn(model, X_train, y_train, X_val, y_val, title=f"Fronteira — {lbl}", ax=axes[row][0])
            plot_curves_fn(history, title=row_title, ax_loss=axes[row][1], ax_acc=axes[row][2])

    best_lbl = list(results.keys())[max(range(len(results)), key=lambda i: list(results.values())[i]["history"]["acc_val"][-1])]
    acc_test = compute_accuracy(results[best_lbl]["model"], X_test, y_test)
    print(f"\n  Melhor arquitetura (val): {best_lbl}")
    print(f"  Acurácia TESTE do melhor modelo: {acc_test:.1%}  ← resultado final")

    if plt_module is not None and axes is not None:
        fig.suptitle(f"Comparação de Arquiteturas — {dataset_fn.__name__} | lr={learning_rate} | {n_epochs} épocas", fontsize=13, y=1.01)
        plt_module.tight_layout()
        plt_module.show()

        fig_line, ax_line = plt_module.subplots(figsize=(8, 4))
        labels_list = list(results.keys())
        x_params = [results[lbl]["n_params"] for lbl in labels_list]
        accs_val = [results[lbl]["history"]["acc_val"][-1] * 100 for lbl in labels_list]
        accs_tr = [results[lbl]["history"]["acc_train"][-1] * 100 for lbl in labels_list]
        accs_tst = [compute_accuracy(results[lbl]["model"], X_test, y_test) * 100 for lbl in labels_list]
        ax_line.plot(x_params, accs_tr, "o-", color="#4C72B0", label="Treino", linewidth=2, markersize=8)
        ax_line.plot(x_params, accs_val, "o-", color="#DD8452", label="Validação", linewidth=2, markersize=8)
        ax_line.plot(x_params, accs_tst, "s--", color="#2ca02c", label="Teste", linewidth=2, markersize=8)
        ax_line.plot(results[best_lbl]["n_params"], acc_test * 100, "*", color="#2ca02c", markersize=18, zorder=5, label=f"Melhor ({best_lbl})")
        for lbl, xp, yv, yt in zip(labels_list, x_params, accs_val, accs_tr):
            ax_line.annotate(lbl, (xp, yv), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color="#DD8452")
            ax_line.annotate(lbl, (xp, yt), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#4C72B0")
        ax_line.set_xlabel("Número de parâmetros (complexidade da rede)", fontsize=11)
        ax_line.set_ylabel("Acurácia (%)", fontsize=11)
        ax_line.set_ylim(0, 115)
        ax_line.set_title(f"Acurácia final por Arquitetura — {dataset_fn.__name__} | {n_epochs} épocas", fontsize=11)
        ax_line.legend(fontsize=10)
        ax_line.grid(True, linestyle="--", alpha=0.5)
        plt_module.tight_layout()
        plt_module.show()

    return results


def compare_batch_size(
    dataset_fn: Callable,
    dataset_kwargs: dict,
    batch_sizes: List[int] = None,
    layer_sizes: List[int] = None,
    n_epochs: int = 200,
    learning_rate: float = 0.05,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    plot_boundary_fn=None,
    plot_curves_fn=None,
    plt_module=None,
) -> Dict[str, Dict]:
    """Treina a mesma arquitetura com diferentes tamanhos de batch e compara resultados."""
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        dataset_fn, dataset_kwargs, train_ratio, val_ratio
    )
    n = len(X_train)
    n_features = len(X_train[0])
    n_classes = len(set(y_train))

    if layer_sizes is None:
        layer_sizes = [n_features, 8, 4, n_classes]

    if batch_sizes is None:
        batch_sizes = [8, 32, 64, None]

    def label(bs):
        return f"batch={bs}" if bs is not None else f"batch completo ({n})"

    print(f"\n{'='*55}")
    print(f"  Comparação de Batch Sizes — {dataset_fn.__name__}")
    print(f"  Arquitetura: {layer_sizes} | lr={learning_rate} | épocas: {n_epochs}")
    print(f"  Batch sizes: {[label(b) for b in batch_sizes]}")
    print(f"{'='*55}")

    results = {}
    n_bs = len(batch_sizes)

    if plot_boundary_fn is not None and plot_curves_fn is not None and plt_module is not None:
        fig, axes = plt_module.subplots(n_bs, 3, figsize=(14, 4 * n_bs))
        if n_bs == 1:
            axes = [axes]
    else:
        axes = None

    for row, bs in enumerate(batch_sizes):
        lbl = label(bs)
        print(f"\n  ── {lbl} ──")

        model = build_model(layer_sizes)
        history = train_with_history(model, X_train, y_train, X_val, y_val, n_epochs=n_epochs, learning_rate=learning_rate, batch_size=bs, verbose=False)

        acc_val = history["acc_val"][-1]
        acc_tr = history["acc_train"][-1]
        loss_val = history["loss_val"][-1]

        print(f"  Acc treino : {acc_tr:.1%}")
        print(f"  Acc val    : {acc_val:.1%}")
        print(f"  Loss val   : {loss_val:.4f}")

        results[lbl] = {"model": model, "history": history, "batch_size": bs}

        if axes is not None:
            row_title = f"{lbl} | acc_val={acc_val:.1%}"
            plot_boundary_fn(model, X_train, y_train, X_val, y_val, title=f"Fronteira — {lbl}", ax=axes[row][0])
            plot_curves_fn(history, title=row_title, ax_loss=axes[row][1], ax_acc=axes[row][2])

    best_lbl = list(results.keys())[max(range(len(results)), key=lambda i: list(results.values())[i]["history"]["acc_val"][-1])]
    acc_test = compute_accuracy(results[best_lbl]["model"], X_test, y_test)
    print(f"\n  Melhor batch size (val): {best_lbl}")
    print(f"  Acurácia TESTE do melhor modelo: {acc_test:.1%}  ← resultado final")

    if plt_module is not None and axes is not None:
        fig.suptitle(f"Comparação de Batch Sizes — {dataset_fn.__name__} | lr={learning_rate} | {n_epochs} épocas", fontsize=13, y=1.01)
        plt_module.tight_layout()
        plt_module.show()

        fig_line, ax_line = plt_module.subplots(figsize=(8, 4))
        labels_list = list(results.keys())
        x_vals = [results[lbl]["batch_size"] or n for lbl in labels_list]
        accs_val = [results[lbl]["history"]["acc_val"][-1] * 100 for lbl in labels_list]
        accs_tr = [results[lbl]["history"]["acc_train"][-1] * 100 for lbl in labels_list]
        accs_tst = [compute_accuracy(results[lbl]["model"], X_test, y_test) * 100 for lbl in labels_list]
        ax_line.plot(x_vals, accs_tr, "o-", color="#4C72B0", label="Treino", linewidth=2, markersize=8)
        ax_line.plot(x_vals, accs_val, "o-", color="#DD8452", label="Validação", linewidth=2, markersize=8)
        ax_line.plot(x_vals, accs_tst, "s--", color="#2ca02c", label="Teste", linewidth=2, markersize=8)
        ax_line.plot(results[best_lbl]["batch_size"] or n, acc_test * 100, "*", color="#2ca02c", markersize=18, zorder=5, label=f"Melhor ({best_lbl})")
        for lbl, xv, yv in zip(labels_list, x_vals, accs_val):
            ax_line.annotate(lbl, (xv, yv), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color="#DD8452")
        ax_line.set_xscale("log")
        ax_line.set_xlabel("Tamanho do Batch (escala log)", fontsize=11)
        ax_line.set_ylabel("Acurácia (%)", fontsize=11)
        ax_line.set_ylim(0, 115)
        ax_line.set_title(f"Acurácia final por Batch Size — {dataset_fn.__name__} | {n_epochs} épocas", fontsize=11)
        ax_line.legend(fontsize=10)
        ax_line.grid(True, which="both", linestyle="--", alpha=0.5)
        plt_module.tight_layout()
        plt_module.show()

    return results
