"""Funções de visualização para treino e fronteira de decisão."""

from collections.abc import Mapping, Sequence
from typing import Any, Optional, Protocol, Tuple, cast

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


class PredictProbaModel(Protocol):
    def predict_proba(self, x: list[list[float]]) -> list[list[float]]:
        ...


class PlotAxes(Protocol):
    def plot(self, *args: object, **kwargs: object) -> Any:
        ...

    def contourf(self, *args: object, **kwargs: object) -> Any:
        ...

    def scatter(self, *args: object, **kwargs: object) -> Any:
        ...

    def set_title(self, *args: object, **kwargs: object) -> Any:
        ...

    def set_xlabel(self, *args: object, **kwargs: object) -> Any:
        ...

    def set_ylabel(self, *args: object, **kwargs: object) -> Any:
        ...

    def set_ylim(self, *args: object, **kwargs: object) -> Any:
        ...


def _new_figure(figsize: tuple[float, float]) -> Figure:
    return plt.figure(figsize=figsize)  # type: ignore


def plot_training_history(
    history: Mapping[str, Sequence[float]],
    ax_loss: PlotAxes | None = None,
    ax_accuracy: PlotAxes | None = None,
) -> Tuple[PlotAxes, PlotAxes]:
    if ax_loss is None or ax_accuracy is None:
        fig = _new_figure((10, 4))
        ax_loss = cast(PlotAxes, fig.add_subplot(1, 2, 1))
        ax_accuracy = cast(PlotAxes, fig.add_subplot(1, 2, 2))

    assert ax_loss is not None
    assert ax_accuracy is not None

    loss_history = list(history.get("loss", []))
    accuracy_history = list(history.get("accuracy", []))
    epochs = list(range(1, len(loss_history) + 1))
    ax_loss.plot(epochs, loss_history, color="#1f77b4", linewidth=2)
    ax_loss.set_title("Loss por época")
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Loss")

    ax_accuracy.plot(epochs, accuracy_history, color="#d62728", linewidth=2)
    ax_accuracy.set_title("Accuracy por época")
    ax_accuracy.set_xlabel("Época")
    ax_accuracy.set_ylabel("Accuracy")
    ax_accuracy.set_ylim(0.0, 1.05)
    return ax_loss, ax_accuracy


def plot_decision_boundary(
    model: PredictProbaModel,
    x: Sequence[Sequence[float]],
    y: Sequence[int],
    resolution: int = 200,
    ax: PlotAxes | None = None,
    title: Optional[str] = None,
) -> tuple[PlotAxes, Any]:
    if ax is None:
        fig = _new_figure((6, 5))
        ax = cast(PlotAxes, fig.add_subplot(1, 1, 1))

    assert ax is not None

    x_values = [float(point[0]) for point in x]
    y_values = [float(point[1]) for point in x]
    x_min, x_max = min(x_values) - 0.5, max(x_values) + 0.5
    y_min, y_max = min(y_values) - 0.5, max(y_values) + 0.5

    xs = [x_min + index * (x_max - x_min) / max(resolution - 1, 1)
          for index in range(resolution)]
    ys = [y_min + index * (y_max - y_min) / max(resolution - 1, 1)
          for index in range(resolution)]
    grid = [[x_value, y_value] for y_value in ys for x_value in xs]
    probabilities = model.predict_proba(grid)
    predictions = [max(range(len(row)), key=lambda index: row[index])
                   for row in probabilities]
    grid_labels = [predictions[row_index *
                               resolution:(row_index + 1) * resolution] for row_index in range(resolution)]

    contour = ax.contourf(xs, ys, grid_labels, alpha=0.35, levels=range(
        max(max(predictions) + 2, 2)), cmap="viridis")
    ax.scatter([float(point[0]) for point in x], [float(point[1])
               for point in x], c=list(y), cmap="viridis", edgecolors="white", s=35)
    ax.set_title(title or "Decision boundary")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    return ax, contour
