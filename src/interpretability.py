"""Ferramentas simples de interpretabilidade para a MLP."""

from typing import List, Literal, Optional, Protocol, Sequence


class InterpretabilityModel(Protocol):
    def forward(self, x: List[List[float]]) -> List[List[float]]: ...

    def backward(self, d_out: List[List[float]]) -> List[List[float]]: ...

    def predict_proba(self, x: List[List[float]]) -> List[List[float]]: ...


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda index: values[index])


def gradient_sensitivity(
    model: InterpretabilityModel,
    sample: Sequence[float],
    target_class: Optional[int] = None,
) -> List[float]:
    sample_batch = [list(sample)]
    scores = model.forward(sample_batch)
    if not scores or len(scores) != 1:
        raise ValueError("O modelo deve retornar um batch com uma amostra")

    sample_scores = scores[0]
    if target_class is None:
        target_class = _argmax(sample_scores)

    upstream = [[0.0 for _ in sample_scores]]
    upstream[0][target_class] = 1.0
    grad_input = model.backward(upstream)
    return grad_input[0]


def feature_ablation_importance(
    model: InterpretabilityModel,
    x: Sequence[Sequence[float]],
    baseline: Literal["mean", "zero"] = "mean",
) -> List[float]:
    x_list = [list(row) for row in x]
    if not x_list:
        return []
    if len(x_list[0]) == 0:
        return []
    if any(len(row) != len(x_list[0]) for row in x_list):
        raise ValueError("X deve ser uma matriz 2D")

    feature_count = len(x_list[0])
    if baseline == "mean":
        reference = [
            sum(row[index] for row in x_list) / len(x_list)
            for index in range(feature_count)
        ]
    elif baseline == "zero":
        reference = [0.0 for _ in range(feature_count)]
    else:
        raise ValueError("baseline deve ser 'mean' ou 'zero'")

    base_probs = model.predict_proba(x_list)
    base_pred = [_argmax(row) for row in base_probs]
    original_confidence = [
        row[prediction] for row, prediction in zip(base_probs, base_pred)
    ]

    importances: List[float] = []
    for feature_index in range(feature_count):
        perturbed = [row[:] for row in x_list]
        for row in perturbed:
            row[feature_index] = reference[feature_index]

        perturbed_probs = model.predict_proba(perturbed)
        perturbed_confidence = [
            row[prediction]
            for row, prediction in zip(perturbed_probs, base_pred)
        ]

        delta = sum(
            original - perturbed_value
            for original, perturbed_value in zip(
                original_confidence, perturbed_confidence
            )
        )
        importances.append(delta / len(x_list))

    return importances
