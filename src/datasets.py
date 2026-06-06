"""Geração e preparação de datasets sintéticos para classificação não linear."""

from typing import List, Literal, Tuple

import math
import random


DatasetKind = Literal["moons", "circles"]


def _gaussian_noise(rng: random.Random, std: float) -> float:
    return rng.gauss(0.0, std) if std > 0.0 else 0.0


def _make_moons(n_samples: int, noise: float, random_state: int) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(random_state)
    half = n_samples // 2
    x: List[List[float]] = []
    y: List[int] = []

    for _ in range(half):
        angle = rng.random() * math.pi
        x.append([math.cos(angle) + _gaussian_noise(rng, noise),
                 math.sin(angle) + _gaussian_noise(rng, noise)])
        y.append(0)

    for _ in range(n_samples - half):
        angle = rng.random() * math.pi
        x.append([1.0 - math.cos(angle) + _gaussian_noise(rng, noise),
                 1.0 - math.sin(angle) - 0.5 + _gaussian_noise(rng, noise)])
        y.append(1)

    combined: List[Tuple[List[float], int]] = list(zip(x, y))
    rng.shuffle(combined)
    x_shuffled: List[List[float]] = [point for point, _ in combined]
    y_shuffled: List[int] = [label for _, label in combined]
    return x_shuffled, y_shuffled


def _make_circles(n_samples: int, noise: float, factor: float, random_state: int) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(random_state)
    half = n_samples // 2
    x: List[List[float]] = []
    y: List[int] = []

    for _ in range(half):
        angle = rng.random() * 2.0 * math.pi
        radius = 1.0 + _gaussian_noise(rng, noise)
        x.append([radius * math.cos(angle), radius * math.sin(angle)])
        y.append(0)

    for _ in range(n_samples - half):
        angle = rng.random() * 2.0 * math.pi
        radius = factor + _gaussian_noise(rng, noise)
        x.append([radius * math.cos(angle), radius * math.sin(angle)])
        y.append(1)

    combined: List[Tuple[List[float], int]] = list(zip(x, y))
    rng.shuffle(combined)
    x_shuffled: List[List[float]] = [point for point, _ in combined]
    y_shuffled: List[int] = [label for _, label in combined]
    return x_shuffled, y_shuffled


def train_test_split(x: List[List[float]], y: List[int], test_size: float = 0.2, random_state: int = 42) -> Tuple[List[List[float]], List[List[float]], List[int], List[int]]:
    x_list = [list(row) for row in x]
    y_list = [int(value) for value in y]
    if len(x_list) != len(y_list):
        raise ValueError("X e y devem ter o mesmo número de amostras")

    rng = random.Random(random_state)
    indices = list(range(len(x_list)))
    rng.shuffle(indices)
    split_index = int(round(len(x_list) * (1.0 - test_size)))
    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    x_train = [x_list[index] for index in train_indices]
    x_test = [x_list[index] for index in test_indices]
    y_train = [y_list[index] for index in train_indices]
    y_test = [y_list[index] for index in test_indices]
    return x_train, x_test, y_train, y_test


def normalize_features(x_train: List[List[float]], x_test: List[List[float]]) -> Tuple[List[List[float]], List[List[float]]]:
    x_train_list = [list(row) for row in x_train]
    x_test_list = [list(row) for row in x_test]
    if not x_train_list:
        return x_train_list, x_test_list

    feature_count = len(x_train_list[0])
    mean: List[float] = [sum(row[index] for row in x_train_list) / len(x_train_list)
                         for index in range(feature_count)]
    variance: List[float] = []
    for index in range(feature_count):
        var = sum((row[index] - mean[index]) **
                  2 for row in x_train_list) / len(x_train_list)
        variance.append(var if var > 0.0 else 1.0)
    std: List[float] = [math.sqrt(value) for value in variance]

    def scale(rows: List[List[float]]) -> List[List[float]]:
        return [[(value - mean[index]) / std[index] for index, value in enumerate(row)] for row in rows]

    return scale(x_train_list), scale(x_test_list)


def make_toy_dataset(kind: DatasetKind = "moons", n_samples: int = 500, noise: float = 0.2, test_size: float = 0.2, random_state: int = 42, normalize: bool = True) -> Tuple[List[List[float]], List[List[float]], List[int], List[int]]:
    if kind == "moons":
        x, y = _make_moons(n_samples=n_samples, noise=noise,
                           random_state=random_state)
    elif kind == "circles":
        x, y = _make_circles(n_samples=n_samples, noise=noise,
                             factor=0.5, random_state=random_state)
    else:
        raise ValueError("kind deve ser 'moons' ou 'circles'")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state)

    if normalize:
        x_train, x_test = normalize_features(x_train, x_test)

    return x_train, x_test, y_train, y_test
