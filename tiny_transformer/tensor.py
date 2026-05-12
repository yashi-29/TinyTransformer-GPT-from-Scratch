from __future__ import annotations

from collections.abc import Callable, Sequence
from math import exp, isfinite, sqrt, tanh

Matrix = list[list[float]]
Rng = Callable[[], float]


def create_rng(seed: int = 1) -> Rng:
    state = seed & 0xFFFFFFFF

    def rng() -> float:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 0x100000000

    return rng


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def random_matrix(rows: int, cols: int, rng: Rng, scale: float = 0.02) -> Matrix:
    return [[(rng() * 2.0 - 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def assert_matrix(matrix: Matrix, name: str) -> None:
    if not matrix or not isinstance(matrix[0], list):
        raise TypeError(f"{name} must be a non-empty matrix")

    cols = len(matrix[0])
    if cols == 0 or any(not isinstance(row, list) or len(row) != cols for row in matrix):
        raise TypeError(f"{name} must be rectangular")


def add(a: Matrix, b: Matrix) -> Matrix:
    assert_matrix(a, "a")
    assert_matrix(b, "b")
    _assert_same_shape(a, b, "add")
    return [[value + b[row_index][col_index] for col_index, value in enumerate(row)] for row_index, row in enumerate(a)]


def add_vector(matrix: Matrix, vector: Sequence[float]) -> Matrix:
    assert_matrix(matrix, "matrix")
    if len(vector) != len(matrix[0]):
        raise TypeError("vector length must match matrix columns")

    return [[value + vector[col_index] for col_index, value in enumerate(row)] for row in matrix]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    assert_matrix(a, "a")
    assert_matrix(b, "b")

    if len(a[0]) != len(b):
        raise ValueError(f"matmul shape mismatch: {len(a)}x{len(a[0])} cannot multiply {len(b)}x{len(b[0])}")

    result = zeros(len(a), len(b[0]))
    for row in range(len(a)):
        for inner in range(len(b)):
            for col in range(len(b[0])):
                result[row][col] += a[row][inner] * b[inner][col]

    return result


def transpose(matrix: Matrix) -> Matrix:
    assert_matrix(matrix, "matrix")
    return [list(col) for col in zip(*matrix, strict=True)]


def softmax(vector: Sequence[float]) -> list[float]:
    finite_values = [value for value in vector if isfinite(value)]
    max_value = max(finite_values)
    exps = [exp(value - max_value) if isfinite(value) else 0.0 for value in vector]
    total = sum(exps)
    return [value / total for value in exps]


def layer_norm(matrix: Matrix, gamma: Sequence[float], beta: Sequence[float], epsilon: float = 1e-5) -> Matrix:
    assert_matrix(matrix, "matrix")
    if len(gamma) != len(matrix[0]) or len(beta) != len(matrix[0]):
        raise ValueError("layer_norm parameters must match matrix columns")

    normalized: Matrix = []
    for row in matrix:
        mean = sum(row) / len(row)
        variance = sum((value - mean) ** 2 for value in row) / len(row)
        denominator = sqrt(variance + epsilon)
        normalized.append([((value - mean) / denominator) * gamma[index] + beta[index] for index, value in enumerate(row)])

    return normalized


def gelu(matrix: Matrix) -> Matrix:
    assert_matrix(matrix, "matrix")
    coefficient = sqrt(2.0 / 3.141592653589793)
    return [
        [0.5 * value * (1.0 + tanh(coefficient * (value + 0.044715 * value**3))) for value in row]
        for row in matrix
    ]


def take_rows(matrix: Matrix, indexes: Sequence[int]) -> Matrix:
    assert_matrix(matrix, "matrix")
    rows: Matrix = []
    for index in indexes:
        if not isinstance(index, int) or index < 0 or index >= len(matrix):
            raise IndexError(f"row index {index} is outside matrix bounds")
        rows.append([*matrix[index]])

    return rows


def sample_from_logits(logits: Sequence[float], rng: Rng, temperature: float = 1.0) -> int:
    if temperature <= 0:
        return argmax(logits)

    probabilities = softmax([value / temperature for value in logits])
    target = rng()
    cumulative = 0.0

    for index, probability in enumerate(probabilities):
        cumulative += probability
        if target <= cumulative:
            return index

    return len(probabilities) - 1


def argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _assert_same_shape(a: Matrix, b: Matrix, operation: str) -> None:
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError(f"{operation} shape mismatch")
