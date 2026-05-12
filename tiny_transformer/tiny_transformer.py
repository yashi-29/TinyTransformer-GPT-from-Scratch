from __future__ import annotations

from dataclasses import dataclass
from math import inf, sqrt
from typing import Self

from .tensor import (
    Matrix,
    Rng,
    add,
    add_vector,
    assert_matrix,
    create_rng,
    gelu,
    layer_norm,
    matmul,
    random_matrix,
    sample_from_logits,
    softmax,
    take_rows,
    transpose,
)


@dataclass(frozen=True)
class TinyTransformerConfig:
    vocab_size: int
    context_size: int = 32
    embedding_size: int = 32
    head_count: int = 4
    layer_count: int = 2
    feed_forward_size: int = 64
    seed: int = 1

    def validate(self) -> Self:
        integer_fields = {
            "vocab_size": self.vocab_size,
            "context_size": self.context_size,
            "embedding_size": self.embedding_size,
            "head_count": self.head_count,
            "layer_count": self.layer_count,
            "feed_forward_size": self.feed_forward_size,
        }

        for field, value in integer_fields.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")

        if self.embedding_size % self.head_count != 0:
            raise ValueError("embedding_size must be divisible by head_count")

        return self


class TinyTransformer:
    def __init__(self, config: TinyTransformerConfig) -> None:
        self.config = config.validate()
        self.rng = create_rng(self.config.seed)
        self.parameters = _initialize_parameters(self.config, self.rng)

    def forward(self, token_ids: list[int]) -> Matrix:
        self._assert_token_ids(token_ids)

        hidden = add(
            take_rows(self.parameters["token_embeddings"], token_ids),
            self.parameters["position_embeddings"][: len(token_ids)],
        )

        for layer in self.parameters["layers"]:
            attention_input = layer_norm(hidden, layer["attention_norm_gamma"], layer["attention_norm_beta"])
            attention_output = _causal_self_attention(attention_input, layer, self.config)
            hidden = add(hidden, attention_output)

            feed_forward_input = layer_norm(hidden, layer["feed_forward_norm_gamma"], layer["feed_forward_norm_beta"])
            feed_forward_output = _feed_forward(feed_forward_input, layer)
            hidden = add(hidden, feed_forward_output)

        normalized = layer_norm(hidden, self.parameters["final_norm_gamma"], self.parameters["final_norm_beta"])
        return matmul(normalized, transpose(self.parameters["token_embeddings"]))

    def next_token_logits(self, token_ids: list[int]) -> list[float]:
        logits = self.forward(token_ids)
        return logits[-1]

    def generate(
        self,
        seed_token_ids: list[int],
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        rng: Rng | None = None,
    ) -> list[int]:
        if not seed_token_ids:
            raise TypeError("seed_token_ids must contain at least one token")

        sampler_rng = rng or self.rng
        output = [*seed_token_ids]

        for _ in range(max_new_tokens):
            context = output[-self.config.context_size :]
            next_token = sample_from_logits(self.next_token_logits(context), sampler_rng, temperature)
            output.append(next_token)

        return output

    def _assert_token_ids(self, token_ids: list[int]) -> None:
        if not token_ids:
            raise TypeError("token_ids must contain at least one token")

        if len(token_ids) > self.config.context_size:
            raise ValueError(f"token_ids length cannot exceed context_size {self.config.context_size}")

        for token_id in token_ids:
            if not isinstance(token_id, int) or token_id < 0 or token_id >= self.config.vocab_size:
                raise ValueError(f"token id {token_id} is outside vocabulary bounds")


def _causal_self_attention(input_matrix: Matrix, layer: dict[str, Matrix | list[float]], config: TinyTransformerConfig) -> Matrix:
    queries = matmul(input_matrix, layer["query"])
    keys = matmul(input_matrix, layer["key"])
    values = matmul(input_matrix, layer["value"])
    head_size = config.embedding_size // config.head_count
    sequence_length = len(input_matrix)
    head_outputs: Matrix = [[] for _ in range(sequence_length)]

    for head in range(config.head_count):
        start = head * head_size
        end = start + head_size
        query_head = _slice_columns(queries, start, end)
        key_head = _slice_columns(keys, start, end)
        value_head = _slice_columns(values, start, end)
        scores = [
            [(-inf if col_index > row_index else score / sqrt(head_size)) for col_index, score in enumerate(row)]
            for row_index, row in enumerate(matmul(query_head, transpose(key_head)))
        ]

        attention_weights = [softmax(row) for row in scores]
        context = matmul(attention_weights, value_head)

        for row in range(sequence_length):
            head_outputs[row].extend(context[row])

    return matmul(head_outputs, layer["output"])


def _feed_forward(input_matrix: Matrix, layer: dict[str, Matrix | list[float]]) -> Matrix:
    hidden = gelu(add_vector(matmul(input_matrix, layer["feed_forward_in"]), layer["feed_forward_in_bias"]))
    return matmul(hidden, layer["feed_forward_out"])


def _initialize_parameters(config: TinyTransformerConfig, rng: Rng) -> dict:
    return {
        "token_embeddings": random_matrix(config.vocab_size, config.embedding_size, rng),
        "position_embeddings": random_matrix(config.context_size, config.embedding_size, rng),
        "final_norm_gamma": [1.0] * config.embedding_size,
        "final_norm_beta": [0.0] * config.embedding_size,
        "layers": [
            {
                "attention_norm_gamma": [1.0] * config.embedding_size,
                "attention_norm_beta": [0.0] * config.embedding_size,
                "query": random_matrix(config.embedding_size, config.embedding_size, rng),
                "key": random_matrix(config.embedding_size, config.embedding_size, rng),
                "value": random_matrix(config.embedding_size, config.embedding_size, rng),
                "output": random_matrix(config.embedding_size, config.embedding_size, rng),
                "feed_forward_norm_gamma": [1.0] * config.embedding_size,
                "feed_forward_norm_beta": [0.0] * config.embedding_size,
                "feed_forward_in": random_matrix(config.embedding_size, config.feed_forward_size, rng),
                "feed_forward_in_bias": [0.0] * config.feed_forward_size,
                "feed_forward_out": random_matrix(config.feed_forward_size, config.embedding_size, rng),
            }
            for _ in range(config.layer_count)
        ],
    }


def _slice_columns(matrix: Matrix, start: int, end: int) -> Matrix:
    assert_matrix(matrix, "matrix")
    return [row[start:end] for row in matrix]
