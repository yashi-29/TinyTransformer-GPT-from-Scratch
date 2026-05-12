from unittest import TestCase

from tiny_transformer.tensor import matmul, softmax


class TensorTest(TestCase):
    def test_matmul_multiplies_rectangular_matrices(self) -> None:
        self.assertEqual(
            matmul(
                [
                    [1, 2, 3],
                    [4, 5, 6],
                ],
                [
                    [7, 8],
                    [9, 10],
                    [11, 12],
                ],
            ),
            [
                [58, 64],
                [139, 154],
            ],
        )

    def test_softmax_returns_normalized_probabilities(self) -> None:
        probabilities = softmax([1, 2, 3])

        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertGreater(probabilities[2], probabilities[1])
        self.assertGreater(probabilities[1], probabilities[0])
