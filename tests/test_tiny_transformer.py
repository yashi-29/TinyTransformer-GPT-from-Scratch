from unittest import TestCase

from tiny_transformer import CharacterTokenizer, TinyTransformer, TinyTransformerConfig


class TinyTransformerTest(TestCase):
    def test_returns_one_logits_row_per_input_token(self) -> None:
        tokenizer = CharacterTokenizer.from_text("hello")
        model = TinyTransformer(
            TinyTransformerConfig(
                vocab_size=tokenizer.size,
                context_size=8,
                embedding_size=16,
                head_count=4,
                layer_count=1,
                feed_forward_size=32,
                seed=7,
            )
        )

        logits = model.forward(tokenizer.encode("hell"))

        self.assertEqual(len(logits), 4)
        self.assertEqual(len(logits[0]), tokenizer.size)

    def test_generation_is_deterministic_when_temperature_is_zero(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abcdef")
        model = TinyTransformer(
            TinyTransformerConfig(
                vocab_size=tokenizer.size,
                context_size=6,
                embedding_size=12,
                head_count=3,
                layer_count=2,
                feed_forward_size=24,
                seed=11,
            )
        )

        first = model.generate(tokenizer.encode("ab"), max_new_tokens=5, temperature=0)
        second = model.generate(tokenizer.encode("ab"), max_new_tokens=5, temperature=0)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 7)

    def test_validates_context_and_shape_constraints(self) -> None:
        with self.assertRaisesRegex(ValueError, "embedding_size must be divisible"):
            TinyTransformer(TinyTransformerConfig(vocab_size=4, embedding_size=10, head_count=3))

        model = TinyTransformer(TinyTransformerConfig(vocab_size=4, context_size=2, embedding_size=8, head_count=2))
        with self.assertRaisesRegex(ValueError, "context_size"):
            model.forward([0, 1, 2])
