from unittest import TestCase

from tiny_transformer import CharacterTokenizer


class CharacterTokenizerTest(TestCase):
    def test_encodes_and_decodes_known_characters(self) -> None:
        tokenizer = CharacterTokenizer.from_text("banana")
        ids = tokenizer.encode("ban")

        self.assertEqual(ids, [1, 0, 2])
        self.assertEqual(tokenizer.decode(ids), "ban")

    def test_rejects_unknown_characters(self) -> None:
        tokenizer = CharacterTokenizer.from_text("abc")

        with self.assertRaisesRegex(ValueError, "Unknown token"):
            tokenizer.encode("abcd")
