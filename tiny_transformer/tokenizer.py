from __future__ import annotations


class CharacterTokenizer:
    def __init__(self, vocabulary: list[str]) -> None:
        unique_tokens = list(dict.fromkeys(vocabulary))
        if not unique_tokens:
            raise TypeError("vocabulary must contain at least one token")

        self.tokens = unique_tokens
        self.token_to_id = {token: index for index, token in enumerate(unique_tokens)}

    @classmethod
    def from_text(cls, text: str) -> CharacterTokenizer:
        return cls(sorted(text))

    @property
    def size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in text:
            if token not in self.token_to_id:
                raise ValueError(f"Unknown token: {token!r}")
            ids.append(self.token_to_id[token])

        return ids

    def decode(self, ids: list[int]) -> str:
        chars: list[str] = []
        for token_id in ids:
            if not isinstance(token_id, int) or token_id < 0 or token_id >= len(self.tokens):
                raise ValueError(f"Unknown token id: {token_id}")
            chars.append(self.tokens[token_id])

        return "".join(chars)
