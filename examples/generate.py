from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
from tiny_transformer import CharacterTokenizer, TinyTransformer, TinyTransformerConfig


def main() -> None:
    corpus = "tiny transformers attend to tokens"
    tokenizer = CharacterTokenizer.from_text(corpus)
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=tokenizer.size,
            context_size=24,
            embedding_size=32,
            head_count=4,
            layer_count=2,
            feed_forward_size=64,
            seed=42,
        )
    )

    prompt = "tiny"
    generated_ids = model.generate(tokenizer.encode(prompt), max_new_tokens=32, temperature=0.8)
    print(tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()
