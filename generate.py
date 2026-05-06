from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from textgen.data import load_vocab


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a trained char-level model.")
    p.add_argument("--artifacts", type=str, default="artifacts", help="Artifacts directory.")
    p.add_argument("--prompt", type=str, default="", help="Prompt text.")
    p.add_argument("--length", type=int, default=500, help="Number of characters to generate.")
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    return p.parse_args()


def sample_from_logits(logits: tf.Tensor, temperature: float) -> tf.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = logits / temperature
    return tf.random.categorical(logits, num_samples=1)  # (batch, 1)


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts)

    vocab = load_vocab(artifacts_dir / "vocab.json")
    model = tf.keras.models.load_model(artifacts_dir / "model.keras")

    if args.prompt:
        for ch in args.prompt:
            if ch not in vocab.char2idx:
                raise ValueError(
                    f"Prompt contains character not in vocab: {ch!r}. "
                    "Train on data that includes it, or change the prompt."
                )

    input_ids = [vocab.char2idx[c] for c in args.prompt] if args.prompt else [0]
    input_tensor = tf.constant([input_ids], dtype=tf.int32)

    generated = []
    for _ in range(args.length):
        logits = model(input_tensor)  # (1, T, vocab)
        next_logits = logits[:, -1, :]  # (1, vocab)
        next_id = sample_from_logits(next_logits, temperature=args.temperature)  # (1, 1)
        next_id_int = int(next_id[0, 0].numpy())
        generated.append(vocab.idx2char[next_id_int])
        input_tensor = tf.concat([input_tensor, tf.constant([[next_id_int]], tf.int32)], axis=1)

    out = args.prompt + "".join(generated)
    print(out)


if __name__ == "__main__":
    main()

    # The error indicates that numpy is not found. Please ensure numpy is installed:
    # You can install it using pip:
    # pip install numpy