from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from textgen.data import build_vocab, load_text, make_training_pairs, save_vocab
from textgen.model import build_char_lstm_model, compile_for_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a character-level LSTM text generator.")
    p.add_argument("--data", type=str, required=True, help="Path to a plain-text file.")
    p.add_argument("--artifacts", type=str, default="artifacts", help="Output directory.")

    p.add_argument("--seq-len", type=int, default=120, help="Sequence length.")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    p.add_argument("--buffer-size", type=int, default=10000, help="Shuffle buffer size.")

    p.add_argument("--embedding-dim", type=int, default=256, help="Embedding size.")
    p.add_argument("--rnn-units", type=int, default=1024, help="LSTM hidden size.")
    p.add_argument("--dropout", type=float, default=0.0, help="LSTM dropout.")

    p.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    p.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    text = load_text(args.data)
    vocab = build_vocab(text)

    encoded = vocab.encode(text)
    xs, ys = make_training_pairs(encoded, seq_len=args.seq_len)
    x_np = np.asarray(xs, dtype=np.int32)
    y_np = np.asarray(ys, dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((x_np, y_np))
    ds = ds.shuffle(args.buffer_size).batch(args.batch_size, drop_remainder=True).prefetch(
        tf.data.AUTOTUNE
    )

    model = build_char_lstm_model(
        vocab_size=vocab.size,
        embedding_dim=args.embedding_dim,
        rnn_units=args.rnn_units,
        dropout=args.dropout,
    )
    compile_for_training(model, learning_rate=args.learning_rate)

    artifacts_dir = Path(args.artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_vocab(vocab, artifacts_dir / "vocab.json")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(artifacts_dir / "ckpt.weights.h5"),
            save_weights_only=True,
            save_best_only=False,
        )
    ]

    model.fit(ds, epochs=args.epochs, callbacks=callbacks)
    model.save(artifacts_dir / "model.keras")

    print(f"Saved: {artifacts_dir / 'model.keras'}")
    print(f"Saved: {artifacts_dir / 'vocab.json'}")


if __name__ == "__main__":
    main()

