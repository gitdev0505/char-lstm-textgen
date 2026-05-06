from __future__ import annotations

import tensorflow as tf


def build_char_lstm_model(
    *,
    vocab_size: int,
    embedding_dim: int = 256,
    rnn_units: int = 1024,
    dropout: float = 0.0,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(None,), dtype=tf.int32)
    x = tf.keras.layers.Embedding(vocab_size, embedding_dim)(inputs)
    x = tf.keras.layers.LSTM(
        rnn_units, return_sequences=True, dropout=dropout, recurrent_dropout=0.0
    )(x)
    logits = tf.keras.layers.Dense(vocab_size)(x)
    model = tf.keras.Model(inputs=inputs, outputs=logits)
    return model


def compile_for_training(model: tf.keras.Model, learning_rate: float = 1e-3) -> None:
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss=loss)

