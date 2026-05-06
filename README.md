# Keras Character-Level LSTM Text Generator

Train a simple character-level LSTM in TensorFlow/Keras on any text file, then generate new text from a prompt.

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Put your dataset in `data/input.txt` (plain text). A tiny sample is included in `data/sample.txt`.

## Train

```bash
python train.py --data data/sample.txt --epochs 20 --seq-len 120 --batch-size 64
```

Artifacts are written to `artifacts/`:
- `artifacts/vocab.json`
- `artifacts/model.keras`

## Generate

```bash
python generate.py --prompt "Once upon a time" --length 500 --temperature 0.8
```

You can point to a different artifact directory:

```bash
python generate.py --artifacts artifacts --prompt "Hello" --length 400
```
