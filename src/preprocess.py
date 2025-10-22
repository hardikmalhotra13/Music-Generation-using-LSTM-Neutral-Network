import os, argparse, json
from collections import Counter
import numpy as np
from music21 import converter, instrument, note, chord
from .config import DATA_RAW, DATA_PROCESSED, SEQ_LEN
from .utils import set_seed

def extract_tokens_from_midi(path):
    try:
        midi = converter.parse(path)
        parts = instrument.partitionByInstrument(midi)
        elements = parts.parts[0].recurse() if parts else midi.flat.notes
        tokens = []
        for elem in elements:
            if isinstance(elem, note.Note):
                tokens.append(str(elem.pitch.midi))
            elif isinstance(elem, chord.Chord):
                tokens.append('.'.join(sorted(str(p.midi) for p in elem.pitches)))
        return tokens
    except Exception as e:
        print(f"[WARN] Failed to parse {path}: {e}")
        return []

def build_sequences(tokens, seq_len):
    X, y = [], []
    for i in range(len(tokens) - seq_len):
        X.append(tokens[i:i+seq_len])
        y.append(tokens[i+seq_len])
    return X, y

def main(seq_len: int, min_files: int):
    set_seed(42)
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    midi_files = [os.path.join(DATA_RAW, f) for f in os.listdir(DATA_RAW) if f.endswith(".mid")]
    if len(midi_files) < min_files:
        print(f"[ERROR] Need at least {min_files} MIDI files, found {len(midi_files)}")
        return
    all_tokens = []
    for f in midi_files:
        all_tokens.extend(extract_tokens_from_midi(f))
    token_counts = Counter(all_tokens)
    vocab = sorted(token_counts.keys())
    token_to_idx = {t: i for i, t in enumerate(vocab)}
    idx_to_token = {i: t for t, i in token_to_idx.items()}
    seq_in, seq_out = build_sequences(all_tokens, seq_len)
    X = np.array([[token_to_idx[t] for t in seq] for seq in seq_in], dtype=np.int32)
    y = np.array([token_to_idx[t] for t in seq_out], dtype=np.int32)
    np.save(os.path.join(DATA_PROCESSED, "X.npy"), X)
    np.save(os.path.join(DATA_PROCESSED, "y.npy"), y)
    with open(os.path.join(DATA_PROCESSED, "vocab.json"), "w") as f:
        json.dump({"token_to_idx": token_to_idx, "idx_to_token": idx_to_token}, f)
    print(f"[OK] Preprocessed {len(all_tokens)} tokens. Vocab size={len(vocab)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=SEQ_LEN)
    parser.add_argument("--min_files", type=int, default=1)
    args = parser.parse_args()
    main(args.seq_len, args.min_files)
