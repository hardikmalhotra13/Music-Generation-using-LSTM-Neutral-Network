import os, json, argparse, numpy as np
from music21 import stream, note, chord, instrument
from tensorflow.keras.models import load_model
from .config import DATA_PROCESSED, MODELS_DIR, OUTPUTS_DIR
from .utils import set_seed, temperature_sample

def detokenize_to_midi(tokens, outfile, quarter_length=0.5):
    s = stream.Stream()
    s.append(instrument.Piano())
    for tok in tokens:
        if '.' in tok:
            c = chord.Chord([int(p) for p in tok.split('.')])
            c.quarterLength = quarter_length
            s.append(c)
        else:
            n = note.Note(int(tok))
            n.quarterLength = quarter_length
            s.append(n)
    s.write('midi', fp=outfile)

def main(length, temperature, seed_index, outfile):
    set_seed(42)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(os.path.join(DATA_PROCESSED, "vocab.json")) as f:
        vocab = json.load(f)
    idx_to_token = {int(k): v for k, v in vocab["idx_to_token"].items()}
    X = np.load(os.path.join(DATA_PROCESSED, "X.npy"))
    seed = X[seed_index].tolist() if 0 <= seed_index < len(X) else X[np.random.randint(0,len(X))].tolist()
    model_path = os.path.join(MODELS_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "final_model.keras")
    model = load_model(model_path)
    generated, current_seq = [], seed.copy()
    for _ in range(length):
        preds = model.predict(np.array([current_seq], dtype=np.int32), verbose=0)[0]
        idx = temperature_sample(preds, temperature)
        generated.append(idx_to_token[idx])
        current_seq = current_seq[1:] + [idx]
    detokenize_to_midi(generated, outfile)
    print(f"[OK] Generated {outfile}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed_index", type=int, default=0)
    parser.add_argument("--outfile", type=str, default=os.path.join(OUTPUTS_DIR, "generated.mid"))
    args = parser.parse_args()
    main(args.length, args.temperature, args.seed_index, args.outfile)
