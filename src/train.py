import os, json, argparse, numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from .config import DATA_PROCESSED, MODELS_DIR, SEQ_LEN, EMBED_DIM, LSTM_UNITS, NUM_LSTM_LAYERS, DROPOUT, LEARNING_RATE, VAL_SPLIT
from .model import build_model
from .utils import set_seed

def main(epochs: int, batch_size: int):
    set_seed(42)
    os.makedirs(MODELS_DIR, exist_ok=True)
    X = np.load(os.path.join(DATA_PROCESSED, "X.npy"))
    y = np.load(os.path.join(DATA_PROCESSED, "y.npy"))
    with open(os.path.join(DATA_PROCESSED, "vocab.json")) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["token_to_idx"])
    model = build_model(vocab_size, X.shape[1], EMBED_DIM, LSTM_UNITS,
                        NUM_LSTM_LAYERS, DROPOUT, LEARNING_RATE)
    ckpt_path = os.path.join(MODELS_DIR, "best_model.keras")
    callbacks = [
        EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
        ReduceLROnPlateau(patience=2, factor=0.5, monitor="val_loss"),
        ModelCheckpoint(ckpt_path, save_best_only=True, monitor="val_loss")
    ]
    history = model.fit(X, y, validation_split=VAL_SPLIT,
                        epochs=epochs, batch_size=batch_size,
                        callbacks=callbacks, verbose=1)
    model.save(os.path.join(MODELS_DIR, "final_model.keras"))
    print("[OK] Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args.epochs, args.batch_size)
