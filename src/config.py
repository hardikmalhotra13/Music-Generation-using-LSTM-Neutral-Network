import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

SEQ_LEN = 64
EMBED_DIM = 128
LSTM_UNITS = 256
NUM_LSTM_LAYERS = 3
DROPOUT = 0.3
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.1
