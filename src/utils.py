import numpy as np
import random

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

def temperature_sample(probabilities, temperature: float = 1.0):
    probs = np.asarray(probabilities).astype("float64")
    if temperature <= 0:
        return int(np.argmax(probs))
    eps = 1e-9
    logits = np.log(probs + eps) / temperature
    exp = np.exp(logits - np.max(logits))
    probs = exp / np.sum(exp)
    return int(np.random.choice(len(probs), p=probs))
