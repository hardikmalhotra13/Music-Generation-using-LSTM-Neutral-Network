from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_model(vocab_size, seq_len, embed_dim=128, lstm_units=256,
                num_layers=3, dropout=0.3, learning_rate=1e-3):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=seq_len))
    for i in range(num_layers - 1):
        model.add(LSTM(lstm_units, return_sequences=True))
        model.add(Dropout(dropout))
    model.add(LSTM(lstm_units))
    model.add(Dropout(dropout))
    model.add(Dense(vocab_size, activation="softmax"))
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=Adam(learning_rate=learning_rate),
                  metrics=["accuracy"])
    return model
