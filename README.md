# 🎵 Music Generation with LSTM

This project trains an LSTM neural network to generate new music sequences using MIDI data.

## Steps to Run
1. Install requirements:
   pip install -r requirements.txt

2. Preprocess data:
   python -m src.preprocess --seq_len 64 --min_files 1

3. Train the model:
   python -m src.train --epochs 5 --batch_size 32

4. Generate new music:
   python -m src.generate --length 200 --temperature 1.0 --outfile outputs/test.mid

5. Play the output:
   Open `outputs/test.mid` in VLC, MuseScore, or any MIDI player.
