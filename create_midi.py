from music21 import stream, note, instrument

# Create a simple C major scale
s = stream.Stream()
s.append(instrument.Piano())

notes = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
for n in notes:
    s.append(note.Note(n, quarterLength=0.5))

# Save into data/raw
s.write("midi", fp="data/raw/test_scale.mid")

print("✅ Created test_scale.mid in data/raw/")
