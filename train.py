import numpy as np
import pandas as pd
from preprocess import process_audio, process_accel
from model import build_model
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

labels_path = os.path.join(BASE_DIR, "labels.csv")
audio_folder = os.path.join(BASE_DIR, "data", "raw", "audio")
accel_folder = os.path.join(BASE_DIR, "data", "raw", "accel")

labels_df = pd.read_csv(labels_path)

audio_data = []
accel_data = []
labels = []

for _, row in labels_df.iterrows():
    file_id = row['id']
    label = row['label']

    audio_path = os.path.join(audio_folder, f"{file_id}.wav")
    accel_path = os.path.join(accel_folder, f"{file_id}.csv")

    if os.path.exists(audio_path) and os.path.exists(accel_path):
        audio = process_audio(audio_path)
        accel = process_accel(accel_path)
        audio_data.append(audio)
        accel_data.append(accel)
        labels.append(label)
    else:
        print("Missing file:", file_id)

audio_data = np.array(audio_data)
accel_data = np.array(accel_data)
labels = np.array(labels)

print("Audio shape:", audio_data.shape)
print("Accel shape:", accel_data.shape)

model = build_model()

model.fit(
    [audio_data, accel_data],
    labels,
    epochs=20,
    batch_size=8,
    validation_split=0.2
)

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
model.save(os.path.join(BASE_DIR, "models", "best_model.h5"))

print("Model saved successfully!")