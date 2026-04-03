import sys
import numpy as np
import os
from tensorflow.keras.models import load_model
from preprocess import process_audio, process_accel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = load_model(os.path.join(BASE_DIR, "models", "best_model.h5"))

audio_file = sys.argv[1]
accel_file = sys.argv[2]

audio = process_audio(audio_file)
audio = np.expand_dims(audio, axis=0)

accel = process_accel(accel_file)
accel = np.expand_dims(accel, axis=0)

prediction = model.predict([audio, accel])[0]
classes = ["ALERT", "SLIGHT DROWSY", "HIGH RISK"]

pred_class = np.argmax(prediction)

print("State:", classes[pred_class])
print("Confidence:", round(prediction[pred_class]*100, 2), "%")