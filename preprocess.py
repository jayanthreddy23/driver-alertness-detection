import librosa
import numpy as np
import pandas as pd

def process_audio(path):
    y, sr = librosa.load(path, sr=16000)
    spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    spec_db = librosa.power_to_db(spec)
    spec_db = np.resize(spec_db, (64, 128))
    spec_db = spec_db[..., np.newaxis]
    return spec_db


def process_accel(path):
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except:
        df = pd.read_csv(path, engine="python")

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()

    if df.shape[1] < 3:
        raise ValueError("Accelerometer CSV format incorrect")

    data = df.iloc[:, :3].values

    if len(data) > 300:
        data = data[:300]
    else:
        pad = np.zeros((300 - len(data), 3))
        data = np.vstack((data, pad))

    return data