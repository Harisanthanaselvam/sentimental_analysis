import pyaudio
import numpy as np
import librosa
import tensorflow as tf
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# Load model
model = load_model("D://SPEECH_EMOTION_RECOGNITION//models//speech_emotion_model.h5")

# Labels
emotion_labels = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
le = LabelEncoder()
le.fit(emotion_labels)

# MFCC extraction
def extract_mfcc(audio, original_sr=22050, target_sr=48000):
    resampled_audio = librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)
    mfccs = librosa.feature.mfcc(y=resampled_audio, sr=target_sr, n_mfcc=40)
    mfccs_mean = np.mean(mfccs.T, axis=0)
    return mfccs_mean

# Prediction loop
def predict_emotion():
    RATE = 22050
    CHUNK = RATE * 4  # 4 seconds
    FORMAT = pyaudio.paInt16
    CHANNELS = 1

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK)

    print("🎙️ Listening... Speak after the beep. Ctrl+C to stop.")
    try:
        while True:
            print("Listening for 4 seconds...")
            data = stream.read(CHUNK)
            audio_data = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            audio_data = audio_data / np.max(np.abs(audio_data))

            # Skip silent input
            if np.mean(np.abs(audio_data)) < 0.01:
                print("Silence detected. Skipping...\n")
                continue

            mfcc = extract_mfcc(audio_data)
            mfcc = np.expand_dims(mfcc, axis=0)
            prediction = model.predict(mfcc)
            predicted_label = le.inverse_transform([np.argmax(prediction)])[0]

            print(f"🧠 Predicted Emotion: {predicted_label}\n")

    except KeyboardInterrupt:
        print("Stopped.")
    stream.stop_stream()
    stream.close()
    p.terminate()

predict_emotion()
