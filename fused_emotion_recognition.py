import cv2
import numpy as np
import pyaudio
import librosa
import tensorflow as tf
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder
from deepface import DeepFace
import threading
import time

speech_model = load_model("models/speech_emotion_model.h5")

emotion_labels = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
le = LabelEncoder()
le.fit(emotion_labels)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

speech_emotion = "..."

def extract_mfcc(audio, sr=22050):
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfccs_mean = np.mean(mfccs.T, axis=0)
    return mfccs_mean

def predict_speech_emotion():
    global speech_emotion
    RATE = 22050
    CHUNK = 88200  # 4 seconds
    FORMAT = pyaudio.paInt16
    CHANNELS = 1

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK)

    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_data = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        audio_data = audio_data / np.max(np.abs(audio_data))
        mfcc = extract_mfcc(audio_data, sr=RATE)
        mfcc = np.expand_dims(mfcc, axis=0)
        prediction = speech_model.predict(mfcc)
        predicted_label = le.inverse_transform([np.argmax(prediction)])[0]
        speech_emotion = predicted_label

    stream.stop_stream()
    stream.close()
    p.terminate()

threading.Thread(target=predict_speech_emotion, daemon=True).start()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)

    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    face_emotion = "No Face"
    for (x, y, w, h) in faces:
        face_roi = rgb_frame[y:y + h, x:x + w]
        try:
            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
            face_emotion = result[0]['dominant_emotion']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, face_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        except Exception as e:
            face_emotion = "Detection Error"

    cv2.putText(frame, f"Speech Emotion: {speech_emotion}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Facial Emotion: {face_emotion}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    if face_emotion not in ["No Face", "Detection Error"]:
        final_emotion = face_emotion
    else:
        final_emotion = speech_emotion

    cv2.putText(frame, f"Final Emotion: {final_emotion}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)


    cv2.imshow('Fused Emotion Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
