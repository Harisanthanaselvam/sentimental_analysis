# Realtime Multimodal Emotion Recognition  

This project is a **real-time emotion recognition system** that combines **facial expression analysis** and **speech emotion recognition** to predict the dominant human emotion. It leverages **computer vision, deep learning, and audio signal processing** for robust emotion detection.  

---

## Features  
- **Facial Emotion Recognition** using DeepFace (OpenCV + Deep Learning).  
- **Speech Emotion Recognition** using MFCC features + a pretrained neural network.  
- **Multimodal Fusion** → Combines both speech and facial cues to produce a final emotion.  
- Works **in real-time** with live webcam and microphone input.  

---

## Project Structure  
    Realtime-Emotion-Recognition/
    │── data    # This file contains the data for the speech model
    │── models/
    │ └── speech_emotion_model.h5 # Pretrained speech model
    │── notebooks # This folder contains the files used for training the speech model 
    │── fused_emotion_recognition.py # Main code (fusion system)
    │── requirements.txt # Dependencies
    │── README.md # Documentation


---

## Installation  

1. **Clone the repository**  
```bash
git clone https://github.com/BlessonJoel04/Realtime-Emotion-Recognition.git
cd Realtime-Emotion-Recognition
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
````

3. **Run the system**
```bash
python fused_emotion_recognition.py