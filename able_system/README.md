# 👐 Able – Sign Language Communication System

Able is a web-based platform that bridges communication between hearing and deaf/hard-of-hearing individuals using **speech-to-sign** and **sign-to-speech** translation.  
It uses **MediaPipe** for hand tracking, **Whisper** for speech recognition, and **gTTS** for text-to-speech.

---

## 🔧 System Requirements

- Python 3.8 or higher (3.10–3.11 recommended)
- A working webcam
- Internet connection (first run only – downloads models and packages)
- Modern web browser (Chrome, Edge, Firefox)

---

## 🚀 Quick Start (First Time Setup)

1. **Make sure you have an active internet connection** – the first run will download MediaPipe models and Whisper AI (~1 GB).
2. **Run the launcher** (Windows):
   - Double-click `run.bat`  
   - Or open a terminal and run:
     ```bash
     python app.py