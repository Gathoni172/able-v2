import whisper
import os
import numpy as np

_model = None

def get_model():
    global _model
    if _model is None:
        print("📥 Loading Whisper speech recognition model...")
        try:
            _model = whisper.load_model("base")
            print("✅ Whisper model loaded!")
        except Exception as e:
            print(f"⚠️ Error loading Whisper model: {e}")
            print("   Using fallback mode...")
            _model = None
    return _model

def transcribe_audio(audio_file_path):
    try:
        model = get_model()
        if model is None:
            return "Speech recognition model not available. Please check installation."
        
        result = model.transcribe(audio_file_path)
        text = result["text"].strip()
        if not text:
            return "I couldn't understand the speech. Please try again."
        return text
    except Exception as e:
        print(f"Speech-to-text error: {e}")
        return "Sorry, there was an error processing the speech."