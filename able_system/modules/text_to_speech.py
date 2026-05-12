import os
import re
import shutil
import time

from gtts import gTTS


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_AUDIO_DIR = os.path.join(BASE_DIR, "data", "audio")


def _safe_audio_name(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stem = "_".join(words[:6]) or "speech"
    return f"{stem}_{int(time.time() * 1000)}.mp3"


def text_to_speech(text, lang="en", output_dir=None):
    clean_text = " ".join(str(text).split())
    if not clean_text:
        return None

    target_dir = output_dir or DEFAULT_AUDIO_DIR
    os.makedirs(target_dir, exist_ok=True)

    audio_path = os.path.join(target_dir, _safe_audio_name(clean_text))
    tts = gTTS(text=clean_text, lang=lang, slow=False)
    tts.save(audio_path)

    latest_path = os.path.join(target_dir, "output_audio.mp3")
    if os.path.abspath(audio_path) != os.path.abspath(latest_path):
        shutil.copyfile(audio_path, latest_path)

    return audio_path


def text_to_speech_swahili(text):
    return text_to_speech(text, lang="sw")