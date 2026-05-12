import base64
import os
import re


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIGN_PATH = os.path.join(BASE_DIR, "data", "signs")
os.makedirs(SIGN_PATH, exist_ok=True)

WORD_MAPPING = {
    "hi": "hello",
    "hey": "hello",
    "thanks": "thank",
    "thankyou": "thank",
    "ok": "okay",
    "alright": "okay",
}


def _image_data(path):
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _find_png(name):
    if not name:
        return None

    filename = f"{name.lower()}.png"
    path = os.path.join(SIGN_PATH, filename)

    if os.path.exists(path):
        return path

    return None


def _tokenize_words(text):
    return re.findall(r"[a-zA-Z0-9]+", str(text).lower())


def _letter_items(word, word_index, start_order):
    items = []
    for letter_index, character in enumerate(str(word)):
        image_path = _find_png(character)
        if not image_path:
            print(f"[WARNING] Missing sign for: {character}")
        items.append(
            {
                "type": "letter",
                "word": word,
                "text": character.upper(),
                "image": _image_data(image_path) if image_path else None,
                "word_index": word_index,
                "letter_index": letter_index,
                "display_order": start_order + letter_index,
            }
        )
    return items


def text_to_sign_images(text):
    """
    Convert text to sign language images.
    For each word, it either:
    1. Shows a single word image if available
    2. Shows individual letters in sequence
    """
    sequence = []
    tokens = _tokenize_words(text)

    for word_index, token in enumerate(tokens):
        mapped_word = WORD_MAPPING.get(token, token)
        image_path = _find_png(mapped_word)

        if image_path:
            # Word exists as a single sign
            sequence.append(
                {
                    "type": "word",
                    "word": token,
                    "text": token,
                    "image": _image_data(image_path),
                    "word_index": word_index,
                    "letter_index": None,
                    "display_order": len(sequence),
                }
            )
        else:
            # Word doesn't exist - spell it out letter by letter
            print(f"[INFO] Spelling out: {token}")
            sequence.extend(_letter_items(token, word_index, len(sequence)))

    return sequence


def get_available_signs():
    if not os.path.exists(SIGN_PATH):
        return []

    signs = []
    for filename in os.listdir(SIGN_PATH):
        if filename.lower().endswith(".png"):
            signs.append(os.path.splitext(filename)[0])
    return sorted(signs)