from collections import deque
import math
import time
import json
import os

import cv2
import numpy as np

# ----------------------------------------------------------------------
# MediaPipe initialization with logging
# ----------------------------------------------------------------------
try:
    import mediapipe as mp

    if not hasattr(mp, "solutions"):
        raise ImportError("mediapipe.solutions is missing in this Python environment")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    MEDIAPIPE_READY = True
    MEDIAPIPE_ERROR = None
    print("✅ MediaPipe initialized successfully.")
except Exception as exc:
    mp = None
    mp_hands = None
    mp_drawing = None
    mp_styles = None
    hands = None
    MEDIAPIPE_READY = False
    MEDIAPIPE_ERROR = str(exc)
    print(f"❌ MediaPipe failed to load: {MEDIAPIPE_ERROR}")

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
HISTORY_SIZE = 3
MIN_STABLE_COUNT = 1
STABLE_SECONDS = 0.1
CUSTOM_MATCH_THRESHOLD = 0.42
RETRIGGER_SECONDS = 1.0
NO_HAND_WORD_SECONDS = 0.8

_history = deque(maxlen=HISTORY_SIZE)
_candidate = None
_candidate_since = 0.0
_last_triggered = None
_last_triggered_at = 0.0
letter_buffer = []
sentence = []
_last_hand_seen_at = 0.0
_last_letter = None
_last_letter_at = 0.0

# Frame counter for throttling console output
_frame_counter = 0

# ----------------------------------------------------------------------
# Default patterns (A, B, C, ...) loaded from patterns.json
# ----------------------------------------------------------------------
DEFAULT_PATTERNS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "patterns.json")
_default_patterns = None

def load_default_patterns():
    """Load default letter patterns from patterns.json."""
    global _default_patterns
    if _default_patterns is not None:
        return _default_patterns
    if not os.path.exists(DEFAULT_PATTERNS_PATH):
        print("⚠️ No patterns.json found, default ASL recognition will be limited.")
        _default_patterns = []
        return _default_patterns
    try:
        with open(DEFAULT_PATTERNS_PATH, "r") as f:
            data = json.load(f)
        patterns = []
        for item in data:
            if "label" in item and "vector" in item and len(item["vector"]) == 63:
                patterns.append({
                    "id": item.get("id"),
                    "label": item["label"],
                    "vector": item["vector"]
                })
        _default_patterns = patterns
        print(f"✅ Loaded {len(patterns)} default sign patterns.")
        return _default_patterns
    except Exception as e:
        print(f"⚠️ Failed to load default patterns: {e}")
        _default_patterns = []
        return _default_patterns

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _empty_result():
    return {
        "detected": False,
        "handedness": None,
        "gesture": None,
        "confidence": 0.0,
        "stable": False,
        "should_speak": False,
        "landmark_vector_original": None,
        "landmark_vector_mirrored": None,
        "landmarks": None,
        "letter_buffer": list(letter_buffer),
        "sentence": list(sentence),
        "sentence_text": " ".join(sentence),
        "word_completed": None,
        "annotated_frame": None,
        "detector_ready": MEDIAPIPE_READY,
        "detector_error": MEDIAPIPE_ERROR,
    }


def _landmark_points(hand_landmarks):
    if hasattr(hand_landmarks, "landmark"):
        return hand_landmarks.landmark
    return hand_landmarks


def landmark_vector(hand_landmarks):   # original vector (no mirroring)
    points = _landmark_points(hand_landmarks)
    wrist = points[0]
    middle_mcp = points[9]
    scale = math.sqrt(
        (middle_mcp.x - wrist.x) ** 2
        + (middle_mcp.y - wrist.y) ** 2
        + (middle_mcp.z - wrist.z) ** 2
    )
    if scale < 1e-6:
        scale = 1.0

    vector = []
    for point in points:
        vector.extend(
            [
                (point.x - wrist.x) / scale,
                (point.y - wrist.y) / scale,
                (point.z - wrist.z) / scale,
            ]
        )
    return vector


def mirror_vector(vector):
    """Mirror a landmark vector (flip all X components)."""
    mirrored = vector[:]  # copy
    for i in range(0, len(mirrored), 3):
        mirrored[i] = -mirrored[i]
    return mirrored


def get_raw_landmarks(hand_landmarks, frame_width, frame_height):
    """Return list of {x, y, z} with pixel coordinates (x, y) scaled to frame size."""
    points = _landmark_points(hand_landmarks)
    landmarks = []
    for lm in points:
        landmarks.append({
            "x": lm.x * frame_width,
            "y": lm.y * frame_height,
            "z": lm.z
        })
    return landmarks


def vector_distance(left, right):
    if not left or not right or len(left) != len(right):
        return float("inf")
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)) / len(left))


def match_saved_pattern(vector, patterns):
    best = None
    for pattern in patterns or []:
        distance = vector_distance(vector, pattern.get("vector"))
        if best is None or distance < best["distance"]:
            best = {
                "id": pattern.get("id"),
                "label": pattern.get("label"),
                "distance": distance,
            }

    if best and best["distance"] <= CUSTOM_MATCH_THRESHOLD:
        confidence = max(0.0, min(1.0, 1.0 - (best["distance"] / CUSTOM_MATCH_THRESHOLD)))
        return best["label"], confidence, best
    return None, 0.0, best


def reset_sentence_state():
    global letter_buffer, sentence, _last_letter, _last_letter_at, _last_hand_seen_at
    letter_buffer = []
    sentence = []
    _last_letter = None
    _last_letter_at = 0.0
    _last_hand_seen_at = 0.0


def _finish_word():
    global letter_buffer
    if not letter_buffer:
        return None
    word = "".join(letter_buffer).lower()
    sentence.append(word)
    letter_buffer = []
    return word


def _update_word_builder(gesture, detected, confidence=1.0, confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD):
    global _last_hand_seen_at, _last_letter, _last_letter_at

    now = time.monotonic()
    completed_word = None

    if detected:
        _last_hand_seen_at = now

    if gesture in ("space", "fist"):
        completed_word = _finish_word()
        _last_letter = None
        return completed_word

    if gesture and len(gesture) == 1 and gesture.isalpha():
        if confidence >= confidence_threshold:
            letter = gesture.lower()
            if letter != _last_letter or now - _last_letter_at > 0.4:
                letter_buffer.append(letter)
                _last_letter = letter
                _last_letter_at = now
        return None

    if not detected and letter_buffer and now - _last_hand_seen_at >= NO_HAND_WORD_SECONDS:
        completed_word = _finish_word()
        _last_letter = None

    return completed_word


def _smooth(gesture):
    global _candidate, _candidate_since, _last_triggered, _last_triggered_at

    now = time.monotonic()
    _history.append(gesture)

    if not gesture:
        _candidate = None
        _candidate_since = 0.0
        return False, None, False

    if gesture != _candidate:
        _candidate = gesture
        _candidate_since = now

    stable = True
    should_speak = stable and (
        gesture != _last_triggered or now - _last_triggered_at >= RETRIGGER_SECONDS
    )

    if should_speak:
        _last_triggered = gesture
        _last_triggered_at = now

    return stable, gesture, should_speak


# ----------------------------------------------------------------------
# Main detection function with handedness and mirroring
# ----------------------------------------------------------------------
def detect_sign_from_frame(rgb_frame, patterns=None, confidence_threshold=None):
    global hands, MEDIAPIPE_READY, _frame_counter
    _frame_counter += 1

    thr = confidence_threshold if confidence_threshold is not None else DEFAULT_CONFIDENCE_THRESHOLD

    if not MEDIAPIPE_READY or hands is None:
        result = _empty_result()
        result["word_completed"] = _update_word_builder(None, False, confidence_threshold=thr)
        result["letter_buffer"] = list(letter_buffer)
        result["sentence"] = list(sentence)
        result["sentence_text"] = " ".join(sentence)
        return result

    if rgb_frame is None:
        result = _empty_result()
        result["word_completed"] = _update_word_builder(None, False, confidence_threshold=thr)
        result["letter_buffer"] = list(letter_buffer)
        result["sentence"] = list(sentence)
        result["sentence_text"] = " ".join(sentence)
        return result

    if not rgb_frame.flags['C_CONTIGUOUS']:
        rgb_frame = np.ascontiguousarray(rgb_frame)
    rgb_frame.flags.writeable = True

    try:
        results = hands.process(rgb_frame)
    except Exception as e:
        print(f"❌ MediaPipe processing error: {e}")
        result = _empty_result()
        result["word_completed"] = _update_word_builder(None, False, confidence_threshold=thr)
        return result

    if not results.multi_hand_landmarks:
        stable, stable_gesture, should_speak = _smooth(None)
        completed_word = _update_word_builder(None, False, confidence_threshold=thr)
        result = _empty_result()
        result["gesture"] = stable_gesture
        result["stable"] = stable
        result["should_speak"] = should_speak
        result["word_completed"] = completed_word
        result["letter_buffer"] = list(letter_buffer)
        result["sentence"] = list(sentence)
        result["sentence_text"] = " ".join(sentence)
        return result

    # Hand detected
    hand_landmarks = results.multi_hand_landmarks[0]
    handedness = results.multi_handedness[0].classification[0].label  # "Left" or "Right"
    print(f"✅ [Hand detected] {handedness} hand, frame #{_frame_counter} | {len(hand_landmarks.landmark)} landmarks")

    # Original vector
    vector_original = landmark_vector(hand_landmarks)
    # Vector used for matching (mirrored if right hand)
    vector_for_matching = mirror_vector(vector_original) if handedness == "Right" else vector_original

    # Get raw landmarks for drawing
    h, w = rgb_frame.shape[:2]
    raw_landmarks = get_raw_landmarks(hand_landmarks, w, h)

    # Merge user patterns with default patterns
    if patterns is None:
        patterns = []
    default_patterns = load_default_patterns()
    all_patterns = patterns.copy()
    user_labels = {p["label"] for p in patterns}
    for dp in default_patterns:
        if dp["label"] not in user_labels:
            all_patterns.append(dp)

    matched_label, custom_confidence, match = match_saved_pattern(vector_for_matching, all_patterns)

    gesture = matched_label
    confidence = custom_confidence if matched_label else 0.0

    if gesture is None:
        print(f"  ↳ No matching gesture (confidence {confidence:.2f})")
        stable, stable_gesture, should_speak = _smooth(None)
        completed_word = _update_word_builder(None, True, confidence_threshold=thr)
        result = _empty_result()
        result["detected"] = True
        result["handedness"] = handedness
        result["landmark_vector_original"] = vector_original      # for saving
        result["landmark_vector_mirrored"] = vector_for_matching  # for matching
        result["gesture"] = None
        result["landmarks"] = raw_landmarks
        result["stable"] = False
        result["should_speak"] = False
        result["word_completed"] = completed_word
        result["letter_buffer"] = list(letter_buffer)
        result["sentence"] = list(sentence)
        result["sentence_text"] = " ".join(sentence)
        return result

    print(f"  ↳ Matched gesture='{gesture}' confidence={confidence:.2f} (threshold={thr})")
    stable, stable_gesture, should_speak = _smooth(gesture)
    completed_word = _update_word_builder(gesture if stable else None, True, confidence, confidence_threshold=thr)

    return {
        "detected": True,
        "handedness": handedness,
        "gesture": stable_gesture or gesture,
        "raw_gesture": gesture,
        "confidence": confidence,
        "stable": stable,
        "should_speak": should_speak,
        "landmark_vector_original": vector_original,
        "landmark_vector_mirrored": vector_for_matching,
        "landmarks": raw_landmarks,
        "letter_buffer": list(letter_buffer),
        "sentence": list(sentence),
        "sentence_text": " ".join(sentence),
        "word_completed": completed_word,
        "match": match,
        "annotated_frame": None,
        "detector_ready": True,
        "detector_error": None,
    }


def detect_continuous_signs(frame_buffer, patterns=None):
    for rgb_frame in reversed(frame_buffer):
        result = detect_sign_from_frame(rgb_frame, patterns=patterns)
        if result["detected"]:
            return result["gesture"]
    return None