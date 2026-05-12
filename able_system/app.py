import base64
import json
import os
import tempfile
import time
from datetime import datetime
from functools import wraps

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from werkzeug.security import check_password_hash, generate_password_hash

from modules.sign_detection import detect_sign_from_frame, reset_sentence_state
from modules.text_to_sign import text_to_sign_images
from modules.text_to_speech import text_to_speech
from speech_to_text import transcribe_audio


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
DATA_DIR = os.path.join(BASE_DIR, "data")
AUDIO_DIR = os.path.join(DATA_DIR, "audio")
SIGN_DIR = os.path.join(DATA_DIR, "signs")
DB_PATH = os.path.join(BASE_DIR, "able.db")

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(SIGN_DIR, exist_ok=True)
os.makedirs(TEMPLATE_DIR, exist_ok=True)

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=BASE_DIR,
    static_url_path="",
)
app.config["SECRET_KEY"] = os.environ.get("ABLE_SECRET_KEY", "able-secret-key-change-this")
db_path_normalized = DB_PATH.replace('\\', '/')
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_path_normalized}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    signs = db.relationship("PersonalSign", backref="user", cascade="all, delete-orphan")


class PersonalSign(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), nullable=False)
    label = db.Column(db.String(100), nullable=False)
    landmark_vector = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


def init_db():
    with app.app_context():
        db.create_all()
        print("✅ Database initialized at:", DB_PATH)


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    return db.session.get(User, user_id)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/") or request.is_json:
                return jsonify({"success": False, "error": "Login required"}), 401
            return redirect("/login")
        return view(*args, **kwargs)
    return wrapped


def page_shell(title, body, error=""):
    nav_html = """
    <nav class="top-nav">
        <a href="/">Home</a>
        <a href="/interpreter">Interpreter</a>
        <a href="/add-sign">Add Sign</a>
        <a href="/logout">Logout</a>
    </nav>
    """
    
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title}</title>
        <link rel="stylesheet" href="/style.css">
        <style>
            .top-nav {{ display:flex; gap:18px; align-items:center; padding:18px 24px; border-bottom:1px solid rgba(201,134,161,.22); }}
            .top-nav a {{ color:#F0C2D5; text-decoration:none; font-weight:700; }}
            .page-box {{ width:min(520px, 92vw); margin:80px auto; background:rgba(0,0,0,.35); border:1px solid rgba(201,134,161,.25); border-radius:24px; padding:28px; }}
            .page-box input {{ width:100%; padding:13px; margin:8px 0; border-radius:12px; border:1px solid rgba(201,134,161,.35); background:#0A0615; color:#F2ECFF; }}
            .page-box button, .page-box a.button {{ display:block; text-align:center; width:100%; margin-top:12px; padding:13px; border-radius:14px; border:0; background:#C986A1; color:#120B1E; font-weight:700; text-decoration:none; }}
            .error {{ color:#F0C2D5; min-height:24px; }}
        </style>
    </head>
    <body>
        {nav_html if session.get("user_id") else ""}
        <main class="page-box">
            {body}
            <div class="error">{error}</div>
        </main>
    </body>
    </html>
    """


def decode_data_url(data_url):
    if not data_url:
        raise ValueError("No data supplied")
    header = ""
    encoded = data_url
    if "," in data_url:
        header, encoded = data_url.split(",", 1)
    return base64.b64decode(encoded), header


def audio_suffix(data_url_header):
    if "webm" in data_url_header:
        return ".webm"
    if "ogg" in data_url_header:
        return ".ogg"
    if "mp4" in data_url_header or "m4a" in data_url_header:
        return ".m4a"
    return ".wav"


def decode_frame_from_request():
    image_data = (request.get_json(silent=True) or {}).get("image", "")
    image_bytes, _ = decode_data_url(image_data)
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image data")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def vector_from_json(value):
    try:
        vector = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(vector, list) or len(vector) != 63:
        return None
    return [float(item) for item in vector]


def user_patterns(user_id):
    signs = PersonalSign.query.filter_by(user_id=user_id).order_by(PersonalSign.timestamp.desc()).all()
    patterns = []
    for sign in signs:
        vector = vector_from_json(sign.landmark_vector)
        if vector:
            patterns.append({"id": sign.id, "label": sign.label, "vector": vector})
    return patterns


def save_sign(user_id, label, vector):
    new_sign = PersonalSign(
        user_id=user_id,
        label=label.lower(),
        landmark_vector=json.dumps([float(v) for v in vector]),
        timestamp=datetime.utcnow()
    )
    db.session.add(new_sign)
    db.session.commit()
    return new_sign


@app.route("/")
def home():
    if not session.get("user_id"):
        return redirect("/login")
    return page_shell(
        "Able",
        """
        <h1>Able</h1>
        <p>Speech-to-sign and sign-to-speech interpreter.</p>
        <a class="button" href="/interpreter">Open Interpreter</a>
        <a class="button" href="/add-sign">Add Sign</a>
        """
    )


@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = ""
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        if len(username) < 3:
            error = "Username must be at least 3 characters"
        elif len(password) < 4:
            error = "Password must be at least 4 characters"
        elif User.query.filter_by(username=username).first():
            error = "Username already exists"
        else:
            user = User(username=username, password_hash=generate_password_hash(password))
            try:
                db.session.add(user)
                db.session.commit()
                session["user_id"] = user.id
                return redirect("/interpreter")
            except IntegrityError:
                db.session.rollback()
                error = "Username already exists"
            except SQLAlchemyError as e:
                db.session.rollback()
                print(f"Signup error: {e}")
                error = "Registration failed"
    return page_shell("Sign Up", """
        <h1>Create Account</h1>
        <form method="post">
            <input name="username" placeholder="Username" autocomplete="username" required>
            <input name="password" type="password" placeholder="Password" autocomplete="new-password" required>
            <button type="submit">Sign Up</button>
        </form>
        <a class="button" href="/login">Login</a>
    """, error)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            session["user_id"] = user.id
            return redirect("/interpreter")
        error = "Invalid username or password"
    return page_shell("Login", """
        <h1>Login</h1>
        <form method="post">
            <input name="username" placeholder="Username" autocomplete="username" required>
            <input name="password" type="password" placeholder="Password" autocomplete="current-password" required>
            <button type="submit">Login</button>
        </form>
        <a class="button" href="/signup">Create Account</a>
    """, error)


# ----- JSON endpoints for frontend authentication -----
@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json()
    username = data.get("username", "").strip().lower()
    password = data.get("password", "")
    user = User.query.filter_by(username=username).first()
    if user and check_password_hash(user.password_hash, password):
        session["user_id"] = user.id
        return jsonify({"success": True, "user": {"id": user.id, "username": user.username}})
    return jsonify({"success": False, "error": "Invalid credentials"}), 401

@app.route("/api/signup", methods=["POST"])
def api_signup():
    data = request.get_json()
    username = data.get("username", "").strip().lower()
    password = data.get("password", "")
    if len(username) < 3:
        return jsonify({"success": False, "error": "Username too short"}), 400
    if len(password) < 4:
        return jsonify({"success": False, "error": "Password too short"}), 400
    if User.query.filter_by(username=username).first():
        return jsonify({"success": False, "error": "Username exists"}), 400
    user = User(username=username, password_hash=generate_password_hash(password))
    db.session.add(user)
    db.session.commit()
    session["user_id"] = user.id
    return jsonify({"success": True, "user": {"id": user.id, "username": user.username}})

@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    reset_sentence_state()
    return jsonify({"success": True})

# ---------------------------------------------------------

@app.route("/logout")
def logout():
    session.clear()
    reset_sentence_state()
    return redirect("/login")


@app.route("/interpreter")
@login_required
def interpreter():
    return render_template("index.html", page="interpreter")


@app.route("/add-sign")
@login_required
def add_sign_page():
    return render_template("index.html", page="add-sign")


@app.route("/api/me")
def me_endpoint():
    user = current_user()
    if not user:
        return jsonify({"success": True, "user": None})
    return jsonify({"success": True, "user": {"id": user.id, "username": user.username}})


@app.route("/api/signs")
@login_required
def list_signs_endpoint():
    signs = PersonalSign.query.filter_by(user_id=session["user_id"]).order_by(PersonalSign.timestamp.desc()).all()
    return jsonify({
        "success": True,
        "signs": [{"id": s.id, "label": s.label, "timestamp": s.timestamp.isoformat()} for s in signs]
    })


# ----------------------------------------------------------------------
# UPDATED ENDPOINT: detect-sign (returns original vector + handedness)
# ----------------------------------------------------------------------
@app.route("/detect-sign", methods=["POST"])
@login_required
def detect_sign_endpoint():
    try:
        rgb = decode_frame_from_request()
        patterns = user_patterns(session["user_id"])
        data = request.get_json(silent=True) or {}
        confidence_threshold = data.get("confidence_threshold")
        result = detect_sign_from_frame(rgb, patterns=patterns, confidence_threshold=confidence_threshold)
        
        # Adapt the response to match what frontend expects
        payload = {
            "success": True,
            "detected": result.get("detected", False),
            "handedness": result.get("handedness"),
            "gesture": result.get("gesture"),
            "raw_gesture": result.get("raw_gesture"),
            "confidence": result.get("confidence", 0.0),
            "stable": bool(result.get("stable")),
            "should_speak": bool(result.get("should_speak")),
            "landmark_vector": result.get("landmark_vector_original"),  # original for saving
            "landmarks": result.get("landmarks"),
            "letter_buffer": result.get("letter_buffer", []),
            "sentence": result.get("sentence", []),
            "sentence_text": result.get("sentence_text", ""),
            "word_completed": result.get("word_completed"),
            "detector_ready": bool(result.get("detector_ready", True)),
            "detector_error": result.get("detector_error"),
        }
        return jsonify(payload)
    except Exception as exc:
        print(f"Detection error: {exc}")
        return jsonify({"success": False, "error": str(exc)}), 500


# ----------------------------------------------------------------------
# UPDATED ENDPOINT: add sign (mirrors right‑hand vectors before saving)
# ----------------------------------------------------------------------
@app.route("/api/signs", methods=["POST"])
@login_required
def add_sign_endpoint():
    data = request.get_json(silent=True) or {}
    label = str(data.get("label", "")).strip().lower()
    vector = data.get("vector")
    handedness = data.get("handedness")  # "Left" or "Right"
    
    if not label:
        return jsonify({"success": False, "error": "Label is required"}), 400
    if not isinstance(vector, list) or len(vector) != 63:
        return jsonify({"success": False, "error": "Valid landmark vector required"}), 400
    
    # If the sign was made with right hand, mirror it before saving
    # so that all stored patterns are in left-hand orientation.
    if handedness == "Right":
        mirrored = []
        for i in range(0, len(vector), 3):
            mirrored.append(-vector[i])      # x
            mirrored.append(vector[i+1])     # y
            mirrored.append(vector[i+2])     # z
        vector = mirrored
        print(f"  ↳ Mirrored right-hand vector before saving.")
    
    sign = save_sign(session["user_id"], label, vector)
    return jsonify({"success": True, "sign": {"id": sign.id, "label": sign.label}})


@app.route("/api/signs/<int:sign_id>", methods=["DELETE"])
@login_required
def delete_sign_endpoint(sign_id):
    sign = PersonalSign.query.filter_by(id=sign_id, user_id=session["user_id"]).first()
    if not sign:
        return jsonify({"success": False, "error": "Sign not found"}), 404
    db.session.delete(sign)
    db.session.commit()
    return jsonify({"success": True})


@app.route("/speech-to-text", methods=["POST"])
@login_required
def speech_to_text_endpoint():
    temp_path = None
    try:
        audio_data = (request.get_json(silent=True) or {}).get("audio", "")
        audio_bytes, audio_header = decode_data_url(audio_data)
        with tempfile.NamedTemporaryFile(delete=False, suffix=audio_suffix(audio_header)) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name
        text = transcribe_audio(temp_path)
        return jsonify({"success": True, "text": text})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.route("/text-to-sign", methods=["POST"])
@login_required
def text_to_sign_endpoint():
    try:
        text = (request.get_json(silent=True) or {}).get("text", "")
        if not text.strip():
            return jsonify({"success": False, "error": "No text provided"}), 400
        sequence = text_to_sign_images(text)
        return jsonify({"success": True, "sequence": sequence})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/text-to-speech", methods=["POST"])
@login_required
def text_to_speech_endpoint():
    try:
        text = (request.get_json(silent=True) or {}).get("text", "")
        if not text.strip():
            return jsonify({"success": False, "error": "No text provided"}), 400
        audio_path = text_to_speech(text, output_dir=AUDIO_DIR)
        if not audio_path:
            return jsonify({"success": False, "error": "Failed to generate speech"}), 500
        audio_file = os.path.basename(audio_path)
        audio_url = url_for("serve_audio", filename=audio_file, _external=True)
        return jsonify({"success": True, "audio_url": audio_url})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/audio/<path:filename>")
@login_required
def serve_audio(filename):
    safe_name = os.path.basename(filename)
    audio_path = os.path.join(AUDIO_DIR, safe_name)
    if not os.path.exists(audio_path):
        return jsonify({"error": "Audio file not found"}), 404
    return send_file(audio_path, mimetype="audio/mpeg", conditional=False, max_age=0)


# ----------------------------------------------------------------------
# (The original /detect-sign endpoint has been replaced above)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    print("\n" + "="*50)
    print("   👐 Able System is running!")
    print("="*50)
    print("   URL: http://127.0.0.1:5000")
    print("   Press CTRL+C to stop")
    print("="*50 + "\n")
    app.run(debug=True, host="127.0.0.1", port=5000, use_reloader=False)