from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
import mysql.connector
from mysql.connector import Error
import cv2
import random
import pickle

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

app = Flask(__name__)

# ---------------- DATABASE ----------------
def get_db():
    try:
        conn = mysql.connector.connect(
            host="127.0.0.1",
            user="root",
            password="",   # change if needed
            database="emotion_db",
            port=3306          # ✅ FIXED (was 3307)
        )
        return conn
    except Error as e:
        print("❌ DB ERROR:", e)   # ✅ THIS WILL SHOW REAL ERROR
        return None
# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

emotions = ["happy", "sad", "angry", "neutral", "surprise", "fear", "disgust"]
current_emotion = "neutral"

def detect_emotion():
    return random.choice(emotions)

music = {
    "happy": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3",
    "sad": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-2.mp3",
    "angry": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-3.mp3",
    "neutral": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-4.mp3",
    "surprise": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-5.mp3",
    "fear": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-6.mp3",
    "disgust": "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-7.mp3"
}

def gen_frames():
    global current_emotion
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            current_emotion = detect_emotion()
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, current_emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ---------------- ROUTES ----------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db()
        if not conn:
            return "❌ Cannot connect to database"

        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM users WHERE username=%s AND password=%s",
            (username, password)
        )
        user = cursor.fetchone()
        conn.close()

        if user:
            return redirect(url_for('dashboard'))
        else:
            return "❌ Invalid login"

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.form
        conn = get_db()
        if not conn:
            return "❌ Cannot connect to database"

        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO users (username, email, mobile, password, emotion)
            VALUES (%s, %s, %s, %s, %s)
        """, (
            data['username'],
            data['email'],
            data['mobile'],
            data['password'],
            "neutral"
        ))
        conn.commit()
        conn.close()
        return redirect(url_for('login'))

    return render_template('register.html')



@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/emotion')
def emotion():
    selected_emotion = request.args.get('emotion')

    if selected_emotion and selected_emotion in admin_songs and admin_songs[selected_emotion]:
        return jsonify({
            "emotion": selected_emotion,
            "music": random.choice(admin_songs[selected_emotion])
        })

    return jsonify({
        "emotion": current_emotion,
        "music": music[current_emotion]
    })

@app.route('/stop_camera')
def stop_camera():
    global camera
    if camera:
        camera.release()
    return "Camera stopped"

@app.route('/start_camera')
def start_camera():
    global camera
    camera = cv2.VideoCapture(0)
    return "Camera started"

@app.route('/admin', methods=['GET', 'POST'])
def admin():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username == "admin" and password == "admin123":
            return redirect(url_for('admin_dashboard'))
        else:
            return "❌ Invalid admin login"

    return render_template('admin_login.html')

# store songs (temporary in memory)
admin_songs = {
    "happy": [],
    "sad": [],
    "angry": [],
    "neutral": [],
    "surprise": [],
    "fear": [],
    "disgust": []
}

@app.route('/admin_dashboard', methods=['GET', 'POST'])
def admin_dashboard():
    if request.method == 'POST':
        emotion = request.form['emotion']
        song_url = request.form['song']

        if emotion in admin_songs:
            admin_songs[emotion].append(song_url)

    return render_template('admin_dashboard.html', songs=admin_songs)

# route for dashboard (your main page)
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


# route for suicide page
@app.route('/suicide')
def suicide():
    return render_template('suicide.html')


# prediction API
@app.route('/predict', methods=['POST'])
def predict():
    import re

    data = request.get_json()
    text = data.get('text', '')

    if not text.strip():
        return jsonify({'result': "⚠️ Please enter some text"})

    original_text = text
    text = text.lower()

    # 🔹 Clean text
    text_clean = re.sub(r'[^a-z\s]', '', text)

    # 🔹 Vectorize
    vec = vectorizer.transform([text_clean])

    # 🔹 Model prediction
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = round(max(prob) * 100, 2)

    # 🔥 Expanded keyword list
    suicide_keywords = [
        "suicide", "kill myself", "end my life", "take my life",
        "want to die", "i want to die", "i will die", "i should die",
        "i dont want to live", "i dont want to exist",
        "no reason to live", "life is pointless",
        "better off dead", "wish i was dead",
        "i hate my life", "i cant go on", "i give up on life",
        "i feel empty", "i feel numb", "nothing matters",
        "i feel hopeless", "i feel worthless",
        "i am useless", "i am a burden",
        "everyone would be better without me",
        "i want to disappear", "i want to sleep forever",
        "i am done with everything", "i cant take it anymore",
        "im tired of life", "im tired of everything",
        "lost all hope", "no future", "feeling alone",
        "thinking about death", "thinking of ending it",
        "thinking about suicide",
        "goodbye forever", "this is my last message"
    ]

    # 🔹 Keyword scoring
    score = 0
    for word in suicide_keywords:
        if word in text:
            score += 1

    # 🔥 Final decision logic
    if score >= 2:
        result = "🚨 High Suicide Risk"
    elif score == 1:
        result = "⚠️ Possible Suicide Risk"
    else:
        if pred == "suicide":
            result = f"⚠️ Suicide Risk ({confidence}%)"
        else:
            result = f"✅ No Suicide Risk ({confidence}%)"

    print("Input:", original_text)
    print("Prediction:", pred, "| Confidence:", confidence, "| Score:", score)

    return jsonify({'result': result})

from youtube_transcript_api import YouTubeTranscriptApi

def get_video_text(video_url):
    try:
        # extract video ID
        video_id = video_url.split("/")[-1]

        transcript = YouTubeTranscriptApi.get_transcript(video_id)

        text = " ".join([t['text'] for t in transcript])

        return text

    except:
        return ""
@app.route('/analyze_music', methods=['POST'])
def analyze_music():
    import re

    data = request.get_json()
    video_url = data.get('video')

    if not video_url:
        return jsonify({"result": "⚠️ No video provided"})

    # 🎬 Step 1: Try captions
    text = get_video_text(video_url)

    # 🎤 Step 2: If no captions → use Whisper
    if not text:
        print("⚠️ No captions → using Whisper...")
        text = get_audio_text(video_url)

    # ❌ still no text
    if not text:
        return jsonify({"result": "⚠️ Could not extract audio or captions"})

    # ✅ safe text
    original_text = str(text).lower()

    # 🔹 clean
    text_clean = re.sub(r'[^a-z\s]', '', original_text)

    # 🔹 vectorize
    vec = vectorizer.transform([text_clean])

    # 🔹 prediction
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = round(max(prob) * 100, 2)

    # 🔥 keywords
    suicide_keywords = [
        "suicide", "kill myself", "end my life", "want to die",
        "no reason to live", "better off dead",
        "i dont want to live", "i cant go on",
        "i feel hopeless", "i feel worthless",
        "i am a burden", "nothing matters",
        "goodbye forever", "last message"
    ]

    score = 0
    for word in suicide_keywords:
        if word in original_text:
            score += 1

    # 🔥 final decision
    if score >= 2:
        result = "🚨 High Suicide Risk in Song Lyrics"
    elif score == 1:
        result = "⚠️ Possible Risk in Song Lyrics"
    else:
        if pred == "suicide":
            result = f"⚠️ Suicide Risk ({confidence}%)"
        else:
            result = f"✅ Song Lyrics are Safe ({confidence}%)"

    print("Music Analysis → Score:", score, "| Prediction:", pred)

    return jsonify({"result": result})

import yt_dlp
import whisper
import os
import uuid

# 🔥 Use smaller model for speed
model_whisper = whisper.load_model("tiny", device="cpu")

def get_audio_text(video_url):
    try:
        # ✅ unique filename (prevents overwrite)
        unique_id = str(uuid.uuid4())
        output_file = f"audio_{unique_id}.%(ext)s"

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_file,
            'quiet': True
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)

            # ✅ safer way to get file path
            if 'requested_downloads' in info:
                filename = info['requested_downloads'][0]['filepath']
            else:
                filename = ydl.prepare_filename(info)

        print("🎧 Downloaded:", filename)

        # 🎤 Convert audio → text
        result = model_whisper.transcribe(filename)
        text = result.get("text", "")

        print("📝 Extracted text length:", len(text))

        # 🧹 Safe delete
        if os.path.exists(filename):
            os.remove(filename)

        return text

    except Exception as e:
        print("❌ Whisper Error:", e)
        return ""
import shutil
import os

cache_path = os.path.expanduser("~/.cache/whisper")

if os.path.exists(cache_path):
    shutil.rmtree(cache_path)

print("Cache cleared ✅")

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)