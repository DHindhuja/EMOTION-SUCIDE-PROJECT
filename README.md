# EmotiTune — Emotion-Based Music Recommendation & Suicide Content Detection

A complete Flask + SQLite web application that:
- Detects facial emotions via webcam in real-time
- Recommends music based on detected emotion
- Detects suicide-related content in text (ML + keyword scoring)
- Analyzes YouTube video lyrics for harmful content (Whisper AI)
- Admin dashboard to manage song library and users

---

## Project Structure

```
emotion_music_app/
├── app.py                   # Main Flask application
├── requirements.txt         # Python dependencies
├── emotion_music.db         # SQLite database (auto-created)
├── model.pkl                # Your trained ML model (place here)
├── vectorizer.pkl           # Your trained vectorizer (place here)
└── templates/
    ├── base.html            # Base layout
    ├── index.html           # Landing page
    ├── login.html           # User login
    ├── register.html        # User registration
    ├── dashboard.html       # Main dashboard (camera + music)
    ├── suicide.html         # Text suicide detection
    ├── music_analysis.html  # YouTube music analysis
    ├── admin_login.html     # Admin login
    └── admin_dashboard.html # Admin panel
```

---

## Setup Instructions

### 1. Install Dependencies

```bash
pip install flask opencv-python youtube-transcript-api yt-dlp openai-whisper scikit-learn numpy
```

> **Note:** Whisper requires `ffmpeg` installed on your system:
> - Ubuntu/Debian: `sudo apt install ffmpeg`
> - macOS: `brew install ffmpeg`
> - Windows: Download from https://ffmpeg.org/download.html

### 2. Place Your ML Models

Put your trained model files in the project root:
```
model.pkl       ← Your scikit-learn classifier
vectorizer.pkl  ← Your TfidfVectorizer or CountVectorizer
```

> If these files are missing, the app still works using **keyword-only** detection mode.

### 3. Run the Application

```bash
cd emotion_music_app
python app.py
```

Open your browser at: **http://localhost:5000**

---

## Default Credentials

| Role  | Username | Password  |
|-------|----------|-----------|
| Admin | admin    | admin123  |

> ⚠️ Change the admin password in `app.py` before deploying to production.

---

## Features

### 📸 Emotion Detection (Dashboard)
- Webcam feed via OpenCV
- Face detection using Haar Cascade classifier
- Emotion label overlay on detected face
- Auto-refreshes music every 4 seconds
- Manual refresh button

> To add a real emotion CNN model, replace `detect_emotion_from_face()` in `app.py` with your model's inference code.

### 🎵 Music Recommendation
- Emotion-matched songs from SQLite database
- Admin can add/delete songs per emotion
- Songs seeded with 7 default tracks (one per emotion)
- Multiple songs per emotion supported

### 🛡️ Suicide Risk Detection (Text)
- 30+ keyword scoring
- ML model prediction (if model.pkl available)
- Three risk levels: Safe / Possible / High
- Crisis helpline info shown for at-risk results
- Prediction history saved to database

### 🎬 Music Content Safety (YouTube)
- Step 1: Extract captions using youtube-transcript-api
- Step 2: Download + transcribe audio using Whisper tiny model
- NLP + keyword analysis on extracted lyrics
- Text preview shown in results

### 🔐 Admin Dashboard
- Stats: users, songs, predictions
- Song library management (add/delete per emotion)
- User management table

---

## Database Schema (SQLite)

```sql
users           -- id, username, email, mobile, password, emotion, created_at
admin_songs     -- id, emotion, song_url, song_title, added_at
emotion_logs    -- id, user_id, emotion, logged_at
predictions     -- id, user_id, input_text, result, confidence, predicted_at
```

---

## Replacing the Emotion Detection Model

In `app.py`, find `detect_emotion_from_face()` and replace with your CNN:

```python
# Example using DeepFace:
from deepface import DeepFace

def detect_emotion_from_face(face_roi):
    try:
        result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
        return result[0]['dominant_emotion']
    except:
        return "neutral"
```

---

## Production Checklist

- [ ] Change admin password in `app.py`
- [ ] Set a strong `app.secret_key`
- [ ] Use `gunicorn` instead of Flask dev server
- [ ] Enable HTTPS
- [ ] Hash passwords (use `werkzeug.security`)
- [ ] Set up proper ML model for emotion detection
