from flask import Flask, render_template, request, redirect, url_for, Response, jsonify, session
import sqlite3

from huggingface_hub import User
import cv2
import random
import pickle
import os
import re
import uuid
import requests

app = Flask(__name__)
app.secret_key = 'emotitune_secret_2024'

DB_PATH = 'emotion_music.db'

# ═══════════════════════════════════════════════════════════════
#  DATABASE
# ═══════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        mobile TEXT NOT NULL,
        password TEXT NOT NULL,
        emotion TEXT DEFAULT 'neutral',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS admin_songs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        emotion TEXT NOT NULL,
        song_url TEXT NOT NULL,
        song_title TEXT DEFAULT 'Unknown',
        added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS emotion_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        emotion TEXT NOT NULL,
        logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        input_text TEXT,
        result TEXT,
        confidence REAL,
        source TEXT DEFAULT 'text',
        predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS social_posts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        text TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
    # Likes
    c.execute('''CREATE TABLE IF NOT EXISTS likes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        post_id INTEGER
    )''')

    # Comments
    c.execute('''CREATE TABLE IF NOT EXISTS comments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        post_id INTEGER,
        comment TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')    

    c.execute('''CREATE TABLE IF NOT EXISTS comments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        post_id INTEGER,
        comment TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')           

        # Fix old table
    try:
        c.execute("ALTER TABLE predictions ADD COLUMN source TEXT DEFAULT 'text'")
    except:
        pass

        conn.commit()

    default_songs = {
        "happy":   [("Morning Joy",    "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3")],
        "sad":     [("Rainy Day",      "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-2.mp3")],
        "angry":   [("Storm Front",    "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-3.mp3")],
        "neutral": [("Still Water",    "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-4.mp3")],
        "surprise":[("Plot Twist",     "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-5.mp3")],
        "fear":    [("Dark Corridor",  "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-6.mp3")],
        "disgust": [("Heavy Ground",   "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-7.mp3")],
    }
    for emotion, songs in default_songs.items():
        for title, url in songs:
            if not c.execute('SELECT id FROM admin_songs WHERE song_url=?',(url,)).fetchone():
                c.execute('INSERT INTO admin_songs (emotion,song_url,song_title) VALUES (?,?,?)',(emotion,url,title))
    conn.commit()
    conn.close()
    print("✅ DB ready")

# ═══════════════════════════════════════════════════════════════
#  ML MODELS
# ═══════════════════════════════════════════════════════════════

model      = None
vectorizer = None

def load_models():
    global model, vectorizer
    try:
        model      = pickle.load(open('model.pkl','rb'))
        vectorizer = pickle.load(open('vectorizer.pkl','rb'))
        print("✅ ML models loaded")
    except Exception as e:
        print(f"⚠️  ML models not found ({e}) — keyword-only mode")

# ═══════════════════════════════════════════════════════════════
#  CAMERA
# ═══════════════════════════════════════════════════════════════

camera          = None
current_emotion = "neutral"
EMOTIONS        = ["happy","sad","angry","neutral","surprise","fear","disgust"]

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

EMOTION_COLORS = {
    "happy":   (34,197,120), "sad":(96,165,250), "angry":(239,68,68),
    "neutral": (148,163,184),"surprise":(34,211,238),
    "fear":    (167,139,250),"disgust":(163,230,53),
}

def detect_emotion_from_face(face_roi):
    return random.choice(EMOTIONS)

def gen_frames():
    global current_emotion, camera
    if camera is None or not camera.isOpened():
        return
    while True:
        success, frame = camera.read()
        if not success:
            break
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
        for (x,y,w,h) in faces:
            current_emotion = detect_emotion_from_face(gray[y:y+h,x:x+w])
            color = EMOTION_COLORS.get(current_emotion,(255,255,255))
            cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
            cv2.putText(frame,current_emotion.upper(),(x,y-12),cv2.FONT_HERSHEY_DUPLEX,0.7,color,2)
        ret, buffer = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ═══════════════════════════════════════════════════════════════
#  AUDIO PROXY  — streams remote MP3 through Flask, fixing CORS
# ═══════════════════════════════════════════════════════════════

@app.route('/audio_proxy')
def audio_proxy():
    url = request.args.get('url','')
    if not url.startswith('http'):
        return "Bad URL", 400
    try:
        hdrs = {}
        if request.headers.get('Range'):
            hdrs['Range'] = request.headers['Range']
        r = requests.get(url, stream=True, timeout=20, headers=hdrs)
        resp_headers = {
            'Content-Type':  r.headers.get('Content-Type','audio/mpeg'),
            'Accept-Ranges': 'bytes',
        }
        for h in ('Content-Length','Content-Range'):
            if h in r.headers:
                resp_headers[h] = r.headers[h]
        return Response(r.iter_content(65536), status=r.status_code,
                        headers=resp_headers, direct_passthrough=True)
    except Exception as e:
        return str(e), 500

# ═══════════════════════════════════════════════════════════════
#  SUICIDE KEYWORDS
# ═══════════════════════════════════════════════════════════════

SUICIDE_KEYWORDS = [
    "suicide","kill myself","end my life","take my life",
    "want to die","i want to die","i will die","i should die",
    "i dont want to live","i dont want to exist",
    "no reason to live","life is pointless",
    "better off dead","wish i was dead",
    "i hate my life","i cant go on","i give up on life",
    "i feel empty","i feel numb","nothing matters",
    "i feel hopeless","i feel worthless",
    "i am useless","i am a burden",
    "everyone would be better without me",
    "i want to disappear","i want to sleep forever",
    "i am done with everything","i cant take it anymore",
    "im tired of life","im tired of everything",
    "lost all hope","no future",
    "thinking about death","thinking of ending it","thinking about suicide",
    "goodbye forever","this is my last message"
]

def keyword_score(text):
    t = text.lower()
    return sum(1 for kw in SUICIDE_KEYWORDS if kw in t)

def classify_risk(score, pred=None, confidence=0):
    if score >= 2: return "🚨 High Suicide Risk","high"
    if score == 1: return "⚠️ Possible Suicide Risk","medium"
    if pred == "suicide": return f"⚠️ Suicide Risk ({confidence}%)","medium"
    return f"✅ No Suicide Risk ({confidence}%)","safe"

# ═══════════════════════════════════════════════════════════════
#  ROUTES — Auth
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET','POST'])
def login():
    error = None
    if request.method == 'POST':
        u, p = request.form['username'].strip(), request.form['password']
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username=? AND password=?',(u,p)).fetchone()
        conn.close()
        if user:
            session['user_id']  = user['id']
            session['username'] = user['username']
            return redirect(url_for('dashboard'))
        error = "Invalid username or password."
    return render_template('login.html', error=error)

@app.route('/register', methods=['GET','POST'])
def register():
    error = None
    if request.method == 'POST':
        d = request.form
        try:
            conn = get_db()
            conn.execute('INSERT INTO users (username,email,mobile,password,emotion) VALUES (?,?,?,?,?)',
                         (d['username'],d['email'],d['mobile'],d['password'],'neutral'))
            conn.commit(); conn.close()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            error = "Username or email already exists."
    return render_template('register.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# ═══════════════════════════════════════════════════════════════
#  ROUTES — Dashboard / Camera
# ═══════════════════════════════════════════════════════════════

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session.get('username','User'))

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    global camera
    camera = cv2.VideoCapture(0)
    return jsonify({"status":"started"})

@app.route('/stop_camera')
def stop_camera():
    global camera
    if camera and camera.isOpened():
        camera.release(); camera = None
    return jsonify({"status":"stopped"})

@app.route('/emotion')
def emotion():
    conn   = get_db()
    songs  = conn.execute(
        'SELECT song_url,song_title FROM admin_songs WHERE emotion=? ORDER BY RANDOM() LIMIT 6',
        (current_emotion,)
    ).fetchall()
    conn.close()
    songs_list = [{"url":s["song_url"],"title":s["song_title"]} for s in songs]
    chosen     = random.choice(songs_list) if songs_list else {"url":"","title":"No song"}
    proxy_url  = f"/audio_proxy?url={chosen['url']}" if chosen["url"] else ""
    return jsonify({
        "emotion":    current_emotion,
        "music":      chosen["url"],
        "proxy_url":  proxy_url,          # ← browser uses this to play
        "song_title": chosen["title"],
        "songs":      songs_list
    })

# ═══════════════════════════════════════════════════════════════
#  ROUTES — Suicide Detection
# ═══════════════════════════════════════════════════════════════

@app.route('/suicide')
def suicide():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('suicide.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text','').strip()
    if not text:
        return jsonify({'result':"⚠️ Please enter some text",'level':'warning'})
    text_lower = text.lower()
    text_clean = re.sub(r'[^a-z\s]','',text_lower)
    score = keyword_score(text_lower)
    pred, confidence = None, 0
    if model and vectorizer:
        vec        = vectorizer.transform([text_clean])
        pred       = model.predict(vec)[0]
        prob       = model.predict_proba(vec)[0]
        confidence = round(max(prob)*100, 2)
    result, level = classify_risk(score, pred, confidence)
    if 'user_id' in session:
        conn = get_db()
        conn.execute('INSERT INTO predictions (user_id,input_text,result,confidence,source) VALUES (?,?,?,?,?)',
                     (session['user_id'],text[:500],result,confidence,'text'))
        conn.commit(); conn.close()
    return jsonify({'result':result,'level':level})

# ═══════════════════════════════════════════════════════════════
#  ROUTES — Music Analysis
# ═══════════════════════════════════════════════════════════════

@app.route('/music_analysis')
def music_analysis_page():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('music_analysis.html')

@app.route('/analyze_music', methods=['POST'])
def analyze_music():
    data      = request.get_json()
    video_url = data.get('video','').strip()
    if not video_url:
        return jsonify({"result":"⚠️ No video URL","level":"warning"})
    text = get_video_text(video_url)
    if not text:
        try: text = get_audio_text(video_url)
        except Exception as e:
            return jsonify({"result":f"⚠️ {e}","level":"warning"})
    if not text:
        return jsonify({"result":"⚠️ Could not extract text","level":"warning"})
    text_lower = text.lower()
    text_clean = re.sub(r'[^a-z\s]','',text_lower)
    score      = keyword_score(text_lower)
    pred, confidence = None, 0
    if model and vectorizer:
        vec        = vectorizer.transform([text_clean])
        pred       = model.predict(vec)[0]
        prob       = model.predict_proba(vec)[0]
        confidence = round(max(prob)*100, 2)
    result, level = classify_risk(score, pred, confidence)
    result = result.replace("Risk","Risk in Lyrics").replace("No Suicide","Lyrics are Safe")
    if 'user_id' in session:
        conn = get_db()
        conn.execute('INSERT INTO predictions (user_id,input_text,result,confidence,source) VALUES (?,?,?,?,?)',
                     (session['user_id'],video_url,result,confidence,'music'))
        conn.commit(); conn.close()
    return jsonify({"result":result,"level":level,"text_preview":text[:400]})

# ═══════════════════════════════════════════════════════════════
#  ROUTES — Admin
# ═══════════════════════════════════════════════════════════════

@app.route('/admin', methods=['GET','POST'])
def admin():
    if request.method == 'POST':
        if request.form['username']=='admin' and request.form['password']=='admin123':
            session['admin'] = True
            return redirect(url_for('admin_dashboard'))
        return render_template('admin_login.html', error="Invalid credentials")
    return render_template('admin_login.html')

@app.route('/admin/dashboard', methods=['GET','POST'])
def admin_dashboard():
    if not session.get('admin'):
        return redirect(url_for('admin'))
    conn = get_db()
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'add_song':
            e,url,title = request.form['emotion'],request.form['song_url'].strip(),request.form.get('song_title','Unknown').strip()
            if e and url:
                conn.execute('INSERT INTO admin_songs (emotion,song_url,song_title) VALUES (?,?,?)',(e,url,title))
                conn.commit()
        elif action == 'delete_song':
            conn.execute('DELETE FROM admin_songs WHERE id=?',(request.form['song_id'],))
            conn.commit()
    songs_by_emotion = {e:conn.execute('SELECT * FROM admin_songs WHERE emotion=? ORDER BY added_at DESC',(e,)).fetchall() for e in EMOTIONS}
    stats = {
        'users': conn.execute('SELECT COUNT(*) as c FROM users').fetchone()['c'],
        'songs': conn.execute('SELECT COUNT(*) as c FROM admin_songs').fetchone()['c'],
        'preds': conn.execute('SELECT COUNT(*) as c FROM predictions').fetchone()['c'],
    }
    users = conn.execute('SELECT * FROM users ORDER BY created_at DESC').fetchall()
    conn.close()
    return render_template('admin_dashboard.html',
                           songs_by_emotion=songs_by_emotion, users=users,
                           emotions=EMOTIONS, stats=stats)

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin',None)
    return redirect(url_for('admin'))

# ═══════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════

def get_video_text(video_url):
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        if 'youtu.be/' in video_url:
            vid = video_url.split('youtu.be/')[-1].split('?')[0]
        elif 'v=' in video_url:
            vid = video_url.split('v=')[-1].split('&')[0]
        else:
            vid = video_url.split('/')[-1]
        return " ".join([t['text'] for t in YouTubeTranscriptApi.get_transcript(vid)])
    except: return ""

def get_audio_text(video_url):
    try:
        import yt_dlp, whisper as _whisper
        uid  = str(uuid.uuid4())
        opts = {'format':'bestaudio/best','outtmpl':f'/tmp/audio_{uid}.%(ext)s','quiet':True,
                'postprocessors':[{'key':'FFmpegExtractAudio','preferredcodec':'mp3'}]}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(video_url, download=True)
        fn   = f'/tmp/audio_{uid}.mp3'
        text = _whisper.load_model("tiny",device="cpu").transcribe(fn).get("text","")
        if os.path.exists(fn): os.remove(fn)
        return text
    except Exception as e:
        print(f"❌ Whisper: {e}"); return ""

# ═══════════════════════════════════════════════════════════════


# SOCIAL POSTS

@app.route('/social')
def social():
    return render_template("social.html")


@app.route('/create_post', methods=['POST'])
def create_post():

    if 'user_id' not in session:
        return jsonify({"error":"login required"})

    data = request.json
    text = data['text']

    conn = get_db()
    conn.execute(
        "INSERT INTO social_posts (user_id, text) VALUES (?,?)",
        (session['user_id'], text)
    )
    conn.commit()
    conn.close()

    return jsonify({"status":"posted"})


@app.route('/posts')
def posts():

    conn = get_db()

    posts = conn.execute("""
    SELECT social_posts.*, users.username
    FROM social_posts
    JOIN users ON users.id = social_posts.user_id
    ORDER BY social_posts.created_at DESC
    """).fetchall()

    data = []

    for p in posts:

        # Likes
        likes = conn.execute(
            "SELECT COUNT(*) as c FROM likes WHERE post_id=?",
            (p["id"],)
        ).fetchone()["c"]

        # Comments with time
        comments = conn.execute("""
        SELECT comments.*, users.username
        FROM comments
        JOIN users ON users.id = comments.user_id
        WHERE post_id=?
        ORDER BY comments.created_at ASC
        """,(p["id"],)).fetchall()

        data.append({
            "id": p["id"],
            "text": p["text"],
            "user": p["username"],
            "likes": likes,
            "time": time_ago(p["created_at"]),
            "comments":[
                        {
                            "user": c["username"],
                            "text": c["comment"],
                            "time": time_ago(c["created_at"])
                        }
                        for c in comments
                    ]
        })

    conn.close()

    return jsonify(data)

@app.route('/like/<int:post_id>')
def like(post_id):

    if 'user_id' not in session:
        return jsonify({"error":"login required"})

    user_id = session['user_id']
    conn = get_db()

    exists = conn.execute(
        "SELECT * FROM likes WHERE user_id=? AND post_id=?",
        (user_id, post_id)
    ).fetchone()

    # Toggle Like
    if exists:
        conn.execute(
            "DELETE FROM likes WHERE user_id=? AND post_id=?",
            (user_id, post_id)
        )
    else:
        conn.execute(
            "INSERT INTO likes (user_id, post_id) VALUES (?,?)",
            (user_id, post_id)
        )

    conn.commit()
    conn.close()

    return jsonify({"status":"ok"})

@app.route('/comment', methods=['POST'])
def comment():

    if 'user_id' not in session:
        return jsonify({"error":"login required"})

    data = request.json
    text = data['comment'].strip()

    if not text:
        return jsonify({"error":"empty comment"})

    # Suicide detection
    score = keyword_score(text)
    result, level = classify_risk(score)

    if level in ["high", "medium"]:
        return jsonify({
            "blocked": True,
            "message": "⚠️ Comment blocked due to harmful content"
        })

    conn = get_db()

    # Insert comment
    conn.execute(
        "INSERT INTO comments (user_id, post_id, comment) VALUES (?,?,?)",
        (session['user_id'], data['post_id'], text)
    )

    conn.commit()

    # Get inserted comment
    comment = conn.execute("""
        SELECT comments.*, users.username
        FROM comments
        JOIN users ON users.id = comments.user_id
        ORDER BY comments.id DESC
        LIMIT 1
    """).fetchone()

    conn.close()

    return jsonify({
        "status": "commented",
        "user": comment["username"],
        "text": comment["comment"],
        "time": time_ago(comment["created_at"])
    })



@app.route('/profile/<username>')
def profile(username):

    conn = get_db()

    user = conn.execute(
        "SELECT * FROM users WHERE username=?",
        (username,)
    ).fetchone()

    posts = conn.execute(
        "SELECT * FROM social_posts WHERE user_id=?",
        (user['id'],)
    ).fetchall()

    conn.close()

    return render_template(
        "profile.html",
        user=user,
        posts=posts
    )

from datetime import datetime, timezone, timedelta

# India timezone
IST = timezone(timedelta(hours=5, minutes=30))

def time_ago(timestamp):

    if isinstance(timestamp, str):
        time = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
        time = time.replace(tzinfo=timezone.utc).astimezone(IST)
    else:
        time = timestamp

    now = datetime.now(IST)

    diff = now - time
    seconds = diff.total_seconds()

    if seconds < 60:
        return "Just now"
    elif seconds < 3600:
        return f"{int(seconds/60)} min ago"
    elif seconds < 86400:
        return f"{int(seconds/3600)} hr ago"
    elif seconds < 604800:
        return f"{int(seconds/86400)} day ago"
    else:
        return time.strftime("%d %b %Y")



if __name__ == '__main__':
    init_db()
    load_models()
    app.run(debug=True, host='0.0.0.0', port=5000)
