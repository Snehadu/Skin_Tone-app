from flask import Flask, render_template, request, redirect, session
import os
import sqlite3
from datetime import datetime
from model.skin_predictor import predict_skin_tone

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        password TEXT
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        image TEXT,
        result TEXT,
        time TEXT
    )
    ''')

    conn.commit()
    conn.close()

init_db()

# ---------------- ROUTES ----------------

@app.route('/')
def home():
    return render_template('index.html')

# -------- REGISTER --------
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        conn = sqlite3.connect('database.db')
        cur = conn.cursor()
        cur.execute("INSERT INTO users(username,password) VALUES(?,?)",(u,p))
        conn.commit()
        conn.close()

        return redirect('/login')
    return render_template('register.html')

# -------- LOGIN --------
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        conn = sqlite3.connect('database.db')
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username=? AND password=?",(u,p))
        user = cur.fetchone()
        conn.close()

        if user:
            session['user_id'] = user[0]
            return redirect('/upload')

    return render_template('login.html')

# -------- UPLOAD --------
@app.route('/upload', methods=['GET','POST'])
def upload():
    if request.method == 'POST':
        file = request.files['image']
        path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(path)

        # prediction
        result = predict_skin_tone(path)

        # store in DB
        conn = sqlite3.connect('database.db')
        cur = conn.cursor()
        cur.execute("INSERT INTO predictions(user_id,image,result,time) VALUES(?,?,?,?)",
                    (session['user_id'], path, result, datetime.now()))
        conn.commit()
        conn.close()

        return render_template('result.html', result=result, img=path)

    return render_template('upload.html')

# -------- HISTORY --------
@app.route('/history')
def history():
    conn = sqlite3.connect('database.db')
    cur = conn.cursor()
    cur.execute("SELECT image,result,time FROM predictions WHERE user_id=?",
                (session['user_id'],))
    data = cur.fetchall()
    conn.close()

    return render_template('history.html', data=data)

# -------- LOGOUT --------
@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

# ---------------- RUN ----------------
if __name__ == '__main__':
    app.run(debug=True)
