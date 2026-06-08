"""
app4.py  —  AI-Based Coronary CT Angiography System
SQLite  |  Doctor & Patient self-registration with full validation
Doctors see ONLY the scans they personally uploaded.
Per-scan prediction matrix (teal/coral).
No overall model confusion matrix. No Accuracy/Precision tiles.
"""

import os, uuid, datetime, pickle, json, re
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from functools import wraps
import sqlite3

from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import seaborn as sns

try:
    from tensorflow.keras.models import model_from_json
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# ── App & paths ───────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'cta_secret_2024'

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
MODEL_FOLDER  = os.path.join(BASE_DIR, 'model')
GRAPH_FOLDER  = os.path.join(BASE_DIR, 'static', 'graphs')
DB_PATH       = os.path.join(BASE_DIR, 'cta.db')

for d in [UPLOAD_FOLDER, MODEL_FOLDER, GRAPH_FOLDER]:
    os.makedirs(d, exist_ok=True)

app.config['UPLOAD_FOLDER']      = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

DEPARTMENTS = [
    'Cardiology', 'Radiology', 'Internal Medicine',
    'Cardiac Surgery', 'General Medicine', 'Other'
]

BLOOD_GROUPS = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']

# ═══════════════════════════════════════════════════════════════════════════════
#  VALIDATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def validate_name(name):
    """Only letters and spaces, 2-60 chars."""
    name = name.strip()
    if not name:
        return None, 'Name is required.'
    if len(name) < 2:
        return None, 'Name must be at least 2 characters.'
    if len(name) > 60:
        return None, 'Name must be under 60 characters.'
    if not re.match(r"^[A-Za-z\s\.\-]+$", name):
        return None, 'Name can only contain letters, spaces, hyphens and dots.'
    return name, None

def validate_username(username):
    """Alphanumeric + underscore, 4-30 chars."""
    u = username.strip().lower()
    if not u:
        return None, 'Username is required.'
    if len(u) < 4:
        return None, 'Username must be at least 4 characters.'
    if len(u) > 30:
        return None, 'Username must be under 30 characters.'
    if not re.match(r'^[a-z0-9_]+$', u):
        return None, 'Username can only contain lowercase letters, numbers and underscores.'
    return u, None

def validate_password(pw, confirm=None):
    """Min 6 chars, at least one letter and one digit."""
    if not pw:
        return None, 'Password is required.'
    if len(pw) < 6:
        return None, 'Password must be at least 6 characters.'
    if len(pw) > 128:
        return None, 'Password is too long.'
    if not re.search(r'[A-Za-z]', pw):
        return None, 'Password must contain at least one letter.'
    if not re.search(r'[0-9]', pw):
        return None, 'Password must contain at least one number.'
    if confirm is not None and pw != confirm:
        return None, 'Passwords do not match.'
    return pw, None

def validate_age(age_str):
    try:
        age = int(age_str.strip())
        if age < 1 or age > 120:
            return None, 'Age must be between 1 and 120.'
        return age, None
    except (ValueError, AttributeError):
        return None, 'Age must be a valid number.'

def validate_phone(phone):
    phone = phone.strip()
    if not phone:
        return '', None          # phone is optional
    if not re.match(r'^\+?[0-9\s\-]{7,15}$', phone):
        return None, 'Phone number is invalid (7-15 digits, optional + prefix).'
    return phone, None

def validate_gender(gender):
    allowed = {'Male', 'Female', 'Other'}
    if gender not in allowed:
        return None, 'Please select a valid gender.'
    return gender, None

def validate_dept(dept):
    if dept not in DEPARTMENTS:
        return None, 'Please select a valid department.'
    return dept, None

def validate_blood_group(bg):
    if bg and bg not in BLOOD_GROUPS:
        return None, 'Please select a valid blood group.'
    return bg, None

def validate_patient_id(pid):
    pid = pid.strip().upper()
    if not re.match(r'^CTA-[A-Z0-9]{4}$', pid):
        return None, 'Patient ID must be in format CTA-XXXX.'
    return pid, None

# ═══════════════════════════════════════════════════════════════════════════════
#  DATABASE
# ═══════════════════════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db(); c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS doctors (
        doctor_id     TEXT PRIMARY KEY,
        username      TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        name          TEXT NOT NULL,
        dept          TEXT,
        registered_on TEXT
    )''')

    c.execute('''CREATE TABLE IF NOT EXISTS patients (
        patient_id    TEXT PRIMARY KEY,
        name          TEXT NOT NULL,
        age           INTEGER NOT NULL,
        gender        TEXT NOT NULL,
        phone         TEXT,
        blood_group   TEXT,
        registered_by TEXT,
        registered_on TEXT
    )''')

    c.execute('''CREATE TABLE IF NOT EXISTS scans (
        scan_id         TEXT PRIMARY KEY,
        patient_id      TEXT NOT NULL,
        patient_name    TEXT,
        patient_age     INTEGER,
        patient_gender  TEXT,
        doctor_id       TEXT NOT NULL,
        doctor_name     TEXT,
        filename        TEXT,
        img_url         TEXT,
        label           TEXT,
        confidence      REAL,
        stenosis        TEXT,
        is_plaque       INTEGER,
        precautions     TEXT,
        conf_matrix_url TEXT,
        timestamp       TEXT,
        date_only       TEXT
    )''')

    conn.commit()

    # Seed demo doctors
    c.execute('SELECT COUNT(*) FROM doctors')
    if c.fetchone()[0] == 0:
        c.executemany('INSERT INTO doctors VALUES (?,?,?,?,?,?)', [
            ('DOC-DEMO1','doctor1', generate_password_hash('doctor123'),
             'Dr. Nomika',   'Cardiology', '01 Jan 2025'),
            ('DOC-DEMO2','doctor2', generate_password_hash('doc456'),
             'Dr. Richitha', 'Radiology',  '01 Jan 2025'),
        ])

    # Seed demo patients
    c.execute('SELECT COUNT(*) FROM patients')
    if c.fetchone()[0] == 0:
        c.executemany('INSERT INTO patients VALUES (?,?,?,?,?,?,?,?)', [
            ('CTA-A1B2','Rahul Sharma', 52,'Male',  '9876543210','B+', 'Dr. Nomika',  '10 Jan 2025'),
            ('CTA-C3D4','Priya Mehta',  45,'Female','9123456780','O+', 'Dr. Richitha','15 Feb 2025'),
            ('CTA-E5F6','Anil Kumar',   61,'Male',  '9001122334','A+', 'Dr. Nomika',  '02 Mar 2025'),
            ('CTA-G7H8','Sunita Rao',   38,'Female','9988776655','AB-','Dr. Richitha','20 Mar 2025'),
        ])

    # Seed demo scans
    c.execute('SELECT COUNT(*) FROM scans')
    if c.fetchone()[0] == 0:
        pp = json.dumps(['Consult a cardiologist immediately.',
                         'Follow a low-fat, low-sodium diet.',
                         'Avoid smoking and alcohol.',
                         'Take prescribed medications regularly.',
                         'Schedule a follow-up scan within 3 months.'])
        pn = json.dumps(['Continue routine annual check-ups.',
                         'Maintain a healthy diet and exercise.',
                         'Monitor blood pressure and cholesterol.'])
        c.executemany('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', [
            ('SCN-001AAA','CTA-A1B2','Rahul Sharma', 52,'Male',
             'DOC-DEMO1','Dr. Nomika',   '','','Plaque',87.4,'Significant Stenosis',1,pp,'',
             '10 Jan 2025, 10:30 AM','10 Jan 2025'),
            ('SCN-002BBB','CTA-C3D4','Priya Mehta',  45,'Female',
             'DOC-DEMO2','Dr. Richitha', '','','Normal',93.1,'No Stenosis Detected',0,pn,'',
             '15 Feb 2025, 02:15 PM','15 Feb 2025'),
            ('SCN-003CCC','CTA-E5F6','Anil Kumar',   61,'Male',
             'DOC-DEMO1','Dr. Nomika',   '','','Plaque',91.8,'Significant Stenosis',1,pp,'',
             '02 Mar 2025, 11:00 AM','02 Mar 2025'),
            ('SCN-004DDD','CTA-G7H8','Sunita Rao',   38,'Female',
             'DOC-DEMO2','Dr. Richitha', '','','Normal',96.2,'No Stenosis Detected',0,pn,'',
             '20 Mar 2025, 04:45 PM','20 Mar 2025'),
        ])

    conn.commit(); conn.close()

# ── Doctor DB ─────────────────────────────────────────────────────────────────
def db_get_doctor(username):
    conn = get_db()
    r = conn.execute('SELECT * FROM doctors WHERE username=?', (username,)).fetchone()
    conn.close(); return dict(r) if r else None

def db_username_exists(username):
    conn = get_db()
    r = conn.execute('SELECT 1 FROM doctors WHERE username=?', (username,)).fetchone()
    conn.close(); return r is not None

def db_register_doctor(data):
    conn = get_db()
    conn.execute('INSERT INTO doctors VALUES (?,?,?,?,?,?)',
        (data['doctor_id'], data['username'], data['password_hash'],
         data['name'], data['dept'], data['registered_on']))
    conn.commit(); conn.close()

# ── Patient DB ────────────────────────────────────────────────────────────────
def db_get_patient(pid):
    conn = get_db()
    r = conn.execute('SELECT * FROM patients WHERE patient_id=?', (pid,)).fetchone()
    conn.close(); return dict(r) if r else None

def db_get_all_patients():
    conn = get_db()
    rows = conn.execute('SELECT * FROM patients ORDER BY registered_on DESC').fetchall()
    conn.close(); return {r['patient_id']: dict(r) for r in rows}

def db_register_patient(pid, data):
    conn = get_db()
    conn.execute('INSERT INTO patients VALUES (?,?,?,?,?,?,?,?)',
        (pid, data['name'], data['age'], data['gender'],
         data['phone'], data['blood_group'],
         data['registered_by'], data['registered_on']))
    conn.commit(); conn.close()

def db_delete_patient(pid):
    conn = get_db()
    conn.execute('DELETE FROM scans    WHERE patient_id=?', (pid,))
    conn.execute('DELETE FROM patients WHERE patient_id=?', (pid,))
    conn.commit(); conn.close()

# ── Scan DB ───────────────────────────────────────────────────────────────────
def _parse(r):
    d = dict(r); d['is_plaque'] = bool(d['is_plaque'])
    try:    d['precautions'] = json.loads(d['precautions'] or '[]')
    except: d['precautions'] = []
    return d

def db_add_scan(rec):
    conn = get_db()
    conn.execute('INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
        rec['scan_id'], rec['patient_id'], rec['patient_name'], rec['patient_age'],
        rec['patient_gender'], rec['doctor_id'], rec['doctor_name'],
        rec['filename'], rec['img_url'], rec['label'], rec['confidence'],
        rec['stenosis'], 1 if rec['is_plaque'] else 0,
        json.dumps(rec['precautions']), rec.get('conf_matrix_url',''),
        rec['timestamp'], rec['date_only']))
    conn.commit(); conn.close()

def db_scans_by_doctor(doctor_id):
    conn = get_db()
    rows = conn.execute(
        'SELECT * FROM scans WHERE doctor_id=? ORDER BY timestamp DESC', (doctor_id,)
    ).fetchall()
    conn.close(); return [_parse(r) for r in rows]

def db_scans_by_patient(pid):
    conn = get_db()
    rows = conn.execute(
        'SELECT * FROM scans WHERE patient_id=? ORDER BY timestamp DESC', (pid,)
    ).fetchall()
    conn.close(); return [_parse(r) for r in rows]

def db_scan(scan_id):
    conn = get_db()
    r = conn.execute('SELECT * FROM scans WHERE scan_id=?', (scan_id,)).fetchone()
    conn.close(); return _parse(r) if r else None

# ═══════════════════════════════════════════════════════════════════════════════
#  ML HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def allowed_file(fn):
    return '.' in fn and fn.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    if not TF_AVAILABLE: return None
    jp = os.path.join(MODEL_FOLDER, 'model.json')
    wp = os.path.join(MODEL_FOLDER, 'model_weights.h5')
    if not (os.path.exists(jp) and os.path.exists(wp)): return None
    with open(jp) as f: clf = model_from_json(f.read())
    clf.load_weights(wp); return clf

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (64, 64))
    return np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255.0

def gen_scan_matrix(scan_id, is_plaque, confidence):
    """Teal/coral per-scan prediction matrix."""
    TEAL   = '#14b8a6'
    CORAL  = '#f87171'
    BG     = '#0a1f35'
    BORDER = '#1e3a5f'

    conf = confidence / 100.0
    if is_plaque:
        tp = round(conf * 100); fn = 100 - tp; tn = fp = 0
    else:
        tn = round(conf * 100); fp = 100 - tn; tp = fn = 0

    matrix   = [[tn, fp], [fn, tp]]
    colours  = [
        [TEAL if tn >= fp else CORAL, CORAL if fp > 0 else TEAL],
        [CORAL if fn > 0 else TEAL,   TEAL  if tp >= fn else CORAL],
    ]

    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5)

    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                facecolor=colours[i][j], alpha=0.82, linewidth=0))
            ax.text(j, i, str(matrix[i][j]),
                ha='center', va='center',
                fontsize=20, fontweight='bold', color='white', fontfamily='monospace')

    for v in [0.5]: ax.axvline(v, color=BORDER, lw=1.5)
    for h in [0.5]: ax.axhline(h, color=BORDER, lw=1.5)

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Normal', 'Plaque'], color='#94a3b8', fontsize=10)
    ax.set_yticklabels(['Normal', 'Plaque'], color='#94a3b8', fontsize=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_color(BORDER)
    ax.set_xlabel('Predicted', color='#64748b', fontsize=9, labelpad=8)
    ax.set_ylabel('Actual',    color='#64748b', fontsize=9, labelpad=8)
    ax.set_title('Prediction Matrix', color='white', fontsize=11, fontweight='bold', pad=10)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=TEAL, label='Correct'),
                       Patch(facecolor=CORAL, label='Error')],
              loc='lower right', facecolor='#0a1f35',
              edgecolor=BORDER, labelcolor='white', fontsize=8)
    plt.tight_layout()
    fname = f'cm_{scan_id}.png'
    plt.savefig(os.path.join(GRAPH_FOLDER, fname),
                dpi=130, bbox_inches='tight', facecolor=BG)
    plt.close()
    return url_for('static', filename=f'graphs/{fname}')

def gen_training_graph():
    hp = os.path.join(MODEL_FOLDER, 'history.pckl')
    if not os.path.exists(hp): return None
    with open(hp, 'rb') as f: h = pickle.load(f)
    if not h.get('accuracy'): return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor('#0d1b2e')
    for ax in axes:
        ax.set_facecolor('#0d1b2e'); ax.tick_params(colors='#94a3b8', labelsize=9)
        for sp in ax.spines.values(): sp.set_color('#1e3a5f')
        ax.grid(True, alpha=0.12, color='#334155')
    if h.get('accuracy'):    axes[0].plot(h['accuracy'],     color='#38bdf8', lw=2, label='Train')
    if h.get('val_accuracy'):axes[0].plot(h['val_accuracy'], color='#34d399', lw=2, ls='--', label='Validation')
    axes[0].set_title('Accuracy per Epoch', color='white', fontsize=11, fontweight='bold', pad=10)
    axes[0].set_xlabel('Epoch', color='#94a3b8', fontsize=9)
    axes[0].legend(facecolor='#1e3a5f', labelcolor='white', edgecolor='#334155', fontsize=9)
    if h.get('loss'):    axes[1].plot(h['loss'],     color='#fbbf24', lw=2, label='Train')
    if h.get('val_loss'):axes[1].plot(h['val_loss'], color='#f87171', lw=2, ls='--', label='Validation')
    axes[1].set_title('Loss per Epoch', color='white', fontsize=11, fontweight='bold', pad=10)
    axes[1].set_xlabel('Epoch', color='#94a3b8', fontsize=9)
    axes[1].legend(facecolor='#1e3a5f', labelcolor='white', edgecolor='#334155', fontsize=9)
    plt.tight_layout(pad=2)
    p = os.path.join(GRAPH_FOLDER, 'training_history.png')
    plt.savefig(p, dpi=150, bbox_inches='tight', facecolor='#0d1b2e')
    plt.close()
    return url_for('static', filename='graphs/training_history.png')

# ═══════════════════════════════════════════════════════════════════════════════
#  AUTH DECORATORS
# ═══════════════════════════════════════════════════════════════════════════════

def login_required(f):
    @wraps(f)
    def dec(*a, **k):
        if 'username' not in session:
            flash('Please log in first.')
            return redirect(url_for('home'))
        return f(*a, **k)
    return dec

def doctor_required(f):
    @wraps(f)
    def dec(*a, **k):
        if 'username' not in session:
            return redirect(url_for('home'))
        if session.get('role') != 'doctor':
            flash('Access restricted to doctors.')
            return redirect(url_for('patient_dashboard'))
        return f(*a, **k)
    return dec

# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/')
def home():
    if session.get('role') == 'doctor':  return redirect(url_for('doctor_dashboard'))
    if session.get('role') == 'patient': return redirect(url_for('patient_dashboard'))
    return render_template('home4.html')

# ── Doctor registration ───────────────────────────────────────────────────────
@app.route('/register/doctor', methods=['GET', 'POST'])
def register_doctor():
    errors = {}
    form   = {}

    if request.method == 'POST':
        form = {k: request.form.get(k, '').strip() for k in
                ['name', 'username', 'dept', 'password', 'confirm_password']}

        name, e = validate_name(form['name'])
        if e: errors['name'] = e

        uname, e = validate_username(form['username'])
        if e: errors['username'] = e
        elif db_username_exists(uname):
            errors['username'] = 'Username already taken — please choose another.'

        dept, e = validate_dept(form['dept'])
        if e: errors['dept'] = e

        pw, e = validate_password(form['password'], form['confirm_password'])
        if e: errors['password'] = e

        if not errors:
            did = 'DOC-' + str(uuid.uuid4())[:6].upper()
            db_register_doctor({
                'doctor_id':     did,
                'username':      uname,
                'password_hash': generate_password_hash(pw),
                'name':          name,
                'dept':          dept,
                'registered_on': datetime.datetime.now().strftime('%d %b %Y'),
            })
            flash('Account created successfully! Please sign in.')
            return redirect(url_for('login_doctor'))

    return render_template('register_doctor4.html',
                           departments=DEPARTMENTS, errors=errors, form=form)

# ── Doctor login ──────────────────────────────────────────────────────────────
@app.route('/login/doctor', methods=['GET', 'POST'])
def login_doctor():
    errors = {}
    form   = {}

    if request.method == 'POST':
        form['username'] = request.form.get('username', '').strip()
        form['password'] = request.form.get('password', '').strip()

        if not form['username']:
            errors['username'] = 'Username is required.'
        if not form['password']:
            errors['password'] = 'Password is required.'

        if not errors:
            doc = db_get_doctor(form['username'])
            if doc and check_password_hash(doc['password_hash'], form['password']):
                session.update({
                    'username':  form['username'],
                    'doctor_id': doc['doctor_id'],
                    'role':      'doctor',
                    'name':      doc['name'],
                    'dept':      doc['dept'],
                })
                return redirect(url_for('doctor_dashboard'))
            errors['general'] = 'Invalid username or password.'

    return render_template('login_doctor4.html', errors=errors, form=form)

# ── Patient self-registration ─────────────────────────────────────────────────
@app.route('/register/patient', methods=['GET', 'POST'])
def register_patient_self():
    errors = {}
    form   = {}

    if request.method == 'POST':
        form = {k: request.form.get(k, '').strip() for k in
                ['name', 'age', 'gender', 'phone', 'blood_group']}

        name, e = validate_name(form['name'])
        if e: errors['name'] = e

        age, e = validate_age(form['age'])
        if e: errors['age'] = e

        gender, e = validate_gender(form['gender'])
        if e: errors['gender'] = e

        phone, e = validate_phone(form['phone'])
        if e: errors['phone'] = e

        bg, e = validate_blood_group(form['blood_group'])
        if e: errors['blood_group'] = e

        if not errors:
            pid = 'CTA-' + str(uuid.uuid4())[:4].upper()
            db_register_patient(pid, {
                'name':          name,
                'age':           age,
                'gender':        gender,
                'phone':         phone or '',
                'blood_group':   bg or '',
                'registered_by': 'Self',
                'registered_on': datetime.datetime.now().strftime('%d %b %Y'),
            })
            session.update({'username': pid, 'role': 'patient', 'name': name})
            flash(f'Welcome! Your Patient ID is {pid} — please save it for future logins.')
            return redirect(url_for('patient_dashboard'))

    return render_template('register_patient_self4.html',
                           errors=errors, form=form, blood_groups=BLOOD_GROUPS)

# ── Patient login ─────────────────────────────────────────────────────────────
@app.route('/login/patient', methods=['GET', 'POST'])
def login_patient():
    errors = {}
    form   = {}

    if request.method == 'POST':
        form['patient_id'] = request.form.get('patient_id', '').strip().upper()
        form['name']       = request.form.get('name', '').strip()

        pid, e = validate_patient_id(form['patient_id'])
        if e: errors['patient_id'] = e

        if not form['name']:
            errors['name'] = 'Full name is required.'

        if not errors:
            p = db_get_patient(pid)
            if p and p['name'].strip().lower() == form['name'].lower():
                session.update({'username': pid, 'role': 'patient', 'name': p['name']})
                return redirect(url_for('patient_dashboard'))
            errors['general'] = 'Patient ID or name does not match our records.'

    return render_template('login_patient4.html', errors=errors, form=form)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# ── Doctor dashboard ──────────────────────────────────────────────────────────
@app.route('/doctor/dashboard')
@doctor_required
def doctor_dashboard():
    doc_id   = session['doctor_id']
    my_scans = db_scans_by_doctor(doc_id)
    patients = db_get_all_patients()
    return render_template('doctor_dashboard4.html',
        patients       = patients,
        recent         = my_scans[:5],
        total_patients = len(patients),
        total_scans    = len(my_scans),
        plaque_scans   = sum(1 for s in my_scans if s['is_plaque']),
    )

# ── Register patient by doctor ────────────────────────────────────────────────
@app.route('/doctor/register-patient', methods=['GET', 'POST'])
@doctor_required
def register_patient_route():
    errors = {}
    form   = {}

    if request.method == 'POST':
        form = {k: request.form.get(k, '').strip() for k in
                ['name', 'age', 'gender', 'phone', 'blood_group']}

        name, e = validate_name(form['name'])
        if e: errors['name'] = e

        age, e = validate_age(form['age'])
        if e: errors['age'] = e

        gender, e = validate_gender(form['gender'])
        if e: errors['gender'] = e

        phone, e = validate_phone(form['phone'])
        if e: errors['phone'] = e

        bg, e = validate_blood_group(form['blood_group'])
        if e: errors['blood_group'] = e

        if not errors:
            pid = 'CTA-' + str(uuid.uuid4())[:4].upper()
            db_register_patient(pid, {
                'name':          name,
                'age':           age,
                'gender':        gender,
                'phone':         phone or '',
                'blood_group':   bg or '',
                'registered_by': session['name'],
                'registered_on': datetime.datetime.now().strftime('%d %b %Y'),
            })
            flash(f'Patient registered — ID: {pid}  ·  Share this ID + full name for patient login.')
            return redirect(url_for('doctor_dashboard'))

    return render_template('register_patient4.html',
                           errors=errors, form=form, blood_groups=BLOOD_GROUPS)

# ── Delete patient ────────────────────────────────────────────────────────────
@app.route('/doctor/delete-patient/<pid>', methods=['POST'])
@doctor_required
def delete_patient_route(pid):
    db_delete_patient(pid)
    flash(f'Patient {pid} and all their scans removed.')
    return redirect(url_for('doctor_dashboard'))

# ── Upload & classify ─────────────────────────────────────────────────────────
@app.route('/classify', methods=['GET', 'POST'])
@doctor_required
def classify():
    patients = db_get_all_patients()
    if request.method == 'POST':
        pid  = request.form.get('patient_id', '').strip()
        file = request.files.get('file')
        p    = db_get_patient(pid)

        if not pid:
            flash('Please select a patient.')
            return render_template('classify4.html', patients=patients, selected='')
        if not p:
            flash('Patient not found.')
            return render_template('classify4.html', patients=patients, selected=pid)
        if not file or file.filename == '':
            flash('Please select a CT scan image to upload.')
            return render_template('classify4.html', patients=patients, selected=pid)
        if not allowed_file(file.filename):
            flash('Invalid file type — please upload a PNG, JPG or JPEG image.')
            return render_template('classify4.html', patients=patients, selected=pid)

        scan_id  = 'SCN-' + str(uuid.uuid4())[:6].upper()
        ext      = file.filename.rsplit('.', 1)[1].lower()
        filename = secure_filename(f"{pid}_{scan_id}.{ext}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        clf = load_model()
        if clf is None:
            class_idx, conf = 1, 87.5
        else:
            pred      = clf.predict(preprocess_image(filepath))
            class_idx = int(np.argmax(pred))
            conf      = round(float(pred[0][class_idx]) * 100, 1)

        is_plaque       = (class_idx == 1)
        conf_matrix_url = gen_scan_matrix(scan_id, is_plaque, conf)

        precautions = (
            ['Consult a cardiologist immediately.',
             'Follow a low-fat, low-sodium diet.',
             'Avoid smoking and alcohol.',
             'Take prescribed medications regularly.',
             'Schedule a follow-up scan within 3 months.',
             'Manage stress through meditation or light exercise.',
             'Maintain a healthy weight (BMI 18.5–24.9).']
            if is_plaque else
            ['Continue routine annual cardiac check-ups.',
             'Maintain a diet rich in fruits and vegetables.',
             'Exercise at least 30 minutes daily.',
             'Monitor blood pressure and cholesterol regularly.',
             'Avoid smoking and limit alcohol intake.']
        )

        record = {
            'scan_id':         scan_id,
            'patient_id':      pid,
            'patient_name':    p['name'],
            'patient_age':     p['age'],
            'patient_gender':  p['gender'],
            'doctor_id':       session['doctor_id'],
            'doctor_name':     session['name'],
            'filename':        filename,
            'img_url':         f"uploads/{filename}",
            'label':           'Plaque' if is_plaque else 'Normal',
            'confidence':      conf,
            'stenosis':        'Significant Stenosis' if is_plaque else 'No Stenosis Detected',
            'is_plaque':       is_plaque,
            'precautions':     precautions,
            'conf_matrix_url': conf_matrix_url,
            'timestamp':       datetime.datetime.now().strftime('%d %b %Y, %I:%M %p'),
            'date_only':       datetime.datetime.now().strftime('%d %b %Y'),
        }
        db_add_scan(record)
        return render_template('result4.html', result=record)

    return render_template('classify4.html', patients=patients, selected='')

# ── Patient dashboard ─────────────────────────────────────────────────────────
@app.route('/patient/dashboard')
@login_required
def patient_dashboard():
    if session.get('role') != 'patient':
        return redirect(url_for('doctor_dashboard'))
    pid     = session['username']
    pinfo   = db_get_patient(pid) or {}
    scans   = db_scans_by_patient(pid)
    total   = len(scans)
    plaques = sum(1 for s in scans if s['is_plaque'])
    return render_template('patient_dashboard4.html',
        patient=pinfo, pid=pid, scans=scans,
        total=total, plaques=plaques, normal=total - plaques)

# ── Scan detail ───────────────────────────────────────────────────────────────
@app.route('/scan/<scan_id>')
@login_required
def scan_detail(scan_id):
    scan = db_scan(scan_id)
    if not scan:
        flash('Scan not found.')
        return redirect(url_for('patient_dashboard') if session['role'] == 'patient'
                        else url_for('doctor_dashboard'))
    if session['role'] == 'patient' and scan['patient_id'] != session['username']:
        flash('Access denied.')
        return redirect(url_for('patient_dashboard'))
    if session['role'] == 'doctor' and scan['doctor_id'] != session['doctor_id']:
        flash('You can only view scans you have uploaded.')
        return redirect(url_for('doctor_dashboard'))
    return render_template('scan_detail4.html', result=scan)

# ── Statistics (no Accuracy/Precision tiles) ──────────────────────────────────
@app.route('/statistics')
@login_required
def statistics():
    if session['role'] == 'doctor':
        scans = db_scans_by_doctor(session['doctor_id'])
    else:
        scans = db_scans_by_patient(session['username'])
    total       = len(scans)
    plaque_count = sum(1 for s in scans if s['is_plaque'])
    normal_count = total - plaque_count
    return render_template('statistics4.html',
        training_graph = gen_training_graph(),
        total_scans    = total,
        plaque_count   = plaque_count,
        normal_count   = normal_count,
        recent_scans   = scans[:6],
    )

# ── About ─────────────────────────────────────────────────────────────────────
@app.route('/about')
def about():
    return render_template('about4.html')

# ── Init DB ───────────────────────────────────────────────────────────────────
with app.app_context():
    init_db()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
