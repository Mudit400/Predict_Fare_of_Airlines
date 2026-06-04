"""
Flight Price Prediction Web Application
========================================
Deployment Target : PythonAnywhere (free tier)
Database          : PythonAnywhere's free MySQL
ML Model          : RandomForestRegressor  (rf_random.pkl)

── LOCAL SETUP ──────────────────────────────────────────────
    pip install -r requirements.txt
    python flight_price_app.py

── PYTHONANYWHERE SETUP ─────────────────────────────────────
    See DEPLOYMENT_GUIDE.md for full step-by-step instructions.
    Set these environment variables in PythonAnywhere's Web tab
    (or via a .env file):

        DB_HOST      = <yourusername>.mysql.pythonanywhere-services.com
        DB_USER      = <yourusername>
        DB_PASSWORD  = <your_mysql_password>
        DB_NAME      = <yourusername>$flight_price_db
        SECRET_KEY   = some-random-secret-string
"""

import os
import warnings
import pickle
import datetime

import pandas as pd
from flask import Flask, render_template_string, request, jsonify

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  — reads from env vars, falls back to local defaults
# ─────────────────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.environ.get("DB_HOST",     "localhost"),
    "user":     os.environ.get("DB_USER",     "root"),
    "password": os.environ.get("DB_PASSWORD", "Mudit@123"),
    "database": os.environ.get("DB_NAME",     "flight_price_db"),
    "port":     int(os.environ.get("DB_PORT", 3306)),
}
SECRET_KEY = os.environ.get("SECRET_KEY", "flight-secret-2024")

# Resolve model path relative to this file so it works everywhere
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "rf_random.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# LABEL ENCODINGS  (must match training)
# ─────────────────────────────────────────────────────────────────────────────
AIRLINE_MAP = {
    "IndiGo": 4, "Air India": 0, "Jet Airways": 5, "SpiceJet": 8,
    "Multiple carriers": 6, "GoAir": 2, "Vistara": 9, "Air Asia": 1,
    "Vistara Premium economy": 10, "Jet Airways Business": 5,
    "Multiple carriers Premium economy": 7, "Trujet": 3,
}
DESTINATION_MAP = {
    "New Delhi": 4, "Banglore": 0, "Cochin": 1, "Kolkata": 3,
    "Delhi": 2, "Hyderabad": 2,
}
STOP_MAP = {
    "non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4,
}
SOURCES = ["Banglore", "Kolkata", "Delhi", "Chennai", "Mumbai"]

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
try:
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)
    MODEL_LOADED = True
except Exception as e:
    MODEL = None
    MODEL_LOADED = False
    print(f"[WARNING] Could not load model: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# DATABASE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def get_db_connection():
    import mysql.connector
    return mysql.connector.connect(**DB_CONFIG)

def init_db():
    conn = get_db_connection()
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INT AUTO_INCREMENT PRIMARY KEY,
            airline         VARCHAR(60),
            source          VARCHAR(60),
            destination     VARCHAR(60),
            dep_time        VARCHAR(10),
            arrival_time    VARCHAR(10),
            duration_hrs    INT,
            duration_mins   INT,
            total_stops     VARCHAR(20),
            journey_date    DATE,
            predicted_price DECIMAL(10,2),
            created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    cur.close()
    conn.close()

def save_prediction(data: dict, price: float):
    conn = get_db_connection()
    cur  = conn.cursor()
    cur.execute("""
        INSERT INTO predictions
          (airline, source, destination, dep_time, arrival_time,
           duration_hrs, duration_mins, total_stops, journey_date, predicted_price)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (
        data["airline"], data["source"], data["destination"],
        data["dep_time"], data["arrival_time"],
        int(data["dur_hours"]), int(data["dur_mins"]),
        data["total_stops"], data["journey_date"], round(price, 2),
    ))
    conn.commit()
    cur.close()
    conn.close()

def get_history(limit=50):
    conn = get_db_connection()
    cur  = conn.cursor(dictionary=True)
    cur.execute(
        "SELECT * FROM predictions ORDER BY created_at DESC LIMIT %s", (limit,)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING  (mirrors notebook preprocessing)
# ─────────────────────────────────────────────────────────────────────────────
def build_features(form: dict) -> pd.DataFrame:
    journey_dt    = datetime.datetime.strptime(form["journey_date"], "%Y-%m-%d")
    dep_h, dep_m  = map(int, form["dep_time"].split(":"))
    arr_h, arr_m  = map(int, form["arrival_time"].split(":"))
    dur_h = int(form["dur_hours"])
    dur_m = int(form["dur_mins"])
    source = form["source"]
    row = {
        "Airline":             AIRLINE_MAP.get(form["airline"], 0),
        "Destination":         DESTINATION_MAP.get(form["destination"], 0),
        "Total_Stops":         STOP_MAP.get(form["total_stops"], 0),
        "Journey_day":         journey_dt.day,
        "Journey_month":       journey_dt.month,
        "Dep_Time_hour":       dep_h,
        "Dep_Time_minute":     dep_m,
        "Arrival_Time_hour":   arr_h,
        "Arrival_Time_minute": arr_m,
        "Duration_hours":      dur_h,
        "Duration_mins":       dur_m,
        "Duration_hour":       dur_h,
        "Duration_minute":     dur_m,
        "Source_Banglore":     int(source == "Banglore"),
        "Source_Kolkata":      int(source == "Kolkata"),
        "Source_Delhi":        int(source == "Delhi"),
        "Source_Chennai":      int(source == "Chennai"),
        "Source_Mumbai":       int(source == "Mumbai"),
    }
    return pd.DataFrame([row])

# ─────────────────────────────────────────────────────────────────────────────
# HTML TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>✈ Flight Price Predictor</title>
<style>
  :root {
    --navy:#0a1628; --blue:#1565c0; --sky:#42a5f5; --teal:#00bcd4;
    --gold:#ffd54f; --white:#ffffff; --light:#e3f2fd;
    --text:#1a237e; --muted:#546e7a; --success:#43a047;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',system-ui,sans-serif;
       background:linear-gradient(135deg,#0a1628 0%,#1565c0 50%,#0d47a1 100%);
       min-height:100vh;color:var(--text)}
  nav{background:rgba(255,255,255,.08);backdrop-filter:blur(12px);
      border-bottom:1px solid rgba(255,255,255,.15);padding:14px 30px;
      display:flex;align-items:center;justify-content:space-between;
      position:sticky;top:0;z-index:100}
  .brand{color:#fff;font-size:1.4rem;font-weight:700;letter-spacing:1px}
  .brand span{color:var(--gold)}
  .nav-links a{color:rgba(255,255,255,.85);text-decoration:none;
               margin-left:24px;font-size:.95rem;transition:color .2s}
  .nav-links a:hover{color:var(--gold)}
  .hero{text-align:center;padding:50px 20px 20px;color:#fff}
  .hero h1{font-size:2.6rem;font-weight:800;line-height:1.2}
  .hero h1 span{color:var(--gold)}
  .hero p{margin-top:10px;color:rgba(255,255,255,.75);font-size:1.1rem}
  .container{max-width:1100px;margin:0 auto;padding:20px}
  .tabs{display:flex;gap:6px;background:rgba(255,255,255,.1);
        border-radius:12px;padding:6px;margin-bottom:28px}
  .tab-btn{flex:1;padding:10px;background:transparent;border:none;
           border-radius:8px;color:rgba(255,255,255,.7);font-size:.95rem;
           cursor:pointer;transition:all .25s}
  .tab-btn.active{background:#fff;color:var(--navy);font-weight:700;
                  box-shadow:0 2px 10px rgba(0,0,0,.2)}
  .tab-content{display:none}
  .tab-content.active{display:block}
  .card{background:#fff;border-radius:20px;padding:32px;
        box-shadow:0 8px 40px rgba(0,0,0,.18)}
  .card h2{color:var(--navy);font-size:1.3rem;margin-bottom:24px}
  .form-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:18px}
  .form-group{display:flex;flex-direction:column;gap:6px}
  .form-group label{font-size:.82rem;font-weight:600;color:var(--muted);
                    text-transform:uppercase;letter-spacing:.5px}
  .form-group input,.form-group select{padding:10px 14px;
    border:1.5px solid #cfd8dc;border-radius:10px;font-size:.95rem;
    color:var(--navy);transition:border-color .2s,box-shadow .2s;background:#f9fbff}
  .form-group input:focus,.form-group select:focus{outline:none;
    border-color:var(--sky);box-shadow:0 0 0 3px rgba(66,165,245,.18);background:#fff}
  .duration-row{display:flex;gap:10px}
  .duration-row input{flex:1}
  .btn-predict{margin-top:28px;width:100%;padding:15px;
    background:linear-gradient(135deg,var(--blue),var(--teal));
    color:#fff;border:none;border-radius:12px;font-size:1.1rem;
    font-weight:700;cursor:pointer;letter-spacing:.5px;
    transition:transform .15s,box-shadow .15s;
    box-shadow:0 4px 16px rgba(21,101,192,.35)}
  .btn-predict:hover{transform:translateY(-2px);box-shadow:0 6px 22px rgba(21,101,192,.5)}
  .btn-predict:disabled{opacity:.6;cursor:not-allowed;transform:none}
  .result-card{display:none;margin-top:28px;
    background:linear-gradient(135deg,#e3f2fd,#e0f7fa);
    border-radius:16px;padding:26px 30px;border:1.5px solid var(--sky);
    animation:fadeIn .4s ease}
  @keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
  .result-card.show{display:block}
  .result-label{font-size:.85rem;color:var(--muted);font-weight:600;text-transform:uppercase}
  .result-price{font-size:3rem;font-weight:800;color:var(--blue);line-height:1.1}
  .result-price sup{font-size:1.4rem;vertical-align:super}
  .result-meta{margin-top:10px;font-size:.9rem;color:var(--muted)}
  .saved-badge{display:inline-block;background:var(--success);color:#fff;
               font-size:.78rem;font-weight:700;padding:3px 10px;
               border-radius:20px;margin-left:10px}
  .table-wrap{overflow-x:auto;border-radius:14px}
  table{width:100%;border-collapse:collapse;font-size:.88rem}
  thead th{background:var(--navy);color:#fff;padding:12px 14px;text-align:left;font-weight:600}
  tbody tr{border-bottom:1px solid #e8edf2;transition:background .15s}
  tbody tr:hover{background:#f0f7ff}
  tbody td{padding:11px 14px;color:var(--text)}
  .price-cell{font-weight:700;color:var(--blue)}
  .badge{display:inline-block;padding:2px 9px;border-radius:20px;font-size:.78rem;font-weight:700}
  .badge-stop0{background:#e8f5e9;color:#2e7d32}
  .badge-stop1{background:#fff8e1;color:#f57f17}
  .badge-stop2{background:#fce4ec;color:#c62828}
  .stats-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));
              gap:16px;margin-bottom:24px}
  .stat-card{background:linear-gradient(135deg,#1565c0,#0d47a1);
             border-radius:14px;padding:20px 22px;color:#fff}
  .stat-card .st-label{font-size:.78rem;opacity:.75;text-transform:uppercase}
  .stat-card .st-val{font-size:2rem;font-weight:800;margin-top:4px}
  .db-banner{border-radius:10px;padding:10px 16px;font-size:.88rem;
             margin-bottom:18px;display:flex;align-items:center;gap:10px}
  .db-ok{background:#e8f5e9;color:#1b5e20;border:1px solid #a5d6a7}
  .db-fail{background:#fce4ec;color:#880e4f;border:1px solid #ef9a9a}
  .loader{display:none;text-align:center;padding:14px}
  .spinner{border:4px solid #e3f2fd;border-top:4px solid var(--blue);
           border-radius:50%;width:36px;height:36px;
           animation:spin .7s linear infinite;margin:0 auto}
  @keyframes spin{to{transform:rotate(360deg)}}
  @media(max-width:600px){
    .hero h1{font-size:1.8rem}
    .card{padding:20px}
    .form-grid{grid-template-columns:1fr}
  }
</style>
</head>
<body>
<nav>
  <div class="brand">✈ <span>SkyFare</span> AI</div>
  <div class="nav-links">
    <a href="#" onclick="showTab('predict')">Predict</a>
    <a href="#" onclick="showTab('history')">History</a>
    <a href="#" onclick="showTab('about')">About</a>
  </div>
</nav>
<div class="hero">
  <h1>Flight Price <span>Prediction</span></h1>
  <p>Powered by Random Forest · Instant estimates · MySQL-backed history</p>
</div>
<div class="container">
  <div class="tabs">
    <button class="tab-btn active" id="tab-predict" onclick="showTab('predict')">🔮 Predict Price</button>
    <button class="tab-btn"        id="tab-history" onclick="showTab('history')">📋 History</button>
    <button class="tab-btn"        id="tab-about"   onclick="showTab('about')">ℹ️ About</button>
  </div>

  <!-- PREDICT TAB -->
  <div class="tab-content active" id="content-predict">
    <div class="card">
      <h2>Enter Flight Details</h2>
      <div class="db-banner {% if db_ok %}db-ok{% else %}db-fail{% endif %}">
        {% if db_ok %}✅ MySQL connected — predictions saved to <strong>{{ db_info }}</strong>
        {% else %}⚠️ MySQL not connected ({{ db_err }}) — predictions will not be saved{% endif %}
      </div>
      <form id="predictForm" onsubmit="submitPrediction(event)">
        <div class="form-grid">
          <div class="form-group">
            <label>Airline</label>
            <select name="airline" required>
              <option value="">-- Select Airline --</option>
              {% for a in airlines %}<option value="{{a}}">{{a}}</option>{% endfor %}
            </select>
          </div>
          <div class="form-group">
            <label>Source City</label>
            <select name="source" required>
              <option value="">-- Select Source --</option>
              {% for s in sources %}<option value="{{s}}">{{s}}</option>{% endfor %}
            </select>
          </div>
          <div class="form-group">
            <label>Destination City</label>
            <select name="destination" required>
              <option value="">-- Select Destination --</option>
              {% for d in destinations %}<option value="{{d}}">{{d}}</option>{% endfor %}
            </select>
          </div>
          <div class="form-group">
            <label>Journey Date</label>
            <input type="date" name="journey_date" required min="{{ today }}" value="{{ today }}">
          </div>
          <div class="form-group">
            <label>Departure Time</label>
            <input type="time" name="dep_time" required value="10:00">
          </div>
          <div class="form-group">
            <label>Arrival Time</label>
            <input type="time" name="arrival_time" required value="13:00">
          </div>
          <div class="form-group">
            <label>Total Stops</label>
            <select name="total_stops" required>
              {% for stop in stops %}<option value="{{stop}}">{{stop}}</option>{% endfor %}
            </select>
          </div>
          <div class="form-group">
            <label>Flight Duration</label>
            <div class="duration-row">
              <input type="number" name="dur_hours" placeholder="Hrs" min="0" max="48" value="3" required>
              <input type="number" name="dur_mins"  placeholder="Mins" min="0" max="59" value="0" required>
            </div>
          </div>
        </div>
        <button type="submit" class="btn-predict">🚀 Predict Price</button>
      </form>
      <div class="loader" id="loader">
        <div class="spinner"></div>
        <p style="margin-top:10px;color:var(--muted)">Calculating fare...</p>
      </div>
      <div class="result-card" id="resultCard">
        <div class="result-label">Predicted Ticket Price</div>
        <div class="result-price"><sup>₹</sup><span id="resultPrice">—</span></div>
        <div class="result-meta" id="resultMeta"></div>
      </div>
    </div>
  </div>

  <!-- HISTORY TAB -->
  <div class="tab-content" id="content-history">
    <div class="card">
      <h2>Prediction History</h2>
      {% if not db_ok %}
      <div class="db-banner db-fail">⚠️ MySQL not connected — no history available.</div>
      {% else %}
      <div class="stats-grid">
        <div class="stat-card"><div class="st-label">Total Predictions</div><div class="st-val" id="statTotal">—</div></div>
        <div class="stat-card" style="background:linear-gradient(135deg,#00838f,#006064)"><div class="st-label">Average Price</div><div class="st-val" id="statAvg">—</div></div>
        <div class="stat-card" style="background:linear-gradient(135deg,#2e7d32,#1b5e20)"><div class="st-label">Lowest Predicted</div><div class="st-val" id="statMin">—</div></div>
        <div class="stat-card" style="background:linear-gradient(135deg,#b71c1c,#7f0000)"><div class="st-label">Highest Predicted</div><div class="st-val" id="statMax">—</div></div>
      </div>
      <div style="display:flex;justify-content:flex-end;margin-bottom:14px">
        <button onclick="loadHistory()" style="background:var(--blue);color:#fff;border:none;
          padding:9px 20px;border-radius:8px;cursor:pointer;font-size:.9rem">🔄 Refresh</button>
      </div>
      <div class="table-wrap">
        <table id="historyTable">
          <thead>
            <tr><th>#</th><th>Airline</th><th>Route</th><th>Date</th>
                <th>Stops</th><th>Predicted Price (₹)</th><th>Saved At</th></tr>
          </thead>
          <tbody id="historyBody">
            <tr><td colspan="7" style="text-align:center;padding:30px;color:var(--muted)">Loading…</td></tr>
          </tbody>
        </table>
      </div>
      {% endif %}
    </div>
  </div>

  <!-- ABOUT TAB -->
  <div class="tab-content" id="content-about">
    <div class="card">
      <h2>About This Application</h2>
      <div style="line-height:1.8;color:var(--muted);max-width:700px">
        <p><strong style="color:var(--navy)">Model:</strong> RandomForestRegressor trained on Indian flight data (2019), hyperparameter-tuned via RandomizedSearchCV.</p><br>
        <p><strong style="color:var(--navy)">18 Features:</strong> Airline · Source (one-hot) · Destination · Total Stops · Journey Day &amp; Month · Departure / Arrival Hour &amp; Minute · Duration Hours &amp; Minutes.</p><br>
        <p><strong style="color:var(--navy)">Stack:</strong> Python · Flask · scikit-learn · MySQL · mysql-connector-python · Pandas · Vanilla JS</p><br>
        <p><strong style="color:var(--navy)">Dataset:</strong> Kaggle — "Flight Price Prediction" · ~10,000 rows · Indian domestic routes 2019.</p>
      </div>
    </div>
  </div>
</div>

<script>
function showTab(name){
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c=>c.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  document.getElementById('content-'+name).classList.add('active');
  if(name==='history') loadHistory();
}
function submitPrediction(e){
  e.preventDefault();
  document.getElementById('resultCard').classList.remove('show');
  document.getElementById('loader').style.display='block';
  document.querySelector('.btn-predict').disabled=true;
  fetch('/predict',{method:'POST',body:new FormData(document.getElementById('predictForm'))})
    .then(r=>r.json()).then(data=>{
      document.getElementById('loader').style.display='none';
      document.querySelector('.btn-predict').disabled=false;
      if(data.error){alert('Error: '+data.error);return;}
      document.getElementById('resultPrice').textContent=
        Number(data.price).toLocaleString('en-IN',{maximumFractionDigits:0});
      document.getElementById('resultMeta').innerHTML=
        `<b>${data.airline}</b> &nbsp;|&nbsp; ${data.source} → ${data.destination}`+
        ` &nbsp;|&nbsp; ${data.journey_date} &nbsp;|&nbsp; ${data.total_stops}`+
        (data.saved
          ?'<span class="saved-badge">✓ Saved to DB</span>'
          :'<span class="saved-badge" style="background:#e53935">DB not saved</span>');
      document.getElementById('resultCard').classList.add('show');
    }).catch(err=>{
      document.getElementById('loader').style.display='none';
      document.querySelector('.btn-predict').disabled=false;
      alert('Network error: '+err);
    });
}
function loadHistory(){
  fetch('/history').then(r=>r.json()).then(data=>{
    const tbody=document.getElementById('historyBody');
    if(!data.rows||data.rows.length===0){
      tbody.innerHTML='<tr><td colspan="7" style="text-align:center;padding:30px;color:var(--muted)">No predictions yet.</td></tr>';
      return;
    }
    tbody.innerHTML=data.rows.map((r,i)=>{
      const sc=r.total_stops==='non-stop'?'badge-stop0':r.total_stops==='1 stop'?'badge-stop1':'badge-stop2';
      return `<tr><td>${i+1}</td><td>${r.airline}</td><td>${r.source} → ${r.destination}</td>
        <td>${r.journey_date}</td><td><span class="badge ${sc}">${r.total_stops}</span></td>
        <td class="price-cell">₹${Number(r.predicted_price).toLocaleString('en-IN')}</td>
        <td>${new Date(r.created_at).toLocaleString('en-IN')}</td></tr>`;
    }).join('');
    const prices=data.rows.map(r=>parseFloat(r.predicted_price));
    const fmt=v=>'₹'+Math.round(v).toLocaleString('en-IN');
    document.getElementById('statTotal').textContent=prices.length;
    document.getElementById('statAvg').textContent=fmt(prices.reduce((a,b)=>a+b,0)/prices.length);
    document.getElementById('statMin').textContent=fmt(Math.min(...prices));
    document.getElementById('statMax').textContent=fmt(Math.max(...prices));
  });
}
window.addEventListener('load',()=>{ {% if db_ok %}loadHistory();{% endif %} });
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = SECRET_KEY

try:
    init_db()
    DB_OK   = True
    DB_ERR  = ""
    DB_INFO = f"{DB_CONFIG['database']}@{DB_CONFIG['host']}"
except Exception as e:
    DB_OK   = False
    DB_ERR  = str(e)
    DB_INFO = ""
    print(f"[WARNING] DB init failed: {e}")


@app.route("/")
def index():
    return render_template_string(HTML,
        airlines     = sorted(AIRLINE_MAP.keys()),
        sources      = SOURCES,
        destinations = sorted(DESTINATION_MAP.keys()),
        stops        = list(STOP_MAP.keys()),
        today        = datetime.date.today().isoformat(),
        db_ok        = DB_OK,
        db_err       = DB_ERR,
        db_info      = DB_INFO,
    )

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Check MODEL_PATH."})
    try:
        form  = request.form.to_dict()
        price = float(MODEL.predict(build_features(form))[0])
        saved = False
        if DB_OK:
            try:
                save_prediction(form, price)
                saved = True
            except Exception as db_e:
                print(f"[DB SAVE ERROR] {db_e}")
        return jsonify({
            "price": round(price, 2), "saved": saved,
            "airline": form.get("airline"), "source": form.get("source"),
            "destination": form.get("destination"),
            "journey_date": form.get("journey_date"),
            "total_stops": form.get("total_stops"),
        })
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/history")
def history():
    if not DB_OK:
        return jsonify({"error": "DB not connected", "rows": []})
    try:
        rows = get_history(50)
        for r in rows:
            if isinstance(r.get("journey_date"), datetime.date):
                r["journey_date"] = r["journey_date"].isoformat()
            if isinstance(r.get("created_at"), datetime.datetime):
                r["created_at"] = r["created_at"].isoformat()
        return jsonify({"rows": rows})
    except Exception as e:
        return jsonify({"error": str(e), "rows": []})


if __name__ == "__main__":
    print("=" * 60)
    print("  ✈  Flight Price Prediction App")
    print("=" * 60)
    print(f"  Model : {'✅ Loaded' if MODEL_LOADED else '❌ NOT loaded'}")
    print(f"  MySQL : {'✅ ' + DB_INFO if DB_OK else '❌ ' + DB_ERR}")
    print(f"  URL   : http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, port=5000)
