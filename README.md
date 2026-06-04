# ✈️ SkyFare AI — Flight Price Prediction

> **Powered by Random Forest · Instant estimates · MySQL-backed history**

A full-stack machine learning web application that predicts Indian domestic flight prices in real time. Built with Flask, scikit-learn, and MySQL — deployable locally or on PythonAnywhere.

---

## 🚀 Features

- **Instant price predictions** using a RandomForestRegressor trained on ~10,000 Indian domestic flight records
- **18 engineered features** — Airline, Source (one-hot encoded), Destination, Total Stops, Journey Date, Departure/Arrival time, Duration
- **MySQL-backed history** — every prediction is auto-saved to a `predictions` table with timestamps
- **Prediction History dashboard** — view total count, average, min, and max predicted fares
- **Responsive UI** — dark navy/blue gradient design with tab navigation (Predict · History · About)
- **PythonAnywhere ready** — environment-variable-based config for zero-friction cloud deployment

---

## 🗂️ Project Structure

```
flight-price-prediction/
│
├── flight_price_app.py          # Flask app — routes, feature engineering, DB helpers
├── rf_random.pkl                # Trained RandomForestRegressor model
├── flight_prediction_shan_singh.ipynb  # EDA, preprocessing & model training notebook
├── Data_Train.xlsx              # Training dataset (~10,000 rows, Indian flights 2019)
├── Test_set.xlsx                # Held-out test set
└── README.md
```

---

## 🧠 Model Details

| Attribute | Value |
|---|---|
| Algorithm | `RandomForestRegressor` |
| Tuning | `RandomizedSearchCV` |
| Dataset | Kaggle — "Flight Price Prediction" (Indian domestic, 2019) |
| Training rows | ~10,000 |
| Input features | 18 |

**Features used:**
`Airline` · `Destination` · `Total_Stops` · `Journey_day` · `Journey_month` · `Dep_Time_hour` · `Dep_Time_minute` · `Arrival_Time_hour` · `Arrival_Time_minute` · `Duration_hours` · `Duration_mins` · `Source_Banglore` · `Source_Kolkata` · `Source_Delhi` · `Source_Chennai` · `Source_Mumbai`

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3, Flask |
| ML | scikit-learn, pandas |
| Database | MySQL, mysql-connector-python |
| Frontend | Vanilla JS, HTML/CSS (inline template) |
| Deployment | PythonAnywhere (free tier) |

---

## ⚙️ Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/flight-price-prediction.git
cd flight-price-prediction
```

### 2. Install dependencies
```bash
pip install flask scikit-learn pandas mysql-connector-python
```

### 3. Set up MySQL
```sql
CREATE DATABASE flight_price_db;
```
> The app auto-creates the `predictions` table on first run.

### 4. Configure environment variables (optional)
```bash
export DB_HOST=localhost
export DB_USER=root
export DB_PASSWORD=your_password
export DB_NAME=flight_price_db
export SECRET_KEY=some-random-string
```
Or let it fall back to the defaults in `flight_price_app.py`.

### 5. Run the app
```bash
python flight_price_app.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## ☁️ PythonAnywhere Deployment

1. Upload all project files via the PythonAnywhere **Files** tab.
2. Create a MySQL database from the **Databases** tab. Note your credentials.
3. In the **Web** tab, set these environment variables:

| Variable | Value |
|---|---|
| `DB_HOST` | `<yourusername>.mysql.pythonanywhere-services.com` |
| `DB_USER` | `<yourusername>` |
| `DB_PASSWORD` | your MySQL password |
| `DB_NAME` | `<yourusername>$flight_price_db` |
| `SECRET_KEY` | any random string |

4. Point the WSGI file to `flight_price_app.py` and reload the web app.

---

## 🗄️ Database Schema

```sql
CREATE TABLE predictions (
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
);
```

**Sample records:**

| Airline | Route | Stops | Predicted Price (₹) |
|---|---|---|---|
| IndiGo | Mumbai → Kolkata | non-stop | 4,478.87 |
| SpiceJet | Mumbai → Delhi | 4 stops | 10,827.92 |
| Vistara Premium economy | Delhi → Hyderabad | non-stop | 7,360.91 |
| Trujet | Banglore → Cochin | 4 stops | 4,821.99 |
| IndiGo | Chennai → Banglore | 3 stops | 5,769.86 |

---

## ✈️ Supported Airlines & Routes

**Airlines:** IndiGo, Air India, Jet Airways, SpiceJet, Multiple carriers, GoAir, Vistara, Air Asia, Vistara Premium economy, Trujet

**Source cities:** Banglore, Kolkata, Delhi, Chennai, Mumbai

**Destination cities:** New Delhi, Banglore, Cochin, Kolkata, Delhi, Hyderabad

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main web UI |
| `POST` | `/predict` | Returns predicted price as JSON |
| `GET` | `/history` | Returns last 50 predictions from DB |

### `/predict` — request body (form data)

```
airline, source, destination, journey_date,
dep_time, arrival_time, total_stops, dur_hours, dur_mins
```

### `/predict` — response
```json
{
  "price": 5769.86,
  "saved": true,
  "airline": "IndiGo",
  "source": "Chennai",
  "destination": "Banglore",
  "journey_date": "2026-06-05",
  "total_stops": "3 stops"
}
```

---

## 📓 Notebook

`flight_prediction_shan_singh.ipynb` covers:
- Exploratory Data Analysis (EDA)
- Feature engineering & label encoding
- Model training with `RandomForestRegressor`
- Hyperparameter tuning via `RandomizedSearchCV`
- Model export with `pickle`

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

**Shan Singh**  
Built as a data science end-to-end project — from raw Kaggle data to a deployed, database-connected web app.
