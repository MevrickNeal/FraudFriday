# Friday Fraud: Master Codebase & Architecture Explanation

This document serves as a master guide to the "Friday Fraud" project, breaking down the folder structure, explaining how the components connect, and providing an in-depth, easy-to-understand walkthrough of the core backend application (`app.py`).

---

## 📂 Complete Folder Map

Here is the overall structure of the `C:\Users\Lian Mollick\Desktop\friday fraud` directory and what each important file/folder does:

```text
friday fraud/
│
├── backend/
│   └── app.py                  <-- The core server logic! Handles requests, runs AI models, and makes decisions.
│
├── frontend/
│   ├── app.js                  <-- The logic for the web dashboard (updating charts, sending API requests).
│   └── index.html              <-- The structure and design (UI) of the web dashboard.
│
├── models/                     <-- Contains the Machine Learning AI architecture.
│   ├── generative.py           <-- Code for the Variational Autoencoder (VAE) that detects unseen anomalies.
│   ├── ensemble.py             <-- Code for the Hybrid XGBoost classifier that predicts standard fraud.
│   └── artifacts/              <-- Hidden folder containing the saved "brains" of the trained AI models (e.g., .pth, .pkl files) and the sandbox test database.
│
├── data/                       <-- Stores raw or processed datasets used for training.
│
├── data_pipeline.py            <-- Script used to clean and prepare data before feeding it to the AI.
├── train_engine.py             <-- The script used to originally train the AI models.
├── Research_Final_Metrics.py   <-- Script used to evaluate how well the AI models performed.
├── run.bat                     <-- A simple 1-click file to start the application.
├── setup.bat                   <-- A 1-click file to install all necessary dependencies.
└── README.md                   <-- High-level overview of the project for developers.
```

---

## 🧠 How the System Connects (The Big Picture)

To understand how the system works, follow a single transaction:

1. **The User Interface (`frontend/app.js` & `index.html`)**: You select a "Card Profile" (e.g., Normal, Stolen, VPN Anomaly) on the website and click "Authorize Payment". The frontend sends a request (a "POST" request) over the network to the Backend.
2. **The Gateway (`backend/app.py`)**: The backend receives the transaction amount and the card details. It acts as the central brain.
3. **The Data Lookup**: The backend looks inside the `sandbox_database.json` (inside `models/artifacts/`) to fetch the historical data and features for that specific credit card.
4. **The AI Evaluation**: The backend passes the data into two AI models:
   - **The VAE Model** checks for "weirdness" (Anomaly Score).
   - **The Ensemble Model** checks for known fraud patterns (Fraud Probability).
5. **The Decision**: Based on the scores and business rules (e.g., amounts over $5000), `app.py` decides if the payment is *Approved*, *Declined*, or needs *Verification*.
6. **The Response**: The backend sends the decision back to `frontend/app.js`, which then updates the animated charts, dials, and transaction feed on your screen.

---

## 🔍 Deep Dive: `backend/app.py` Explained

The `app.py` file is the most important file in the system. It connects the frontend to the AI models. Let's break down its code in simple English.

### 1. Setup and Loading the Brains
At the very top of the file, the code imports tools like `FastAPI` (a web framework) and `torch` (for AI math). 
When the server starts, it immediately loads the pre-trained AI "artifacts" from the `models/artifacts` folder. Think of this as waking up the AI and giving it its memory:
- **`vae_model`**: Loads the anomaly detector.
- **`ensemble_model`**: Loads the fraud predictor.
- **`feature_scaler`**: A tool that normalizes data (e.g., shrinking large numbers so the AI doesn't get confused).
- **`sandbox_db`**: A mini-database holding the test credit card profiles.

### 2. The `/api/sandbox/profiles` Endpoint
This is a simple "GET" route. When the frontend website first loads, it asks the backend: *"What test profiles do you have available?"*
This function looks at the `sandbox_db`, grabs names like "Standard Fraud" or "Synthetic Identity", attaches a human-readable description, and sends the list to the frontend to populate the dropdown menu.

### 3. The Core Logic: `/api/process_payment`
This is the heart of the application. When you click "Authorize Payment", this function runs. Here is what happens step-by-step:

* **Step A: Find the Card**
  It searches the `sandbox_db` for the submitted `card_number`. If it can't find it, it throws an error.

* **Step B: VAE Anomaly Detection**
  It takes the raw data of the card, scales it using the `feature_scaler`, and feeds it into the `vae_model`. The VAE tries to reconstruct the normal pattern. The difference between the actual pattern and the reconstructed pattern becomes the `anomaly_score`. A high score means the transaction looks very weird.

* **Step C: Ensemble Fraud Prediction**
  It feeds the card's features into the `ensemble_model` (XGBoost) to get a `fraud_prob` (Probability of Fraud), which is a number from 0 to 1 based on known bad patterns.

* **Step D: Hardcoded Business Rules (Overrides)**
  AI isn't perfect, so banks use hardcoded rules to override the AI when necessary. The code manually adjusts the risk scores based on the card type and transaction amount:
  - If the amount is over $5000, it forces the risk scores to be very high.
  - If the card profile is known to be bad (e.g., Velocity Attack, VPN Anomaly), it forces the risk scores high.
  - If the card profile is 'Normal', it forces the risk scores low.

* **Step E: The Final Decision & Our Custom Status Logic**
  It calculates a `final_risk` by blending the VAE and Ensemble scores (50/50 split).
  ```python
  if final_risk > 0.6:
      tx_status = "Verification Required" if profile['type'] == 'Normal' else "Declined"
  else:
      tx_status = "Approved"
  ```
  - If the risk is low (under 0.6), the payment is **Approved**.
  - If the risk is high (over 0.6) AND the card is just a "Normal" card trying to make a huge purchase (over $5000), it asks for **Verification Required**.
  - If the risk is high (over 0.6) and it's ANY type of bad card (Stolen, Synthetic, etc.), it kills the transaction instantly with **Declined**.

* **Step F: SHAP Values (Explainability)**
  It builds a `base_shap` dictionary. SHAP values tell the user *why* the AI made its decision (e.g., "The IP Address Risk contributed +65% to the fraud score"). The backend sends these numbers back so the frontend can draw the bar chart.

* **Step G: Saving History**
  It packages all the final math, scores, and decisions into a `result` dictionary, saves it to a temporary `history` list, and sends it back to the frontend to update the UI dials.

### 4. Serving the Website
At the very bottom of the file (`app.mount('/', ...)`), it tells the server: *"If someone visits the main IP address in their browser, serve them the files inside the `frontend` folder."* This is what allows you to see the website!
