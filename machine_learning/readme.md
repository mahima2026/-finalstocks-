Perfect. I’ll give you **exact step-by-step instructions** to run the
**FULL MULTI-STOCK + CALIBRATION SYSTEM** safely.

We assume you’re using Mac (based on earlier logs), but this works the same on Windows.

---

# 🧱 STEP 1 — Create Project Folder

Open Terminal:

```bash
mkdir nse_ml_system
cd nse_ml_system
```

---

# 🐍 STEP 2 — Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

If activation works, you’ll see:

```
(venv)
```

---

# 📦 STEP 3 — Install Required Packages

```bash
pip install yfinance pandas numpy lightgbm scikit-learn joblib
```

If LightGBM fails on Mac M-series:

```bash
brew install libomp
pip install lightgbm
```

---

# 📄 STEP 4 — Create the Script File

Create file:

```bash
touch ml_system.py
```

Open it in VS Code or editor:

```bash
code ml_system.py
```

Paste the **FULL MULTI-STOCK + CALIBRATION SYSTEM** code into this file.

Save it.

---

# ▶ STEP 5 — Run the Script

In terminal:

```bash
python ml_system.py
```

You’ll see:

```
1 - Train All
2 - Paper Trade All
3 - Evaluate + Calibration Report
Select option:
```

---

# 🔹 HOW TO USE THE SYSTEM PROPERLY

---

## 🟢 FIRST TIME → Train Models

Type:

```
1
```

This will:

* Fetch 3 years data
* Train models for RELIANCE, TCS, INFY
* Save models inside:

```
models/
```

Example:

```
models/RELIANCE_v1.pkl
```

Only train once per month.

---

## 🟡 DAILY → Paper Trade

Run again:

```bash
python ml_system.py
```

Select:

```
2
```

This will:

* Use saved model
* Predict today
* Log predictions to:

```
logs/paper_trades.csv
```

No real money involved.

---

## 🔵 AFTER 10–20 DAYS → Evaluate

Run:

```
3
```

It will:

* Check if TP or SL hit
* Update outcomes
* Generate:

```
Win Rate
Brier Score
Calibration Table
```

---

# 📊 WHAT GOOD OUTPUT LOOKS LIKE

```
Trades Evaluated : 60
Win Rate         : 58.33%
Brier Score      : 0.17
```

Calibration table should show:

Predicted ≈ Actual

Example:

| Prob Bin | Avg Pred | Actual |
| -------- | -------- | ------ |
| 0.5–0.6  | 0.56     | 0.54   |
| 0.6–0.7  | 0.63     | 0.61   |

If predicted 0.63 → actual ~0.62 → GOOD calibration.

---

# 🚨 VERY IMPORTANT

You must:

* Run paper mode daily
* Collect at least 50 completed trades
* Do NOT modify model during testing
* Use same model for paper & production

Production must match paper exactly.

---

# 📁 What Your Folder Should Look Like

After running:

```
nse_ml_system/
│
├── ml_system.py
├── models/
│   ├── RELIANCE_v1.pkl
│   ├── TCS_v1.pkl
│
├── logs/
│   ├── paper_trades.csv
│   ├── evaluated_trades.csv
```

---

# 🧠 Common Mistakes

❌ Retraining daily
❌ Changing TP/SL mid test
❌ Adding indicators during dry run
❌ Judging after 5 trades

Minimum:

50 evaluated trades.

---

# 🎯 Workflow Summary

| Phase           | Action               |
| --------------- | -------------------- |
| Month Start     | Train                |
| Daily           | Paper Trade          |
| After 2–4 weeks | Evaluate             |
| If stable       | Deploy small capital |

---

# 🔥 If You Want Next

I can now help you:

1️⃣ Automate daily execution (cron job)
2️⃣ Add ranked trade table
3️⃣ Add portfolio-level risk monitor
4️⃣ Convert into full professional dashboard

Tell me your next step.
