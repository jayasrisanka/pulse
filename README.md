# Pulse: recovery coaching and activity recognition from wearable data

Pulse does two things a fitness watch should do well. It **recognizes what you're doing** from raw motion sensors, using a deep-learning model that runs in real time and counts your reps. It also **tells you how hard to train today**: it scores readiness against your own baseline, forecasts tomorrow, estimates your 7-day injury risk, warns of illness before symptoms show, and has Claude explain the plan in plain English.

Everything runs on built-in simulators of watch sensor data and of athletes' training and physiology, so the full system works out of the box with no personal data.

![Today view](docs/screenshots/today-sam.png)

## Results

All results are on people and athletes the models never saw during training.

**Activity recognition** (8 activities, 8 unseen people, 7,296 windows of 2.56 s)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Hand-crafted features + gradient boosting | 91.9% | 0.919 |
| 1D CNN, no augmentation | 90.1% | |
| **1D CNN + sensor-orientation augmentation** | **95.1%** | **0.952** |

- **Whole workouts:** labelling each second gets 93.9% right from raw window predictions and **96.0%** after HMM smoothing (30 multi-activity workouts).
- **Rep counting:** off by **0.5 reps** on average, with all 120 test sets within ±1 rep (squats, push-ups, jumping jacks).
- **Speed:** 0.19 ms per prediction window on one CPU core; the model has 72k parameters.

**Recovery models** (trained on 400 simulated athletes × 240 days, tested on 100 others)

| Task | Pulse | Baseline |
| --- | --- | --- |
| Tomorrow's readiness, mean error (0–100 scale) | **8.8 points** | 22.3 ("same as today"), 17.0 (7-day average) |
| 80% forecast range contains the actual value | 78.6% | target 80% |
| 7-day injury risk, ROC-AUC | **0.75** | 0.62 (acute:chronic load ratio alone) |
| 7-day injury risk, riskiest 10% of days | **4.7×** the average risk | |
| Illness flagged before symptoms | **51%** at 0.95 false alarms per athlete-month | threshold sweep on the Model report page |

> All data is simulated. Real sensors and real bodies are noisier, so real-world accuracy would be lower. The project is about the system and the evaluation method, not the headline numbers. Injury and illness prediction are hard in real life too. Pulse treats them as risk ranking and early warning, not diagnosis.

## What it does

### Today: readiness, plan and coach
- **Readiness (0–100)** compares this morning's heart-rate variability (HRV), resting heart rate and sleep with *your own* last 28 days. Each driver shows how many points it adds or removes.
- **Plan for today.** Rest, easy, planned and hard options are each scored by a forecast of tomorrow's readiness (with an 80% range), the training-load ratio afterwards, and 7-day injury risk. Pulse recommends the most training that passes all three checks. When the planned session is too much, it searches for a shorter version that fits, e.g. "Ride 101 min @ RPE 7 instead of 202 min @ RPE 8".
- **Illness early warning.** It flags when resting HR is up and HRV is down over two mornings and a hard session doesn't explain it.
- **Injury risk** comes from an interpretable logistic model. It shows what is pushing risk up, e.g. "A sharp jump in training load (ACWR above 1.3)".
- **AI coach.** Claude turns the day's numbers into a short plan: Today, Why, Plan and Watch for. It is told to use only Pulse's numbers and never to change the recommendation. Without an API key, an offline template writes the same sections.

Five demo athletes each show a different situation:

| Athlete | Situation | What Pulse sees |
| --- | --- | --- |
| Maya | Marathon build | Readiness 89; recommends the planned 139-minute long run |
| Dev | Strength and HIIT | 4.5 h of sleep; suggests a shorter session |
| Sam | Back after a break | Load 1.9× his 4-week average; recommends rest |
| Priya | Recreational | Illness warning; recommends rest |
| Leo | Weekend warrior | Planned 3-hour hard ride; suggests 101 minutes instead |

| Illness warning (Priya) | Shortened session (Leo) |
| --- | --- |
| ![Priya](docs/screenshots/today-priya.png) | ![Leo](docs/screenshots/today-leo.png) |

### Trends
Readiness vs. the model's forecast from the evening before, HRV and resting HR against rolling baselines, training load with fitness and fatigue, the acute:chronic load ratio, and sleep. Sick days, injuries and illness warnings are shaded.

![Trends](docs/screenshots/trends.png)

### Live activity recognition
Stream a recorded workout through the model and watch the accelerometer, the CNN's probabilities, the smoothed activity and a live rep counter, side by side with what actually happened. You can also upload your own CSV from a watch or phone. Units (g or m/s², rad/s or °/s) and the sample rate are detected and converted.

| Streaming | Workout summary |
| --- | --- |
| ![Live](docs/screenshots/live.png) | ![Summary](docs/screenshots/live-done.png) |

### Model report
Every metric above, plus the confusion matrix, per-activity F1, the training curve, injury-risk calibration by decile, and the illness-warning trade-off between early catches and false alarms.

![Model report](docs/screenshots/model.png)

## How it works

```mermaid
flowchart LR
    subgraph Activity["Activity recognition"]
        IMU["Watch IMU, 50 Hz<br/>accelerometer + gyroscope"] --> WIN["2.56 s windows"]
        WIN --> CNN["1D CNN (PyTorch)<br/>trained with orientation<br/>augmentation"]
        CNN --> HMM["HMM smoothing<br/>live: forward filter<br/>after: Viterbi"]
        HMM --> SEG["Workout segments"]
        SEG --> REPS["Rep counter<br/>band-pass · PCA ·<br/>autocorrelation · peaks"]
    end

    subgraph Recovery["Recovery engine"]
        MORN["Morning HRV · RHR · sleep"] --> BASE["Personal 28-day<br/>baselines → readiness"]
        LOAD["Training load<br/>minutes × RPE"] --> ACWR["Fitness · fatigue ·<br/>acute:chronic ratio"]
        BASE --> FC["Quantile gradient boosting<br/>tomorrow's readiness"]
        ACWR --> FC
        ACWR --> INJ["Logistic regression<br/>7-day injury risk"]
        BASE --> ILL["Illness warning<br/>2-morning RHR↑ HRV↓"]
        FC --> PLAN{"Planner<br/>most training that<br/>passes every check"}
        INJ --> PLAN
        ILL --> PLAN
    end

    PLAN --> COACH["Claude coach<br/>explains, never decides"]
    PLAN --> UI["Next.js dashboard"]
    REPS --> UI
    COACH --> UI
```

**Honest evaluation.** Activity models are split by person, because windows from the same person look alike and a random split would overstate accuracy. Recovery models are split by athlete. A test checks that features for any day never use information from later days.

**A simulator that doesn't make it easy.** The first version of the sensor simulator let a simple model reach 99%, which meant it wasn't realistic. Realism was added deliberately:
- watches worn loose, tilted, on either wrist, or face-in;
- walking while carrying something, and stair landings;
- indoor bikes that barely vibrate, and fidgeting at rest;
- natural pauses inside a labelled activity.

Walking vs. stairs and cycling vs. rest are now the hard pairs, as they are with real wrist data.

**Physiology with known structure.** Training load drives fitness and fatigue (the Banister model). A hard day lowers next-morning HRV and raises resting HR. Short sleep and alcohol lower HRV. Illness shows up a day or two before symptoms. Injury risk rises with load spikes, monotony and previous injuries.

## Quick start

**Docker:**

```bash
cp .env.example .env     # optional: add ANTHROPIC_API_KEY for the Claude coach
docker compose up --build   # the first build trains the models (about 3 minutes)
```

Open http://localhost:3000. The API is at http://localhost:8300/docs.

**Without Docker:**

```bash
# Backend (Python 3.11+)
cd backend
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch
pip install -r requirements-dev.txt
python -m app.train               # about 3 minutes on a laptop CPU; add --ablation for the no-augmentation comparison
uvicorn app.main:app --port 8300

# Frontend (Node 20+), in another terminal
cd frontend
npm install
npm run dev
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/athletes` | Demo athletes with today's readiness |
| `GET` | `/athletes/{key}/today` | Readiness, drivers, options, recommendation, injury and illness |
| `GET` | `/athletes/{key}/trends?days=60` | Daily history with the model's backtested forecasts |
| `POST` | `/athletes/{key}/whatif` | Forecast and risk for any session (minutes, RPE) |
| `POST` | `/athletes/{key}/coach` | Write the AI coach's note |
| `GET` | `/live/stream?workout=circuit&speed=4` | Server-Sent Events: live predictions, probabilities and reps |
| `GET` | `/live/{workout}.csv` | Download a demo recording |
| `POST` | `/recognize` | Upload a CSV recording and get segments and reps back |
| `GET` | `/model` | Full evaluation report |

## Project structure

```
backend/app/
  sensors.py    watch IMU simulator: 8 activities, subjects, workouts
  har.py        1D CNN, augmentation, feature baseline, HMM smoothing, rep counting
  athletes.py   training, sleep, HRV, resting HR, illness and injury simulator; demo athletes
  recovery.py   readiness, no-look-ahead features, forecasts, injury model, illness warning
  engine.py     today view, planner, trends, recognition summaries
  coach.py      Claude coach with offline template
  train.py      trains and evaluates everything, writes artifacts/ and metrics.json
  main.py       FastAPI app with SSE streaming and CSV upload
backend/tests/  simulators, model, reps, smoothing, look-ahead, planner, coach, API
frontend/       Next.js 16 + TypeScript dashboard (hand-rolled SVG charts)
```

## Testing

```bash
cd backend && pytest -q && ruff check .
cd frontend && npm run typecheck && npm run build
```

25 tests. They train small models once (`python -m app.train --quick`, about 10 seconds) and check:
- the simulators are reproducible and physically sensible;
- rep counting is accurate, and smoothing removes short false switches;
- recovery features never look ahead, and the demo stories hold;
- the recovery models beat baselines, and each day has exactly one recommendation;
- an illness warning always means rest;
- the API works, including CSV unit conversion and live streaming;
- the Claude request is shaped correctly (tested against a mock transport).

## Ideas for next steps

- Train and evaluate on public wrist datasets (e.g. WISDM, PAMAP2) and fine-tune on a user's own labelled data
- Export the CNN to ONNX or TFLite and run it on the watch
- Personalise the forecaster per athlete as their history grows
- A menstrual-cycle–aware readiness baseline

## License

MIT © 2026 Jayasri Sanka. All data is synthetic.
