# VaaniSetu AI · वाणीसेतु

*Ishaaron ko awaaz, har dil ko alfaaz.*

VaaniSetu AI recognises static Indian Sign Language (ISL) hand gestures from a webcam and turns them into text and speech.
It is a **supervised Machine Learning + Computer Vision** project. Most of the work is in the ML pipeline:
collecting our own labelled dataset, extracting hand-landmark features, training and comparing classifiers, and evaluating them on people the model has never seen.
The Streamlit app only demonstrates the trained model.

**Stack:** Python · OpenCV · MediaPipe Hand Landmarker · NumPy · Pandas · scikit-learn (Random Forest, KNN) · Matplotlib · Streamlit

---

## ML pipeline

```
Webcam / images ──► MediaPipe (21 hand landmarks × x,y,z) ──► labelled CSV
      │                                                           │
      │                                   prepare_dataset.py: clean, encode, summarise
      │                                                           │
      │                    train_models.py: person-wise split ► grouped CV tuning
      │                                     Random Forest vs KNN ► test evaluation
      │                                                           │
      └──► realtime_predict.py / app.py ◄── saved model (models/vaanisetu_model.joblib)
              gesture ► confidence threshold ► smoothing ► text ► speech
```

| Step | Script | Output |
|---|---|---|
| 1. Dataset collection | `collect_data.py` (webcam) or `extract_from_images.py` (photo folders) | `data/raw/*.csv` |
| 2. Preprocessing | `prepare_dataset.py` | `data/processed/landmarks_clean.csv`, dataset report |
| 3. Training & evaluation | `train_models.py` | `models/*.joblib`, `reports/` |
| 4. Real-time prediction | `realtime_predict.py` | OpenCV window with text + speech |
| 5. Web app | `streamlit run app.py` | Live browser-camera demo, snapshot mode, model report; can be shared as a public link |

## Setup

Use Python 3.10–3.13 (MediaPipe does not always support the newest Python release yet).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MediaPipe hand model (`models/hand_landmarker.task`, about 8 MB) downloads automatically the first time it is needed.
On macOS, allow camera access for your terminal or VS Code in System Settings → Privacy & Security → Camera.

## How to run

```bash
# 1. Record each gesture (repeat for every person; each run is a new session)
python collect_data.py --person p01
python collect_data.py --person p02 --samples 150

#    or, from photos arranged as data/images/<person>/<label>/*.jpg
python extract_from_images.py

# 2. Clean and summarise the dataset
python prepare_dataset.py

# 3. Train, tune and compare Random Forest and KNN
python train_models.py                 # full grid
python train_models.py --quick         # fast check
python train_models.py --test-people p03 p05   # choose who is held out

# 4. Real-time recognition
python realtime_predict.py

# 5. Demo app
streamlit run app.py
```

## Share it as a web app

The Streamlit app uses the browser's camera (WebRTC), so it works on laptops and phones without installing anything.
It can be hosted for free on Streamlit Community Cloud:

1. Train a model (`python train_models.py`). Commit and push `models/vaanisetu_model.joblib` and `reports/`.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, choose Python **3.12**. Then click **Deploy**.

Streamlit Cloud installs `requirements.txt` (Python packages) and `packages.txt` (Linux libraries that OpenCV needs).
The MediaPipe hand model downloads automatically the first time the app runs.

- **Retraining:** after you retrain, commit the new model file and the app reloads it.
- **Camera won't connect:** some networks (offices, colleges, mobile data) block live video. The **Snapshot** tab still works there. For full reliability, add a TURN server to the app's Streamlit secrets (see `rtc_configuration` in `app.py`).
- **Privacy:** frames are processed in memory to find hand landmarks. Nothing is recorded or saved.

## Dataset

**Gestures (proposed, v1):** Hello, Thank you, Yes, No, Help, Please, Sorry, Stop, Good, Water.
Each sign must be verified against an ISL reference (for example the ISLRTC dictionary) before data is collected.
Edit `GESTURES` in `vaanisetu/config.py` to change the vocabulary.

Each sample is one CSV row:

| Columns | Meaning |
|---|---|
| `x1, y1, z1 … x21, y21, z21` | 63 MediaPipe landmark coordinates |
| `is_left`, `aspect` | handedness and frame width/height, used by the feature normaliser |
| `person`, `session`, `source`, `label` | who signed, which recording, webcam/image, gesture |

**Collection guidelines:** several people, and for each person some variation in lighting, background, distance, angle and hand position.
Aim for at least 150 samples per gesture per person. `collect_data.py` keeps only every second frame to cut down near-duplicate rows.

**Preprocessing** (`prepare_dataset.py`) removes rows with missing values, impossible coordinates, exact duplicates or labels outside the vocabulary.
It encodes labels (`label_id`, `reports/label_map.json`) and writes a samples-per-gesture-per-person table and chart.

## Features

MediaPipe gives 21 landmarks with x, y, z each, so 63 numbers per hand.
Two feature preparations are compared as an experiment:

- **raw:** the coordinates exactly as MediaPipe returns them. They change with where the hand is in the frame and how far it is from the camera.
- **wrist:** corrects for the frame's aspect ratio, moves the wrist to the origin, divides by hand size (wrist to middle-finger base) and mirrors left hands. The features then stay the same when the hand moves, changes size or is a left hand.

The normaliser is a scikit-learn transformer inside the saved pipeline.
Real-time prediction therefore prepares features exactly the way training did.

## Training and evaluation

- **Test set = unseen people.** Whole people are held out (`GroupShuffleSplit` by person) so the score measures generalisation to new users. Frames from the same recording never appear in both train and test. If fewer than 3 people are available, the script falls back to a random split and prints a warning that the scores will be optimistic.
- **Validation = grouped cross-validation** (`StratifiedGroupKFold` by person) on the training people only, used for hyper-parameter tuning:
  - Random Forest: number of trees, maximum depth, feature mode.
  - KNN: number of neighbours, uniform or distance weighting, feature scaling (none, Standard, MinMax), feature mode.
- **Model selection** uses cross-validated macro F1, so the test set stays an unbiased final check. Both models are reported on the same test set.
- **Metrics:** accuracy, macro precision, recall and F1, a per-class classification report, a normalised confusion matrix and prediction latency per frame.

`train_models.py` writes these to `reports/`:

| File | Content |
|---|---|
| `summary.md`, `metrics.json`, `model_comparison.csv/.png` | headline results and selection |
| `classification_report_*.txt`, `confusion_matrix_*.png` | per-gesture performance |
| `cv_results_*.csv`, `sweep_*.png`, `feature_mode_experiment.csv` | hyper-parameter and feature experiments |
| `landmark_importance.png` | which landmarks the Random Forest relies on |
| `threshold_curve.png/.csv` | accuracy vs share of predictions accepted at each confidence threshold |

## Real-time prediction

1. Capture the webcam frame (OpenCV). Detection runs on the original frame; it is mirrored only for display.
2. Detect one hand and its 21 landmarks (MediaPipe).
3. Build the same 65 input columns used in training and run the saved pipeline.
4. If the top probability is below the confidence threshold (default 0.60), show **Unknown** (FR-08).
5. **Smoothing:** a word is accepted only when at least 70% of the last 15 frames agree. The same word is not repeated until the hand changes gesture or leaves the frame.
6. Show the word and speak it: macOS `say` in `realtime_predict.py`, the browser SpeechSynthesis API in the Streamlit app.

## Project structure

```
VaaniSetu/
├── collect_data.py          # step 1: webcam data collection
├── extract_from_images.py   # step 1 (alt): landmarks from photo folders
├── prepare_dataset.py       # step 2: cleaning, label encoding, dataset report
├── train_models.py          # step 3: RF vs KNN tuning, evaluation, reports
├── realtime_predict.py      # step 4: OpenCV real-time recognition + speech
├── app.py                   # step 5: Streamlit demo
├── vaanisetu/
│   ├── config.py            # gestures, paths, thresholds
│   ├── hands.py             # MediaPipe HandLandmarker wrapper + drawing
│   ├── features.py          # landmark normalisation (sklearn transformer)
│   ├── predictor.py         # model loading, threshold, smoothing
│   └── plots.py             # evaluation charts
├── data/raw/                # collected CSVs (one per session)
├── data/processed/          # cleaned dataset
├── models/                  # trained models
└── reports/                 # evaluation outputs
```

## Scope and limitations

**Version 1:** 10 static, single-hand ISL gestures. Supervised classification on landmark features, real-time prediction, text and speech output.

**Not in v1:** full ISL sentence translation, dynamic (moving) gestures, two-hand signs, facial expressions, deep learning and LLM-based translation.

Known limitations:
- Many real ISL signs use two hands or movement, which a single-frame, single-hand model cannot capture. The v1 vocabulary should be chosen with this in mind.
- Mirroring left hands assumes a sign means the same thing with either hand.
- Results depend heavily on how many different people are in the dataset. Report the person-wise test score, not the cross-validation score.

## Future work

- Two-hand features and dynamic gestures (sequences of landmarks, for example with an LSTM).
- More signers and more varied recording conditions.
- Engineered features such as finger joint angles and fingertip distances.
- Hindi speech output.
