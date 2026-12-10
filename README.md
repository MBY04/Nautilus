# 🐚 Nautilus — Facial Recognition & Emotion Detection

## 📌 Project Overview

Nautilus is a computer vision web app for face recognition and emotion detection, from still
photos or a live camera feed.

* **Analyse a photo** – detects every face and estimates emotion, age and gender.
* **Face recognition** – identifies people you have registered, in photos and on the live camera.
* **Live camera** – real-time face tracking with emotion, age and gender overlays.
* **Identity match** – compares two photos and decides whether they show the same person.
* **History & dashboard** – saved scans with filters, CSV export and summary statistics.
* **Accounts** – every user has a private library of scans and registered people.

## 🚀 How to Run

Requires Python 3.11.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 and create an account. The first analysis downloads the DeepFace model
weights (about 1.7 GB in total) to `~/.deepface/weights`, so it needs an internet connection and a
few minutes; after that everything runs locally.

The live camera needs camera permission in the browser. Browsers only grant it on `localhost` or
over HTTPS.

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Tests that need a real face are skipped unless sample photos are available. To run them, put at
least two photos of the same person in `tests/samples/` (ignored by git) or point the
`NAUTILUS_TEST_FACES` environment variable at such a folder.

## 🗂️ Project Structure

```
app.py                  Entry point: page setup, navigation, sign-in gate
.streamlit/config.toml  Light and dark themes, server options
nautilus/
  config.py             Paths and constants
  db.py                 SQLite schema and access
  auth.py               Accounts, password hashing, login sessions, lockout
  session.py            Streamlit login state and the session cookie
  storage.py            Scans and registered people (database rows + image files)
  analysis.py           Face detection, attribute estimation, embeddings, recognition
  live.py               WebRTC video processor and face tracker
  migrate.py            One-off import of the old JSON storage
  ui.py                 Shared styling and layout helpers
  views/                One module per page
models/                 MediaPipe BlazeFace detectors
tests/                  pytest suite
data/                   Runtime data: database, scans, face photos (ignored by git)
```

## 🛠️ Tech Stack

Language: Python

Libraries / frameworks:
* Streamlit and streamlit-webrtc (web UI, live video)
* MediaPipe BlazeFace (face detection)
* DeepFace with TensorFlow (emotion, age, gender, face embeddings with VGG-Face)
* OpenCV, NumPy, Pillow (image processing)
* pandas, Altair (tables and charts)
* SQLite (storage)

Tools: Git & GitHub, VS Code

## 📊 Models & Data

Nautilus does not train its own models; it uses pre-trained ones:

| Task | Model |
|------|-------|
| Face detection | MediaPipe BlazeFace (short-range, with full-range fallback) |
| Emotion | DeepFace emotion CNN (trained on FER-2013) |
| Age, gender, ethnicity | DeepFace VGG-Face based classifiers |
| Recognition / identity match | VGG-Face embeddings, cosine distance, threshold 0.68 |

Faces are detected once with BlazeFace, cropped and rotated upright, and the same crops are fed
to every other model, so results are consistent between photos, registered people and live video.

## 🔐 Security & Privacy

* Passwords are stored as salted scrypt hashes; repeated failed logins lock an account for a few minutes.
* Login sessions are random tokens stored hashed in the database and kept in a browser cookie.
* Uploaded images are re-encoded and stored under numeric ids, never under user-supplied names.
* Each account only sees its own scans and registered people; deleting an account deletes all of its data.
* All data stays on the machine running the app, in `data/`. Do not commit that folder.

## ⚖️ Ethical Considerations — LSEPI

* **Legal** – face images and face embeddings are biometric personal data (special category data
  under UK/EU GDPR). Only process images of people who have given explicit consent, keep them no
  longer than needed, and delete them on request. The sign-up form asks users to confirm this.
* **Social** – recognition and emotion analysis can be used for surveillance or profiling. Nautilus
  is a learning project and is not intended for monitoring people without their knowledge.
* **Ethical** – emotion, age, gender and ethnicity outputs are statistical guesses based on
  appearance. They can be wrong, are less accurate for some groups than others, and say nothing
  certain about how a person feels or identifies. Ethnicity estimation is off by default.
* **Professional** – results are labelled as estimates in the interface and must not be used as
  proof of identity or as the basis for decisions about people.

## ⚠️ Known Limitations

* Recognition accuracy depends on photo quality; low light, extreme expressions and side-on poses
  reduce it. Register two or three clear, front-facing photos per person.
* Analysis runs on the CPU. The live view tracks faces at full frame rate, but attributes refresh
  roughly once a second per face.
* The session cookie is set from the page, so it is not `HttpOnly`. Serve the app over HTTPS if it
  is ever exposed beyond localhost.

## 🧑‍🤝‍🧑 Team

| Member | Role |
|------|------|
| Ozan | Backend |
| Majed | Backend |
| Mohammad | Frontend |
| Martin | Frontend |
