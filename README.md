# 🫀 AI Based System for Enhanced Coronary CT Angiography

An AI-based web application for enhanced Coronary CT Angiography (CCTA) analysis. The system uses deep learning to classify arterial plaques and detect stenosis from uploaded heart scan images.

---

## 📌 Project Overview

| Field | Details |
|---|---|
| **Project Name** | AI Based System for Enhanced Coronary CT Angiography |
| **Type** | AI / Deep Learning Web Application |
| **Framework** | Flask (Python) |
| **ML Framework** | TensorFlow 2.15 / Keras 2.15 |
| **Frontend** | HTML, CSS, JavaScript |
| **Purpose** | Classify coronary plaques and detect stenosis from CCTA scan images |

---

## 🗂️ Project Structure

```
Plaque Classification and Stenosis Detection/
│
├── app.py                  # Main Flask application
├── testtrain.py            # Model training script
├── run.bat                 # Windows batch file to launch the app
├── requirements.txt        # Python dependencies
│
├── Dataset/                # Training and validation images
├── model/                  # Saved trained ML models (.h5)
├── plaq/                   # Plaque-related images/data
├── stent/                  # Stent-related images/data
├── Minor/                  # Minor classification data
├── Test Images/            # Images used for testing/inference
├── uploads/                # User-uploaded images via web app
├── screenshots/            # Project screenshots
│
├── static/                 # Frontend static files
│   ├── style.css           # Stylesheet
│   ├── heart_doctor.jpg    # Homepage illustration
│   └── js/
│       └── script.js       # Frontend JavaScript
│
├── templates/              # HTML templates (Flask/Jinja2)
│   ├── home.html           # Main homepage
│   └── ...                 # Other pages (About, Results)
│
└── venv/                   # Python virtual environment
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10
- pip
- VS Code (recommended)
- Windows OS

### Step 1 — Clone or Open the Project

Open the project folder in VS Code:
```
D:\Plaque Classification and Stenosis Detection
```

### Step 2 — Create Virtual Environment

```powershell
python -m venv venv
```

### Step 3 — Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If you get a permissions error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 4 — Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 5 — Run the Application

```powershell
python app.py
```

Then open your browser and go to:
```
http://localhost:5000
```

---

## 📦 Dependencies

```
tensorflow==2.15.0
keras==2.15.0
numpy==1.23.5
protobuf==3.20.3
flask
opencv-python
Pillow
scikit-learn
scikit-image
seaborn
matplotlib
pandas
scipy
imageio
```

Install all with:
```powershell
pip install -r requirements.txt
```

---

## 🔄 Execution Flow

```
1. TRAINING PHASE
   testtrain.py → loads Dataset/ → trains CNN model → saves to model/

2. LAUNCH
   run.bat (or python app.py) → starts Flask server on localhost:5000

3. INFERENCE
   User uploads CCTA image → app.py loads model → predicts plaque type
   → result displayed on webpage via templates/
```

---

## 🌐 Web Application Pages

| Page | Route | Description |
|---|---|---|
| Home | `/` | Upload CCTA scan image |
| Classify | `/classify` | POST endpoint — runs model prediction |
| About | `/about` | Project information |

---

## 🧠 Model Details

- **Architecture:** Recurrent Convolutional Neural Network (RCNN)
- **Input:** Heart CCTA scan images (.jpg, .jpeg, .png)
- **Output:** Plaque type classification + Stenosis detection
- **Saved Model Location:** `model/` folder

---

## ⚠️ Common Issues & Fixes

| Issue | Fix |
|---|---|
| `venv` broken / permission denied | Delete venv folder and recreate with `python -m venv venv` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `ERR_SSL_PROTOCOL_ERROR` in browser | Use `http://` not `https://` |
| numpy version conflict | Run `pip install "numpy==1.23.5" --force-reinstall` |
| pip command inside requirements.txt | Remove any lines starting with `pip install` or `pip uninstall` |

---

## 📸 Screenshots

![Home Page](screenshots/home.png)

---

## 👨‍💻 Usage

1. Launch the app using `python app.py`
2. Open `http://localhost:5000` in your browser
3. Click **"Select an image"** and upload a Heart CCTA scan
4. Click **"Classify"**
5. View the plaque classification and stenosis detection result

> ⚠️ **NOTE:** Only upload Heart CCTA Images for accurate results.

---

