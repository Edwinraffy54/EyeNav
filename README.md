# 👁️ EyeNav — Hands-Free Desktop Control System

Control your computer cursor, clicks, and scrolling using only your **eyes**, **blinks**, and **mouth** — no hands required.

EyeNav uses your webcam with **MediaPipe FaceLandmarker** to track 478 facial landmarks in real-time, translating head movement to cursor control, eye blinks to mouse clicks, and mouth opening to scroll actions.

---

## 🎬 How It Works

| Gesture | Action |
|---------|--------|
| **Move head** | Moves the cursor |
| **Blink left eye** | Left click |
| **Blink right eye** | Right click |
| **Open mouth** | Scroll (wider = faster) |
| **Close mouth** | Stop scrolling |
| **Tilt head up + open mouth** | Scroll up |
| **Tilt head down + open mouth** | Scroll down |

---

## 🖥️ System Requirements

- **OS:** Windows 10/11 (tested), macOS, or Linux
- **Python:** 3.10, 3.11, 3.12, or **3.13** (recommended)
- **Webcam:** Any USB or built-in front-facing camera
- **Display:** Any resolution (auto-detected)

> ⚠️ **Python 3.9 and below** are not supported due to MediaPipe compatibility.  
> ⚠️ **Python 3.14+** has not been tested yet.

### Tested Configuration

| Component | Version |
|-----------|---------|
| Python | 3.13.2 |
| MediaPipe | 0.10.32 |
| OpenCV | 4.13.0 |
| NumPy | 2.2.3 |
| PyQt5 | 5.15.11 |
| PyAutoGUI | 0.9.54 |
| SciPy | 1.15.2 |

---

## 📦 Installation & Running

### ⚡ Option A: One-Click Setup (Windows — Recommended)

Everything runs inside a **virtual environment** automatically.

**First time only:**
1. Double-click **`setup.bat`**
   - ✅ Creates a Python virtual environment (`venv/`)
   - ✅ Installs all dependencies into the venv
   - ✅ Downloads the Face Landmarker AI model (~4 MB)

**To launch the app:**
2. Double-click **`run.bat`**
   - Activates the virtual environment
   - Starts EyeNav

> That's it! No terminal commands needed.

---

### 🛠️ Option B: Manual Setup (All Platforms)

#### 1. Clone or Download the Project

```bash
git clone https://github.com/your-username/eyenavmob.git
cd eyenavmob
```

#### 2. Create & Activate a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

> ⚠️ **Always activate the venv** before installing or running. You'll see `(venv)` in your terminal prompt when active.

#### 3. Install Dependencies (inside venv)

```bash
pip install -r requirements.txt
```

#### 4. Download the Face Landmarker Model

```bash
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Or manually download from: [MediaPipe Face Landmarker Model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)

#### 5. Run the App (inside venv)

```bash
python main.py
```

---

### 📂 Final Project Structure

```
eyenavmob/
├── main.py                  # Main application
├── face_landmarker.task     # AI model (auto-downloaded by setup.bat)
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── setup.bat                # ⚡ One-click setup (Windows)
├── run.bat                  # ⚡ One-click launch (Windows)
└── venv/                    # Virtual environment (created by setup)
```

---

## 📖 Step-by-Step Usage Guide

### Step 1: Start Camera

Click **▶ Start Camera**. The app will:
- Request camera permission
- Initialize the front-facing webcam
- Start a real-time video stream
- Load the FaceLandmarker model
- Display green face landmark dots on your face

> If no camera is found, an error dialog will appear.

### Step 2: Calibrate

Click **🎯 Calibrate**:
- Sit comfortably and **look straight at the center of the screen**
- The app captures your neutral head position and eye centers
- The calibration progress bar will fill to 100%
- A success popup confirms calibration

> **Tip:** Sit about 50–70 cm from the screen. Good lighting helps accuracy.

### Step 3: Start Control Mode

Click **🖱️ Start Control Mode**:
- Your head movements now control the cursor
- Blink your **left eye** to left-click
- Blink your **right eye** to right-click
- **Open your mouth** to start scrolling
  - The wider you open, the **faster** it scrolls
  - As you close your mouth, scrolling **slows down**
  - **Fully closed mouth** = no scroll
  - **Tilt head up** while mouth is open = scroll **up**
  - **Tilt head down** (or stay neutral) = scroll **down**

> The status bar shows "CONTROL MODE ACTIVE" on the video feed.

### Step 4: Adjust Settings (Optional)

| Setting | What It Does |
|---------|--------------|
| **Cursor Sensitivity** slider | Controls how much the cursor moves relative to your head movement. Higher = more sensitive. |
| **Scroll Speed** slider | Controls the maximum scroll speed when mouth is fully open. |
| **Enable Cursor Smoothing** checkbox | Applies a moving average filter to reduce cursor jitter. Recommended ON. |

### Step 5: Stop

Click **⏹ Stop** to:
- Stop cursor control and gesture detection
- Release the camera
- Clear the video overlay
- Reset the system state

---

## 🧠 Technical Details

### Face Tracking

- Uses **MediaPipe FaceLandmarker** (478 facial landmarks per face)
- Runs in **VIDEO mode** at ~30 fps
- Only tracks **one face** (multi-face rejection)
- Landmarks include eyes, nose, mouth, jawline, eyebrows, and forehead

### Blink Detection

- **Eye Aspect Ratio (EAR)** — ratio of vertical to horizontal eye distances
- Blink registered when EAR drops below 0.21 for 150–800ms
- Prevents accidental clicks with a 500ms cooldown between clicks
- Left and right eyes tracked independently

### Mouth Scroll Detection

- **Mouth Aspect Ratio (MAR)** — ratio of vertical to horizontal mouth distances
- Uses 8 lip landmarks (upper/lower lip, corners, inner points)
- MAR > 0.06 triggers scrolling
- Scroll speed is **proportional**: `speed = openness × scroll_speed_setting`
- Scroll direction determined by head pitch vs calibration center

### Cursor Movement

- Nose tip position (landmark #1) mapped to screen coordinates
- Offset from calibration center scaled by sensitivity setting
- Optional moving-average smoothing (window size = 5 frames)

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| **"Camera not found"** | Ensure webcam is connected and not used by another app |
| **Cursor too sensitive** | Lower the Cursor Sensitivity slider |
| **Cursor too jittery** | Enable Cursor Smoothing checkbox |
| **Scroll too fast/slow** | Adjust the Scroll Speed slider |
| **No face detected** | Improve lighting, face the camera directly |
| **Accidental clicks** | Keep both eyes open; single-eye blinks only |
| **Model file not found** | Ensure `face_landmarker.task` is in the same folder as `main.py` |
| **MediaPipe import error** | Ensure `mediapipe>=0.10.14` is installed; older versions use a different API |

---

## 📁 Project Structure

```
eyenavmob/
├── main.py                  # Main application (EyeTracker + GUI)
├── face_landmarker.task     # MediaPipe model file (download separately)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

### Key Classes

| Class | Description |
|-------|-------------|
| `EyeTracker(QThread)` | Background thread for webcam capture, face landmark detection, gesture recognition, and cursor control |
| `MainWindow(QMainWindow)` | PyQt5 GUI with camera feed, controls, settings, and gesture log |

---

## 📜 License

This project is provided as-is for educational and accessibility purposes.

---

## 🙏 Acknowledgments

- [MediaPipe](https://ai.google.dev/edge/mediapipe) — Google's on-device ML framework
- [PyQt5](https://riverbankcomputing.com/software/pyqt/) — Python bindings for Qt
- [OpenCV](https://opencv.org/) — Computer vision library
- [PyAutoGUI](https://pyautogui.readthedocs.io/) — Cross-platform GUI automation
