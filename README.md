# Drowsiness Detection System

A Python app that watches your eyes through a webcam and sounds an alarm if they stay closed for too long.

## How It Works

1. dlib detects the face and 68 facial landmarks in each frame.
2. The Eye Aspect Ratio (EAR), which drops as the eyes close, is calculated and averaged for both eyes.
3. If the EAR stays below `0.2` for `30` consecutive frames (about 1 second at 30 FPS), a "DROWSY ALERT!" message appears and a looping alarm plays.
4. The alarm stops when a detected face has its eyes open again.

## Requirements

- Python 3
- A webcam
- CMake and a C++ compiler (may be needed to install dlib)

```bash
pip install opencv-python dlib numpy scipy pygame
```

## Setup

Create a `files_needed` folder next to the script:

```
project/
├── drowsiness_detection.py
└── files_needed/
    ├── shape_predictor_68_face_landmarks.dat
    └── siren-alert-96052.mp3
```

Download the landmark model from [dlib.net](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) and extract it into `files_needed`. Its training dataset does not permit commercial use without permission.

## Usage

Run from the project folder:

```bash
python drowsiness_detection.py
```

Press `q` to quit.

## Configuration

| Setting | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | `0.2` | Eyes count as closed below this value |
| `FRAME_COUNT` | `30` | Closed-eye frames needed to trigger the alarm |

## Limitations

- Poor lighting, glasses glare or head angle can reduce accuracy.
- If the face leaves the view while the alarm is playing, the alarm continues until a face with open eyes is detected.
- Designed for one person at a time.
- File paths use Windows-style separators. Change them for macOS or Linux.
- This is a learning project, not a certified safety device. Do not rely on it to stay awake while driving.

## Project History

- **Created:** mid-2024
- **Last code update:** January 2, 2026
- **README added:** December 30, 2026
