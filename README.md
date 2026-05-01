# AI Face Recognition System

An AI-powered face recognition application for student enrollment, identity matching, and attendance report generation. The system uses computer vision models to detect faces in images or videos, compare them with enrolled student embeddings, and produce attendance records.

## Overview

AI Face Recognition System helps automate identity verification for academic attendance workflows. Students enroll through a browser-based camera flow, and lecturers can upload class media for face detection, segmentation, recognition, verification, and CSV report generation.

## Key Features

- **Student enrollment**: Capture facial data through a guided webcam interface or development image upload mode.
- **Face recognition**: Match detected faces against enrolled student embeddings using ArcFace through InsightFace.
- **Face detection and segmentation**: Use YOLOv11 face detection and MobileSAM to isolate facial regions before recognition.
- **Attendance workflow**: Upload images or videos, review detected students, confirm attendance, and download CSV reports.
- **Privacy-focused media handling**: Temporary uploads are removed after processing, and the app stores embeddings instead of raw enrollment images.

## Tech Stack

- **Backend**: Flask
- **Frontend**: HTML, CSS, JavaScript
- **Face detection**: YOLOv11 face detector through Ultralytics
- **Segmentation**: MobileSAM
- **Recognition**: ArcFace with InsightFace `buffalo_l`
- **Database**: SQLite
- **Data processing**: NumPy, OpenCV, SciPy, PyTorch

## Requirements

- Python 3.10 recommended
- Webcam for student enrollment
- Local model files in `weights/`

## Installation

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Add the YOLOv11 face checkpoint:

   ```powershell
   # Default lookup path used by the app
   weights\yolov11-face.pt

   # Optional override
   $env:AAS_FACE_MODEL_PATH="C:\path\to\yolov11-face.pt"
   ```

4. Add the MobileSAM checkpoint:

   ```powershell
   weights\mobile_sam.pt
   ```

5. Add the InsightFace model pack:

   ```powershell
   weights\insightface\buffalo_l\det_10g.onnx
   weights\insightface\buffalo_l\w600k_r50.onnx
   ```

   Optional override:

   ```powershell
   $env:AAS_INSIGHTFACE_ROOT="C:\path\to\insightface-models"
   ```

## Running

Start the Flask development server:

```powershell
python run.py
```

Open the app at:

```text
http://127.0.0.1:5000
```

## Project Structure

- `app/`: Backend services, database logic, and AI pipeline code.
- `frontend/`: Browser UI assets.
- `data/`: Local SQLite database and embedding files.
- `weights/`: Local AI model checkpoints.
- `tmp_uploads/`: Temporary uploaded media and generated CSV reports.
- `runs/`: Generated model output folders.
- `run.py`: Flask entry point.
- `requirements.txt`: Python dependencies.

## Usage

1. Enroll a student from the **Student Enrollment** tab.
2. Open the **Lecturer Dashboard** tab.
3. Upload an image or video for recognition.
4. Review detected identities.
5. Confirm attendance and download the generated CSV report.

## Notes

- Existing embeddings made with an older recognition backend may need to be re-enrolled for ArcFace compatibility.
- CUDA is optional. If CUDA is unavailable, ONNX Runtime and PyTorch will run on CPU.
- Keep `.venv/`, `weights/`, `data/`, `runs/`, and `tmp_uploads/` out of GitHub unless you intentionally want to publish those files.
