# Face Recognition for Group Photos

These scripts find one or more people in group photos, mark detected faces with bounding boxes, and generate a CSV report.

The project runs locally: photos and results are not sent to external services.

## Features

- find one person with `main.py`;
- find multiple people with `multi.py`;
- automatically load reference photos from the `faces/` directory;
- support `.jpg`, `.jpeg`, and `.png` images;
- save annotated photos and `report.csv`;
- use YuNet models for face detection and SFace for face comparison.

## Requirements

- Windows PowerShell;
- Python 3.10 or newer;
- photos in `.jpg`, `.jpeg`, or `.png` format;
- approximately 1 GB of free space for the Python environment and dependencies.

## Installation

Open PowerShell in the project directory.

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this command once for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation:

```powershell
python -c "import cv2, numpy; print('Dependencies installed')"
```

## Project Structure

```text
faceid/
├── faces/                         # reference photos of people
├── group_photos/                  # group photos to process
├── models/                        # YuNet and SFace ONNX models
├── results/                       # results for one-person searches
├── results_all/                   # results for multi-person searches
├── main.py                        # single-person mode
├── multi.py                       # multi-person mode
└── requirements.txt               # required Python dependencies
```

The models must be stored in the `models/` directory:

- `face_detection_yunet_2023mar.onnx`;
- `face_recognition_sface_2021dec.onnx`.

## Quick Start

### Finding Multiple People

Place one photo of each person in `faces/`. The filename without its extension becomes the person's name. For example, `faces/anna.jpg` is displayed as `anna`.

Place group photos in `group_photos/` and run:

```powershell
python multi.py
```

Annotated photos and the report are saved in `results_all/`.

### Finding One Person

The default reference image is `faces/nurgazy.jpeg`:

```powershell
python main.py
```

To specify another reference image and output directory:

```powershell
python main.py --reference faces/anna.jpg --output-dir results_anna
```

You can specify multiple photos of the same person:

```powershell
python main.py --reference faces/anna-1.jpg --reference faces/anna-2.jpg
```

## Results

An annotated copy is created for each input photo. The original files are not modified.

The `report.csv` file contains:

- `photo` — the original photo filename;
- `faces_found` — the number of detected faces;
- `matched_people` — detected people and their similarity scores in `multi.py`;
- `review_people` — ambiguous results that require manual review;
- `result` — the path to the annotated image;
- `error` — an error description if processing failed.

The `main.py` mode also uses the `status`, `best_similarity`, and `margin` fields.

## Limitations and Recommendations

- Each reference photo should contain one clearly visible face.
- Match quality depends on lighting, viewing angle, face size, and image sharpness.
- Small or partially covered faces are more likely to require review or remain undetected.
- Always verify the results manually before using them for important decisions.
