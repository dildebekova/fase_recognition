"""Find one enrolled person in a batch of group photos."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "faces"
GROUP_PHOTOS_DIR = BASE_DIR / "group_photos"
DEFAULT_REFERENCES = (FACES_DIR / "nurgazy.jpeg",)
DETECTION_MODEL = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNITION_MODEL = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MIN_SIMILARITY = 0.38
MIN_MARGIN = 0.10


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    extension = ".jpg" if path.suffix.lower() in {".jpg", ".jpeg"} else path.suffix
    ok, encoded = cv.imencode(extension, image)
    if not ok:
        raise ValueError(f"Could not save image: {path}")
    encoded.tofile(path)


def detect_faces(detector, image: np.ndarray) -> np.ndarray:
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    return faces if faces is not None else np.empty((0, 15), dtype=np.float32)


def face_feature(recognizer, image: np.ndarray, face: np.ndarray) -> np.ndarray:
    return recognizer.feature(recognizer.alignCrop(image, face))


def load_references(paths: list[Path], detector, recognizer) -> list[np.ndarray]:
    features = []
    for path in paths:
        image = read_image(path)
        faces = detect_faces(detector, image)
        if len(faces) == 0:
            raise ValueError(f"No face found in reference image: {path.name}")

        areas = faces[:, 2] * faces[:, 3]
        best_index = int(np.argmax(areas))
        if len(faces) > 1 and areas[best_index] < 4 * float(np.partition(areas, -2)[-2]):
            raise ValueError(
                f"Reference image {path.name} contains {len(faces)} similarly sized faces; "
                "use an image with one clear primary face."
            )
        features.append(face_feature(recognizer, image, faces[best_index]))
    return features


def group_photos(input_path: Path, pattern: str, references: list[Path]) -> list[Path]:
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = sorted(input_path.glob(pattern))
    else:
        raise FileNotFoundError(f"Group photo path not found: {input_path}")

    reference_paths = {path.resolve() for path in references}
    return [
        path for path in paths
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.resolve() not in reference_paths
    ]


def analyze_photo(
    path: Path,
    output_path: Path,
    detector,
    recognizer,
    references: list[np.ndarray],
    min_similarity: float,
    min_margin: float,
) -> dict:
    image = read_image(path)
    faces = detect_faces(detector, image)
    similarities = []

    for face in faces:
        feature = face_feature(recognizer, image, face)
        scores = [
            float(recognizer.match(reference, feature, cv.FaceRecognizerSF_FR_COSINE))
            for reference in references
        ]
        similarities.append(float(np.mean(scores)))

    status = "no_face" if not similarities else "no_confident_match"
    best_score = None
    margin = None
    if similarities:
        best_index = int(np.argmax(similarities))
        best_score = similarities[best_index]
        sorted_scores = sorted(similarities, reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else float("inf")
        if best_score >= min_similarity and margin >= min_margin:
            status = "possible_match"
            x, y, w, h = [int(round(float(value))) for value in faces[best_index, :4]]
            cv.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv.putText(image, "Possible match", (x, max(15, y - 8)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        elif best_score >= min_similarity - 0.10:
            status = "review"

    save_image(output_path, image)
    return {
        "photo": path.name,
        "status": status,
        "faces_found": len(faces),
        "best_similarity": "" if best_score is None else f"{best_score:.4f}",
        "margin": "" if margin is None else f"{margin:.4f}",
        "result": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Find one person in group photos")
    parser.add_argument(
        "--reference", type=Path, action="append",
        help="Reference image; repeat for multiple images (default: faces/nurgazy.jpeg)",
    )
    parser.add_argument("--input", type=Path, default=GROUP_PHOTOS_DIR,
                        help="Group photo directory or a single file")
    parser.add_argument("--pattern", default="*",
                        help="Filename pattern for directory input (default: all files)")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results",
                        help="Output directory")
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    parser.add_argument("--min-margin", type=float, default=MIN_MARGIN)
    args = parser.parse_args()

    references = args.reference or list(DEFAULT_REFERENCES)
    photos = group_photos(args.input, args.pattern, references)
    if not photos:
        raise ValueError("No group photos found. Check --input and --pattern.")
    for model in (DETECTION_MODEL, RECOGNITION_MODEL):
        if not model.is_file():
            raise FileNotFoundError(f"Model not found: {model}")

    detector = cv.FaceDetectorYN.create(str(DETECTION_MODEL), "", (320, 320),
                                        score_threshold=0.75, nms_threshold=0.3,
                                        top_k=5000)
    recognizer = cv.FaceRecognizerSF.create(str(RECOGNITION_MODEL), "")
    reference_features = load_references(references, detector, recognizer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for photo in photos:
        try:
            row = analyze_photo(photo, args.output_dir / photo.name, detector, recognizer,
                                reference_features, args.min_similarity, args.min_margin)
        except (OSError, ValueError, cv.error) as exc:
            row = {"photo": photo.name, "status": "error", "faces_found": "",
                   "best_similarity": "", "margin": "", "result": str(exc)}
        rows.append(row)
        print(f"{row['photo']}: {row['status']}, faces: {row['faces_found']}, "
              f"similarity: {row['best_similarity']}")

    report = args.output_dir / "report.csv"
    with report.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("photo", "status", "faces_found",
                                                    "best_similarity", "margin", "result"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nProcessed photos: {len(rows)}. Report: {report.resolve()}")


if __name__ == "__main__":
    main()
