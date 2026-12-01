"""Search every group photo for several named people at once."""

import argparse
import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from main import (BASE_DIR, DETECTION_MODEL, FACES_DIR, GROUP_PHOTOS_DIR,
                  IMAGE_SUFFIXES, RECOGNITION_MODEL, detect_faces, face_feature,
                  group_photos, load_references, read_image, save_image)


# Keep the multi-person scan aligned with the single-person scan. The current
# reference/photo pair has a verified similarity of 0.4044.
MIN_SIMILARITY = 0.38
MIN_FACE_MARGIN = 0.10
MIN_IDENTITY_MARGIN = 0.08
COLORS = ((0, 255, 0), (255, 180, 0), (255, 0, 255), (0, 200, 255))
PROTOTYPE_MIN_SIMILARITY = 0.55


def parse_people(values: list[str] | None) -> dict[str, Path]:
    if not values:
        people = {path.stem: path for path in sorted(FACES_DIR.iterdir())
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
        if not people:
            raise ValueError(f"В папке {FACES_DIR} нет фотографий лиц.")
        return people
    people = {}
    for value in values:
        name, separator, filename = value.partition("=")
        if not separator or not name.strip() or not filename.strip():
            raise ValueError(f"Используй --person имя=файл, получено: {value}")
        if name in people:
            raise ValueError(f"Имя указано дважды: {name}")
        people[name] = Path(filename)
    return people


def score_faces(features: list[np.ndarray], recognizer,
                references: dict[str, np.ndarray]) -> np.ndarray:
    scores = np.empty((len(references), len(features)), dtype=float)
    for face_index, feature in enumerate(features):
        for person_index, reference in enumerate(references.values()):
            scores[person_index, face_index] = recognizer.match(
                reference, feature, cv.FaceRecognizerSF_FR_COSINE)
    return scores


def select_matches(scores: np.ndarray, names: list[str],
                   min_similarity: float, min_face_margin: float,
                   min_identity_margin: float) -> tuple[list[tuple[str, int, float]], list[str]]:
    if scores.shape[1] == 0:
        return [], []

    candidates = []
    for person_index, name in enumerate(names):
        ranked_faces = np.argsort(scores[person_index])[::-1]
        face_index = int(ranked_faces[0])
        score = float(scores[person_index, face_index])
        other_face = float(scores[person_index, ranked_faces[1]]) if len(ranked_faces) > 1 else float("-inf")
        if score >= min_similarity and score - other_face >= min_face_margin:
            candidates.append((name, face_index, score))

    matches = []
    occupied_faces = set()
    ambiguous_names = set()
    for name, face_index, score in sorted(candidates, key=lambda item: item[2], reverse=True):
        if face_index in occupied_faces:
            continue
        contenders = [item for item in candidates if item[1] == face_index]
        contenders.sort(key=lambda item: item[2], reverse=True)
        if len(contenders) > 1 and contenders[0][2] - contenders[1][2] < min_identity_margin:
            ambiguous_names.update(item[0] for item in contenders)
        else:
            matches.append(contenders[0])
        occupied_faces.add(face_index)

    matched_names = {name for name, _, _ in matches}
    review = sorted(ambiguous_names)
    for person_index, name in enumerate(names):
        if name in matched_names or name in ambiguous_names:
            continue
        best_index = int(np.argmax(scores[person_index]))
        if best_index not in occupied_faces and scores[person_index, best_index] >= min_similarity - 0.08:
            review.append(name)
    return matches, review


def build_prototypes(photos: list[Path], detector, recognizer,
                     references: dict[str, np.ndarray], min_similarity: float,
                     min_face_margin: float, min_identity_margin: float
                     ) -> dict[str, list[tuple[Path, np.ndarray]]]:
    prototypes = {name: [] for name in references}
    names = list(references)
    for path in photos:
        try:
            image = read_image(path)
            features = [face_feature(recognizer, image, face)
                        for face in detect_faces(detector, image)]
            scores = score_faces(features, recognizer, references)
            matches, _ = select_matches(scores, names, min_similarity,
                                        min_face_margin, min_identity_margin)
            for name, face_index, score in matches:
                if score >= PROTOTYPE_MIN_SIMILARITY:
                    prototypes[name].append((path, features[face_index]))
        except (OSError, ValueError, cv.error):
            continue
    return prototypes


def recover_matches(path: Path, features: list[np.ndarray], scores: np.ndarray,
                    matches: list[tuple[str, int, float]],
                    prototypes: dict[str, list[tuple[Path, np.ndarray]]],
                    recognizer, names: list[str], min_similarity: float,
                    min_identity_margin: float
                    ) -> tuple[list[tuple[str, int, float]], list[str]]:
    occupied = {face_index for _, face_index, _ in matches}
    matched_names = {name for name, _, _ in matches}
    candidates = []
    for person_index, name in enumerate(names):
        if name in matched_names:
            continue
        options = []
        for face_index, feature in enumerate(features):
            if face_index in occupied:
                continue
            extra_scores = [float(recognizer.match(prototype, feature,
                            cv.FaceRecognizerSF_FR_COSINE))
                            for source, prototype in prototypes[name] if source != path]
            direct_score = float(scores[person_index, face_index])
            enhanced_score = max([direct_score] + extra_scores)
            options.append((enhanced_score, face_index, direct_score, extra_scores))
        if not options:
            continue
        options.sort(reverse=True)
        score, face_index, direct, extra_scores = options[0]
        runner_up = options[1][0] if len(options) > 1 else float("-inf")
        margin = score - runner_up
        # A close portrait score needs independent support from another photo.
        # Otherwise a lookalike can block a better supported identity.
        supported_direct = (direct >= min_similarity and score >= min_similarity
                            and extra_scores and max(extra_scores) >= min_similarity
                            and margin >= 0.07)
        assisted = (score >= min_similarity and direct >= min_similarity - 0.15
                    and margin >= 0.10 and extra_scores
                    and max(extra_scores) >= min_similarity)
        multi_source = (len(extra_scores) >= 2
                        and direct >= min_similarity - 0.10
                        and score >= min_similarity - 0.07
                        and margin >= 0.10
                        and sorted(extra_scores, reverse=True)[1] >= min_similarity - 0.15
                        and max(extra_scores) >= min_similarity - 0.10)
        if supported_direct or assisted or multi_source:
            candidates.append((name, face_index, score, direct))

    recovered = []
    review = []
    for name, face_index, score, direct in sorted(candidates, key=lambda item: item[2], reverse=True):
        if face_index in occupied:
            continue
        contenders = sorted((item for item in candidates if item[1] == face_index),
                            key=lambda item: item[2], reverse=True)
        close_enhanced = (len(contenders) > 1
                          and contenders[0][2] - contenders[1][2] < min_identity_margin)
        clear_portrait = (len(contenders) > 1
                          and contenders[0][3] - contenders[1][3] >= min_identity_margin)
        if close_enhanced and not clear_portrait:
            review.extend(item[0] for item in contenders)
        else:
            recovered.append(contenders[0][:3])
        occupied.add(face_index)
    return recovered, review


def analyze_photo(path: Path, output_path: Path, detector, recognizer,
                  references: dict[str, np.ndarray], min_similarity: float,
                  min_face_margin: float, min_identity_margin: float,
                  prototypes: dict[str, list[tuple[Path, np.ndarray]]]) -> dict:
    image = read_image(path)
    faces = detect_faces(detector, image)
    features = [face_feature(recognizer, image, face) for face in faces]
    names = list(references)
    scores = score_faces(features, recognizer, references)
    matches, review = select_matches(scores, names, min_similarity,
                                     min_face_margin, min_identity_margin)
    recovered, extra_review = recover_matches(path, features, scores, matches,
                                              prototypes, recognizer, names,
                                              min_similarity, min_identity_margin)
    matches.extend(recovered)
    matches.sort(key=lambda item: item[2], reverse=True)
    matched_names = {name for name, _, _ in matches}
    review = sorted((set(review) | set(extra_review)) - matched_names)

    for name, face_index, _ in matches:
        x, y, w, h = [int(round(float(value))) for value in faces[face_index, :4]]
        color = COLORS[names.index(name) % len(COLORS)]
        cv.rectangle(image, (x, y), (x + w, y + h), color, 3)
        cv.putText(image, name, (x, max(16, y - 8)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    save_image(output_path, image)
    return {
        "photo": path.name,
        "faces_found": len(faces),
        "matched_count": len(matches),
        "matched_people": "; ".join(f"{name} ({score:.3f})" for name, _, score in matches),
        "recovered_people": "; ".join(name for name, _, _ in recovered),
        "review_people": "; ".join(review),
        "result": str(output_path.resolve()),
        "error": "",
    }


def main() -> None:
    # Keep Cyrillic diagnostics usable on Windows consoles configured for a
    # legacy code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Поиск нескольких людей на групповых фото")
    parser.add_argument("--person", action="append", metavar="NAME=FILE",
                        help="Имя и фото с одним лицом; можно повторять")
    parser.add_argument("--input", type=Path, default=GROUP_PHOTOS_DIR,
                        help="Папка групповых фото или один файл")
    parser.add_argument("--pattern", default="*",
                        help="Шаблон имён в папке (по умолчанию все изображения)")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results_all")
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    parser.add_argument("--min-face-margin", type=float, default=MIN_FACE_MARGIN)
    parser.add_argument("--min-identity-margin", type=float, default=MIN_IDENTITY_MARGIN)
    args = parser.parse_args()

    people = parse_people(args.person)
    photos = group_photos(args.input, args.pattern, list(people.values()))
    if not photos:
        raise ValueError("Групповые фото не найдены. Проверь --input и --pattern.")
    for model in (DETECTION_MODEL, RECOGNITION_MODEL):
        if not model.is_file():
            raise FileNotFoundError(f"Не найдена модель: {model}")

    detector = cv.FaceDetectorYN.create(str(DETECTION_MODEL), "", (320, 320),
                                        score_threshold=0.75, nms_threshold=0.3,
                                        top_k=5000)
    recognizer = cv.FaceRecognizerSF.create(str(RECOGNITION_MODEL), "")
    references = {name: load_references([path], detector, recognizer)[0]
                  for name, path in people.items()}
    prototypes = build_prototypes(photos, detector, recognizer, references,
                                  args.min_similarity, args.min_face_margin,
                                  args.min_identity_margin)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for photo in photos:
        try:
            row = analyze_photo(photo, args.output_dir / photo.name, detector,
                                recognizer, references, args.min_similarity,
                                args.min_face_margin, args.min_identity_margin,
                                prototypes)
        except (OSError, ValueError, cv.error) as exc:
            row = {"photo": photo.name, "faces_found": "", "matched_count": 0,
                   "matched_people": "", "recovered_people": "",
                   "review_people": "", "result": "",
                   "error": str(exc)}
        rows.append(row)
        print(f"{photo.name}: найдено {row['matched_count']} — "
              f"{row['matched_people'] or 'нет'}")

    report = args.output_dir / "report.csv"
    with report.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("photo", "faces_found",
                           "matched_count", "matched_people", "recovered_people", "review_people",
                           "result", "error"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nОбработано фото: {len(rows)}. Таблица: {report.resolve()}")


if __name__ == "__main__":
    main()
