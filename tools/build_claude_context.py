from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable

import csv


ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
}

SOURCE_FILES = [
    "main.py",
    "extractor.py",
    "preprocess.py",
    "train.py",
    "translator.py",
    "requirements.txt",
    "PROJECT_EXPLANATION.md",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_repo_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def build_tree(root: Path, max_depth: int = 3) -> list[str]:
    lines: list[str] = []

    def walk(current: Path, prefix: str = "", depth: int = 0) -> None:
        entries = []
        try:
            entries = sorted(
                [item for item in current.iterdir() if item.name not in EXCLUDED_DIRS],
                key=lambda item: (item.is_file(), item.name.lower()),
            )
        except PermissionError:
            return

        for index, entry in enumerate(entries):
            is_last = index == len(entries) - 1
            connector = "`-- " if is_last else "|-- "
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{prefix}{connector}{entry.name}{suffix}")
            if entry.is_dir() and depth + 1 < max_depth and entry.name not in EXCLUDED_DIRS:
                extension = "    " if is_last else "|   "
                walk(entry, prefix + extension, depth + 1)

    lines.append(f"{root.name}/")
    walk(root)
    return lines


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def summarize_csv(path: Path) -> list[str]:
    lines = [f"CSV summary for {path.relative_to(ROOT)}:"]
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            lines.append("- empty file")
            return lines

        row_count = 0
        preview_rows: list[list[str]] = []
        for row in reader:
            row_count += 1
            if len(preview_rows) < 3:
                preview_rows.append(row)

    if not header:
        lines.append("- empty file")
        return lines
    lines.append(f"- columns: {len(header)}")
    lines.append(f"- rows: {row_count}")
    lines.append(f"- header: {', '.join(header[:8])}{' ...' if len(header) > 8 else ''}")
    if preview_rows:
        lines.append("- preview:")
        for row in preview_rows:
            preview = ", ".join(row[:8])
            if len(row) > 8:
                preview += ", ..."
            lines.append(f"  - {preview}")
    return lines


def summarize_notebook(path: Path) -> list[str]:
    lines = [f"Notebook summary for {path.relative_to(ROOT)}:"]
    try:
        payload = json.loads(read_text(path))
    except json.JSONDecodeError:
        lines.append("- invalid notebook JSON")
        return lines
    cells = payload.get("cells", [])
    counts = Counter(cell.get("cell_type", "unknown") for cell in cells)
    lines.append(f"- total cells: {len(cells)}")
    for cell_type, count in sorted(counts.items()):
        lines.append(f"- {cell_type} cells: {count}")
    for idx, cell in enumerate(cells[:3], start=1):
        source = "".join(cell.get("source", []))
        source = source.strip().splitlines()[0] if source.strip() else "<empty>"
        lines.append(f"- cell {idx} first line: {source}")
    return lines


def summarize_dataset(root: Path) -> list[str]:
    dataset_root = root / "data" / "dataset"
    lines = ["Dataset summary:"]
    if not dataset_root.exists():
        lines.append("- data/dataset is missing")
        return lines

    label_counts: dict[str, int] = {}
    image_total = 0
    for label_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.isdigit()):
        count = sum(1 for item in label_dir.iterdir() if item.suffix.lower() in IMAGE_EXTENSIONS)
        label_counts[label_dir.name] = count
        image_total += count

    lines.append(f"- labels: {len(label_counts)}")
    lines.append(f"- images: {image_total}")
    if label_counts:
        lines.append(f"- per label: {label_counts}")
    return lines


def summarize_artifacts(root: Path) -> list[str]:
    lines = ["Artifacts:"]
    model_path = root / "model.pkl"
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        lines.append(f"- model.pkl: {size_mb:.2f} MB")
    else:
        lines.append("- model.pkl: missing")

    landmarks_path = root / "data" / "landmarks.csv"
    if landmarks_path.exists():
        size_mb = landmarks_path.stat().st_size / (1024 * 1024)
        lines.append(f"- data/landmarks.csv: {size_mb:.2f} MB")
        lines.extend(summarize_csv(landmarks_path))
    else:
        lines.append("- data/landmarks.csv: missing")

    return lines


def detect_doc_drift(root: Path) -> list[str]:
    lines = ["Potential documentation drift:"]
    train_text = read_text(root / "train.py") if (root / "train.py").exists() else ""
    docs_text = read_text(root / "PROJECT_EXPLANATION.md") if (root / "PROJECT_EXPLANATION.md").exists() else ""
    if "RandomForestClassifier" in train_text and "KNeighborsClassifier" in docs_text:
        lines.append(
            "- PROJECT_EXPLANATION.md still describes KNN, but train.py now trains a RandomForestClassifier."
        )
    else:
        lines.append("- no obvious mismatch detected")
    return lines


def format_source_file(path: Path) -> str:
    rel = path.relative_to(ROOT)
    content = read_text(path)
    return f"### {rel}\n\n```text\n{content}\n```\n"


def build_report(root: Path) -> str:
    parts: list[str] = []
    parts.append("# Claude Codebase Context")
    parts.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    parts.append(f"Repository root: {root}")

    parts.append("\n## Tree")
    parts.extend(build_tree(root))

    parts.append("\n## Overview")
    parts.append(
        "This repository is an ISL-to-Kannada hand-sign recognition app. "
        "The pipeline is: extract hand landmarks from images/webcam frames, "
        "build a landmark CSV, train a classifier, and run real-time inference in OpenCV."
    )

    parts.append("\n## Runtime Flow")
    parts.append("1. preprocess.py reads data/dataset/<label>/* images and writes data/landmarks.csv.")
    parts.append("2. train.py loads data/landmarks.csv, trains a RandomForestClassifier, and saves model.pkl.")
    parts.append("3. main.py loads model.pkl, opens webcam 0, predicts a digit, and renders Kannada text.")

    parts.append("\n## Key Notes")
    parts.append("- extractor.py supports MediaPipe Solutions first, then MediaPipe Tasks as a fallback.")
    parts.append("- main.py expects a Kannada font under assets/fonts or in the project root.")
    parts.append("- translator.py maps digits 0-9 to Kannada words.")
    parts.append("- The project uses normalized 63-value landmark vectors: 21 landmarks x (x, y, z).")

    parts.append("\n## Summary")
    parts.extend(summarize_dataset(root))
    parts.extend(summarize_artifacts(root))
    parts.extend(detect_doc_drift(root))

    parts.append("\n## Source Files")
    for name in SOURCE_FILES:
        path = root / name
        if path.exists():
            parts.append(format_source_file(path))

    notebook_path = root / "graphs.ipynb"
    if notebook_path.exists():
        parts.append("## Notebook Summary")
        parts.extend(summarize_notebook(notebook_path))

    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a Claude-friendly markdown summary of the ISLtoKan repository."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional file path to write the generated context markdown.",
    )
    args = parser.parse_args()

    report = build_report(ROOT)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()