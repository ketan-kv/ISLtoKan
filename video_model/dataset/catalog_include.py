"""
INCLUDE Dataset Catalog Builder
================================
Scans the INCLUDE Indian Sign Language dataset directory, extracts per-video
metadata (duration, FPS, resolution, file size, format), infers signer groups
from MVI serial-number ranges, and outputs:

  - metadata CSV  : include_metadata.csv
  - summary JSON  : include_summary.json
  - printed report: category counts, class counts, videos-per-class stats,
                    corrupted / unreadable file list.

Usage
-----
    python video_model/dataset/catalog_include.py
    python video_model/dataset/catalog_include.py --dataset "INCLUDE dataset"
    python video_model/dataset/catalog_include.py --dataset "INCLUDE dataset" --out-dir output/

The script auto-detects the dataset root relative to the project root
(parent of this file's parent-parent directory).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Optional tqdm progress bar (graceful fallback)
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

import cv2

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mov", ".mp4", ".avi", ".mkv", ".webm")

# MVI number clustering heuristic: consecutive numbers within this gap
# belong to the same "signer session".
SIGNER_GAP_THRESHOLD: int = 20

SIGNER_LABEL_PREFIX: str = "S"          # S01, S02 ...
UNKNOWN_SIGNER: str = "unknown"

# Column order for the output CSV
CSV_COLUMNS: List[str] = [
    "video_path",
    "filename",
    "category",
    "class_id",
    "class_name",
    "signer_id",
    "format",
    "file_size_bytes",
    "width",
    "height",
    "fps",
    "total_frames",
    "duration_s",
    "readable",
    "error",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_class_id_and_name(folder_name: str) -> Tuple[Optional[int], str]:
    """
    Parse a class folder name like '1. Dog' or '48. Hello' into
    (class_id, class_name).  Returns (None, folder_name) if it doesn't match.
    """
    m = re.match(r"^(\d+)[.\s]+(.+)$", folder_name.strip())
    if m:
        return int(m.group(1)), m.group(2).strip()
    return None, folder_name.strip()


def _extract_mvi_number(filename: str) -> Optional[int]:
    """
    Extract the numeric serial from filenames like 'MVI_2978.MOV'.
    Returns None if the pattern doesn't match.
    """
    m = re.match(r"MVI_(\d+)\.\w+$", filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def _infer_signers(video_numbers: List[Optional[int]]) -> List[str]:
    """
    Assign signer IDs to a list of MVI serial numbers by clustering consecutive
    runs (gap <= SIGNER_GAP_THRESHOLD).  Files without an MVI number get
    UNKNOWN_SIGNER.

    Returns a list of signer label strings, same length as input.
    """
    indexed = [(i, n) for i, n in enumerate(video_numbers) if n is not None]
    indexed.sort(key=lambda x: x[1])

    label_map: Dict[int, str] = {}
    signer_counter = 0

    if indexed:
        current_cluster: List[int] = [indexed[0][0]]
        prev_number = indexed[0][1]
        signer_counter += 1
        current_label = f"{SIGNER_LABEL_PREFIX}{signer_counter:02d}"

        for idx, num in indexed[1:]:
            if num - prev_number <= SIGNER_GAP_THRESHOLD:
                current_cluster.append(idx)
            else:
                for ci in current_cluster:
                    label_map[ci] = current_label
                signer_counter += 1
                current_label = f"{SIGNER_LABEL_PREFIX}{signer_counter:02d}"
                current_cluster = [idx]
            prev_number = num

        # Final cluster
        for ci in current_cluster:
            label_map[ci] = current_label

    result = []
    for i in range(len(video_numbers)):
        result.append(label_map.get(i, UNKNOWN_SIGNER))
    return result


def _probe_video(path: Path) -> Dict[str, Any]:
    """
    Open a video with OpenCV and read its properties.
    Returns a dict with width, height, fps, total_frames, duration_s,
    readable (bool), and error (str or None).
    """
    cap = cv2.VideoCapture(str(path))
    props: Dict[str, Any] = {
        "width": None,
        "height": None,
        "fps": None,
        "total_frames": None,
        "duration_s": None,
        "readable": False,
        "error": None,
    }
    try:
        if not cap.isOpened():
            props["error"] = "cv2.VideoCapture could not open the file"
            return props

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_raw = cap.get(cv2.CAP_PROP_FPS)
        frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if w <= 0 or h <= 0:
            props["error"] = f"Invalid resolution reported: {w}x{h}"
            return props

        fps = round(fps_raw, 4) if fps_raw > 0 else None
        total_frames = int(frames_raw) if frames_raw > 0 else None
        duration_s: Optional[float] = None
        if fps and total_frames:
            duration_s = round(total_frames / fps, 4)

        props.update({
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": total_frames,
            "duration_s": duration_s,
            "readable": True,
        })
    except Exception as exc:  # noqa: BLE001
        props["error"] = str(exc)
    finally:
        cap.release()
    return props


# ---------------------------------------------------------------------------
# Core scanner
# ---------------------------------------------------------------------------

def scan_dataset(dataset_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Walk the INCLUDE dataset directory tree and collect metadata for every
    video file.

    Expected layout
    ---------------
    <dataset_root>/
        <Category>/
            <ClassID>. <ClassName>/
                MVI_XXXX.MOV
                MVI_XXXX.MP4
                ...

    Returns
    -------
    records   : List[dict]  -- one entry per video file
    corrupted : List[dict]  -- subset of records where readable == False
    """
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    categories = sorted(
        [d for d in dataset_root.iterdir() if d.is_dir()],
        key=lambda d: d.name.lower(),
    )

    if not categories:
        raise ValueError(f"No category directories found under {dataset_root}")

    print(f"\n[INCLUDE Catalog] Dataset root : {dataset_root}")
    print(f"[INCLUDE Catalog] Categories found ({len(categories)}): "
          f"{', '.join(c.name for c in categories)}")
    print()

    all_records: List[Dict[str, Any]] = []
    corrupted: List[Dict[str, Any]] = []

    for cat_dir in categories:
        category_name = cat_dir.name

        class_dirs = sorted(
            [d for d in cat_dir.iterdir() if d.is_dir()],
            key=lambda d: (
                _extract_class_id_and_name(d.name)[0] or 0,
                d.name,
            ),
        )

        for cls_dir in class_dirs:
            class_id, class_name = _extract_class_id_and_name(cls_dir.name)

            video_files = sorted(
                [
                    f for f in cls_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
                ],
                key=lambda f: f.name,
            )

            if not video_files:
                continue

            mvi_numbers = [_extract_mvi_number(f.name) for f in video_files]
            signer_ids = _infer_signers(mvi_numbers)

            for video_file, signer_id in tqdm(
                zip(video_files, signer_ids),
                total=len(video_files),
                desc=f"  {category_name}/{cls_dir.name[:30]}",
                leave=False,
                unit="vid",
            ):
                props = _probe_video(video_file)

                record: Dict[str, Any] = {
                    "video_path": str(video_file.resolve()),
                    "filename": video_file.name,
                    "category": category_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "signer_id": signer_id,
                    "format": video_file.suffix.upper().lstrip("."),
                    "file_size_bytes": video_file.stat().st_size,
                    **props,
                }
                all_records.append(record)
                if not props["readable"]:
                    corrupted.append(record)

    return all_records, corrupted


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_csv(records: List[Dict[str, Any]], out_path: Path) -> None:
    """Write per-video metadata to a CSV file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Metadata CSV  --> {out_path}")


def _safe_stat(values: List[float]) -> Dict[str, Any]:
    """Return min, max, mean, median for a list of numbers."""
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None}
    s = sorted(values)
    n = len(s)
    mid = n // 2
    median = s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2
    return {
        "min": round(min(s), 4),
        "max": round(max(s), 4),
        "mean": round(sum(s) / n, 4),
        "median": round(median, 4),
    }


def build_summary(
    records: List[Dict[str, Any]],
    corrupted: List[Dict[str, Any]],
    dataset_root: Path,
) -> Dict[str, Any]:
    """Compute aggregate statistics over all records."""

    category_info: Dict[str, Any] = defaultdict(lambda: {
        "class_count": 0,
        "video_count": 0,
        "classes": defaultdict(int),
    })

    for r in records:
        cat = r["category"]
        cls = r["class_name"]
        category_info[cat]["video_count"] += 1
        category_info[cat]["classes"][cls] += 1

    for cat, info in category_info.items():
        info["class_count"] = len(info["classes"])

    videos_per_class: List[int] = []
    for info in category_info.values():
        videos_per_class.extend(info["classes"].values())

    vpc_stat = _safe_stat([float(v) for v in videos_per_class])

    readable = [r for r in records if r["readable"]]
    durations = [r["duration_s"] for r in readable if r["duration_s"] is not None]
    fpses = [r["fps"] for r in readable if r["fps"] is not None]
    widths = [r["width"] for r in readable if r["width"] is not None]
    heights = [r["height"] for r in readable if r["height"] is not None]

    res_groups: Dict[str, int] = defaultdict(int)
    for r in readable:
        if r["width"] and r["height"]:
            res_groups[f"{r['width']}x{r['height']}"] += 1

    fmt_groups: Dict[str, int] = defaultdict(int)
    for r in records:
        fmt_groups[r["format"]] += 1

    signer_counts: Dict[str, int] = defaultdict(int)
    for r in records:
        signer_counts[r["signer_id"]] += 1

    category_summary: Dict[str, Any] = {}
    for cat, info in sorted(category_info.items()):
        category_summary[cat] = {
            "class_count": info["class_count"],
            "video_count": info["video_count"],
            "videos_per_class": dict(sorted(info["classes"].items())),
        }

    summary = {
        "dataset_root": str(dataset_root.resolve()),
        "scan_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "totals": {
            "categories": len(category_info),
            "classes": sum(info["class_count"] for info in category_info.values()),
            "videos": len(records),
            "readable_videos": len(readable),
            "corrupted_videos": len(corrupted),
        },
        "videos_per_class_stats": vpc_stat,
        "video_specs": {
            "duration_s": _safe_stat(durations),
            "fps": _safe_stat(fpses),
            "width_px": _safe_stat([float(w) for w in widths]),
            "height_px": _safe_stat([float(h) for h in heights]),
            "resolutions": dict(sorted(res_groups.items(), key=lambda x: -x[1])),
            "formats": dict(sorted(fmt_groups.items(), key=lambda x: -x[1])),
        },
        "inferred_signers": {
            "unique_signer_ids": len(signer_counts),
            "note": (
                "Signer IDs are inferred by clustering consecutive MVI serial "
                "numbers within each word class (gap threshold="
                f"{SIGNER_GAP_THRESHOLD}). They are NOT from official metadata."
            ),
            "videos_per_signer": dict(sorted(signer_counts.items())),
        },
        "corrupted_files": [
            {
                "path": r["video_path"],
                "category": r["category"],
                "class_name": r["class_name"],
                "error": r["error"],
            }
            for r in corrupted
        ],
        "categories": category_summary,
    }
    return summary


def write_json(summary: Dict[str, Any], out_path: Path) -> None:
    """Write summary to a JSON file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[OK] Summary JSON  --> {out_path}")


# ---------------------------------------------------------------------------
# Human-readable console report
# ---------------------------------------------------------------------------

def print_report(summary: Dict[str, Any]) -> None:
    """Print a structured summary to stdout."""
    t = summary["totals"]
    vpc = summary["videos_per_class_stats"]
    specs = summary["video_specs"]
    dur = specs["duration_s"]
    fps_s = specs["fps"]
    res = specs["resolutions"]

    sep = "-" * 60

    print()
    print("=" * 60)
    print("  INCLUDE DATASET -- CATALOG REPORT")
    print("=" * 60)
    print(f"  Dataset root     : {summary['dataset_root']}")
    print(f"  Scanned at       : {summary['scan_timestamp']}")
    print(sep)

    print(f"\n  TOTALS")
    print(f"    Categories       : {t['categories']}")
    print(f"    Word classes     : {t['classes']}")
    print(f"    Total videos     : {t['videos']}")
    print(f"    Readable videos  : {t['readable_videos']}")
    print(f"    Corrupted/unread : {t['corrupted_videos']}")

    print(f"\n  VIDEOS PER CLASS")
    print(f"    Min              : {vpc['min']:.0f}")
    print(f"    Max              : {vpc['max']:.0f}")
    print(f"    Mean             : {vpc['mean']:.1f}")
    print(f"    Median           : {vpc['median']:.0f}")

    print(f"\n  VIDEO SPECS  (readable files only)")
    if dur["min"] is not None:
        print(f"    Duration (s)     : {dur['min']:.2f} - {dur['max']:.2f}  "
              f"(mean {dur['mean']:.2f})")
    if fps_s["min"] is not None:
        print(f"    FPS              : {fps_s['min']:.2f} - {fps_s['max']:.2f}  "
              f"(mean {fps_s['mean']:.2f})")
    print(f"    Resolutions :")
    for res_str, cnt in list(res.items())[:8]:
        print(f"      {res_str:<14} {cnt:>5} videos")

    print(f"\n  FILE FORMATS")
    for fmt, cnt in specs["formats"].items():
        print(f"    .{fmt:<8} {cnt:>5} videos")

    sig = summary["inferred_signers"]
    print(f"\n  INFERRED SIGNERS  (heuristic -- not from official metadata)")
    print(f"    Unique signer IDs per class  : {sig['unique_signer_ids']}")
    print(f"    Note: {sig['note']}")

    print(f"\n  CLASSES PER CATEGORY")
    for cat, info in summary["categories"].items():
        print(f"    {cat:<30}  {info['class_count']:>3} classes  "
              f"{info['video_count']:>5} videos")

    if t["corrupted_videos"] > 0:
        print(f"\n  [!] CORRUPTED / UNREADABLE FILES  ({t['corrupted_videos']})")
        for cf in summary["corrupted_files"]:
            print(f"    [{cf['category']} / {cf['class_name']}]  "
                  f"{Path(cf['path']).name}")
            print(f"      Error: {cf['error']}")
    else:
        print(f"\n  [OK] No corrupted or unreadable files detected.")

    print()
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _resolve_dataset_root(cli_path: Optional[str]) -> Path:
    """
    Resolve the dataset root from CLI arg or auto-detect relative to the
    project root (two levels up from this file: video_model/dataset/).
    """
    if cli_path:
        p = Path(cli_path)
        if p.is_absolute():
            return p
        return Path.cwd() / p

    script_dir = Path(__file__).resolve().parent          # video_model/dataset/
    project_root = script_dir.parent.parent               # project root
    default = project_root / "INCLUDE dataset"
    return default


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Catalog the INCLUDE ISL dataset and output metadata CSV + JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        metavar="PATH",
        default=None,
        help="Path to the INCLUDE dataset root (default: auto-detected).",
    )
    parser.add_argument(
        "--out-dir",
        metavar="DIR",
        default=None,
        help=(
            "Output directory for CSV and JSON files "
            "(default: same directory as this script)."
        ),
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        default=False,
        help=(
            "Skip OpenCV probing (skip duration/FPS/resolution extraction). "
            "Useful for a fast structural-only scan."
        ),
    )
    args = parser.parse_args(argv)

    dataset_root = _resolve_dataset_root(args.dataset)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        script_dir = Path(__file__).resolve().parent
        out_dir = script_dir

    csv_path = out_dir / "include_metadata.csv"
    json_path = out_dir / "include_summary.json"

    if args.no_probe:
        print("[WARNING] --no-probe: Video specs (duration, FPS, resolution) "
              "will be NULL in the output.")

        def _null_probe(path: Path) -> Dict[str, Any]:  # noqa: ARG001
            return {
                "width": None, "height": None, "fps": None,
                "total_frames": None, "duration_s": None,
                "readable": True, "error": None,
            }

        # Override the module-level function via globals() so this works
        # both when run as __main__ and when imported as a module.
        globals()["_probe_video"] = _null_probe

    t0 = time.time()
    try:
        records, corrupted = scan_dataset(dataset_root)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    elapsed = time.time() - t0
    print(f"\n  Scan complete in {elapsed:.1f}s  |  "
          f"{len(records)} videos  |  {len(corrupted)} corrupted")

    summary = build_summary(records, corrupted, dataset_root)
    print_report(summary)

    write_csv(records, csv_path)
    write_json(summary, json_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
