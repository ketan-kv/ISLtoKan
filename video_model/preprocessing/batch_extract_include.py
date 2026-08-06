"""
Batch INCLUDE video → .npy landmark extractor.

For each INCLUDE video file, runs MediaPipe Holistic per frame and saves a
(T, 345) float32 array as a .npy file under:

    video_model/preprocessing/processed/include/<Category>/<word>/<stem>.npy

Dataset source is parameterised (--dataset flag), not hard-coded, so the same
script can be pointed at any dataset following the INCLUDE folder layout:

    <dataset_root>/
        <Category>/
            <ID>. <Word>/
                MVI_XXXX.MOV | .MP4

Usage
-----
    # Auto-detect dataset root (looks for "INCLUDE dataset" next to project root)
    python video_model/preprocessing/batch_extract_include.py

    # Explicit path
    python video_model/preprocessing/batch_extract_include.py \\
        --dataset "D:/ISLtoKan/INCLUDE dataset" \\
        --out-dir  "video_model/preprocessing/processed/include"

    # Resume a previous run (skip already-saved .npy files)
    python video_model/preprocessing/batch_extract_include.py --resume

    # Quick smoke test on 5 videos
    python video_model/preprocessing/batch_extract_include.py --limit 5

    # Resize frames before processing (speeds up extraction significantly)
    python video_model/preprocessing/batch_extract_include.py --resize-width 640

    # Parallel workers (each spawns its own MediaPipe instance)
    python video_model/preprocessing/batch_extract_include.py --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap so the script can be run directly (python batch_extract...)
# ---------------------------------------------------------------------------
_HERE        = Path(__file__).resolve().parent          # video_model/preprocessing/
_PROJECT     = _HERE.parent.parent                      # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.preprocessing.holistic_extractor import (  # noqa: E402
    HolisticExtractor,
    FEATURE_DIM,
)

# ---------------------------------------------------------------------------
# Optional tqdm
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mov", ".mp4", ".avi", ".mkv", ".webm")

DEFAULT_DATASET_NAME = "INCLUDE dataset"
DEFAULT_OUT_SUBPATH  = Path("video_model/preprocessing/processed/include")

DEFAULT_RESIZE_WIDTH  = 640     # resize frames to this width before Holistic
DEFAULT_WORKERS       = 1       # single-process by default (safest)
DEFAULT_MODEL_COMPLEXITY = 1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("batch_extract")


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def _extract_class_name(folder_name: str) -> str:
    """Strip leading 'N. ' prefix from a class folder name."""
    m = re.match(r"^\d+[.\s]+(.+)$", folder_name.strip())
    return m.group(1).strip() if m else folder_name.strip()


def collect_video_tasks(
    dataset_root: Path,
    out_dir: Path,
    resume: bool = False,
    limit: Optional[int] = None,
) -> List[Dict]:
    """
    Walk dataset_root and build a list of extraction task dicts.

    Each task dict has keys:
      video_path  : Path   — source video file
      out_path    : Path   — destination .npy path
      category    : str
      class_name  : str
    """
    tasks: List[Dict] = []

    categories = sorted(
        [d for d in dataset_root.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )

    for cat_dir in categories:
        class_dirs = sorted(
            [d for d in cat_dir.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )
        for cls_dir in class_dirs:
            class_name = _extract_class_name(cls_dir.name)
            # Sanitize for filesystem (replace special chars)
            safe_cls = re.sub(r'[<>:"/\\|?*]', "_", class_name)
            out_cls_dir = out_dir / cat_dir.name / safe_cls

            video_files = sorted(
                [f for f in cls_dir.iterdir()
                 if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS],
                key=lambda f: f.name,
            )

            for vf in video_files:
                out_path = out_cls_dir / (vf.stem + ".npy")
                if resume and out_path.exists():
                    continue
                tasks.append({
                    "video_path": vf,
                    "out_path":   out_path,
                    "category":   cat_dir.name,
                    "class_name": class_name,
                })
                if limit and len(tasks) >= limit:
                    return tasks

    return tasks


# ---------------------------------------------------------------------------
# Per-video extraction (designed to be picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _extract_one_video(
    video_path: Path,
    out_path: Path,
    resize_width: int,
    model_complexity: int,
) -> Tuple[bool, str, int]:
    """
    Extract landmarks from a single video and save as .npy.

    Returns (success, error_message, num_frames).
    Designed to be called from worker processes (creates its own MediaPipe instance).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"Cannot open: {video_path}", 0

    extractor = HolisticExtractor(model_complexity=model_complexity)
    frames: List[np.ndarray] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Resize if requested (preserves aspect ratio)
            if resize_width > 0:
                h, w = frame.shape[:2]
                if w != resize_width:
                    scale = resize_width / w
                    new_h = max(1, int(h * scale))
                    frame = cv2.resize(frame, (resize_width, new_h),
                                       interpolation=cv2.INTER_LINEAR)

            vec = extractor.extract_frame(frame)
            frames.append(vec)

    except Exception as exc:
        cap.release()
        extractor.close()
        return False, str(exc), len(frames)
    finally:
        cap.release()
        extractor.close()

    if not frames:
        return False, "No frames read", 0

    arr = np.stack(frames, axis=0).astype(np.float32)  # (T, 345)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), arr)

    return True, "", len(frames)


# ---------------------------------------------------------------------------
# Worker entry point (module-level so ProcessPoolExecutor can pickle it)
# ---------------------------------------------------------------------------

def _worker(task_and_config: Tuple[Dict, int, int]) -> Dict:
    """Top-level worker called by ProcessPoolExecutor."""
    task, resize_width, model_complexity = task_and_config
    success, error, nframes = _extract_one_video(
        task["video_path"],
        task["out_path"],
        resize_width,
        model_complexity,
    )
    return {
        "video_path": str(task["video_path"]),
        "out_path":   str(task["out_path"]),
        "category":   task["category"],
        "class_name": task["class_name"],
        "success":    success,
        "error":      error,
        "nframes":    nframes,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch(
    tasks: List[Dict],
    resize_width: int,
    model_complexity: int,
    workers: int,
) -> List[Dict]:
    """Process all tasks and return a list of result dicts."""
    results: List[Dict] = []

    packed = [(t, resize_width, model_complexity) for t in tasks]

    if workers <= 1:
        # Single-process — simpler, safer, easier to debug
        for pack in tqdm(packed, desc="Extracting", unit="video"):
            results.append(_worker(pack))
    else:
        # Multi-process — each worker owns its own MediaPipe instance
        log.info("Spawning %d worker processes...", workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_worker, p): p[0] for p in packed}
            pbar = tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="Extracting",
                unit="video",
            )
            for fut in pbar:
                try:
                    results.append(fut.result())
                except Exception as exc:
                    task = futures[fut]
                    results.append({
                        "video_path": str(task["video_path"]),
                        "out_path":   str(task["out_path"]),
                        "category":   task["category"],
                        "class_name": task["class_name"],
                        "success":    False,
                        "error":      f"Worker exception: {exc}",
                        "nframes":    0,
                    })

    return results


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def print_summary(results: List[Dict], elapsed: float, out_dir: Path) -> None:
    """Print a human-readable extraction summary."""
    ok       = [r for r in results if r["success"]]
    failed   = [r for r in results if not r["success"]]
    total_f  = sum(r["nframes"] for r in ok)
    fps_avg  = total_f / elapsed if elapsed > 0 else 0

    print()
    print("=" * 62)
    print("  INCLUDE BATCH EXTRACTION -- COMPLETE")
    print("=" * 62)
    print(f"  Total tasks          : {len(results)}")
    print(f"  Successfully saved   : {len(ok)}")
    print(f"  Failed               : {len(failed)}")
    print(f"  Total frames written : {total_f:,}")
    print(f"  Elapsed time         : {elapsed:.1f}s")
    print(f"  Throughput           : {fps_avg:.0f} frames/s")
    print(f"  Output directory     : {out_dir}")
    print(f"  Feature dim per frame: {FEATURE_DIM}")

    if failed:
        print(f"\n  [!] FAILED VIDEOS  ({len(failed)})")
        for r in failed[:20]:
            print(f"    {Path(r['video_path']).name:<30}  {r['error']}")
        if len(failed) > 20:
            print(f"    ... and {len(failed) - 20} more.")

    print()
    print("=" * 62)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_dataset_root(cli_path: Optional[str]) -> Path:
    if cli_path:
        p = Path(cli_path)
        return p if p.is_absolute() else Path.cwd() / p
    return _PROJECT / DEFAULT_DATASET_NAME


def _resolve_out_dir(cli_path: Optional[str]) -> Path:
    if cli_path:
        p = Path(cli_path)
        return p if p.is_absolute() else Path.cwd() / p
    return _PROJECT / DEFAULT_OUT_SUBPATH


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-extract MediaPipe Holistic landmarks from INCLUDE videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset", metavar="PATH", default=None,
        help=f"Path to INCLUDE dataset root (default: auto-detect '{DEFAULT_DATASET_NAME}').",
    )
    parser.add_argument(
        "--out-dir", metavar="DIR", default=None,
        help=f"Output directory for .npy files (default: {DEFAULT_OUT_SUBPATH}).",
    )
    parser.add_argument(
        "--resize-width", metavar="W", type=int, default=DEFAULT_RESIZE_WIDTH,
        help=(
            f"Resize video frames to this width before processing "
            f"(0 = no resize, default: {DEFAULT_RESIZE_WIDTH}). "
            "Smaller = faster; 640 gives good quality/speed balance."
        ),
    )
    parser.add_argument(
        "--workers", metavar="N", type=int, default=DEFAULT_WORKERS,
        help=(
            f"Number of parallel worker processes (default: {DEFAULT_WORKERS}). "
            "Each spawns its own MediaPipe instance. Use 1 for debugging."
        ),
    )
    parser.add_argument(
        "--model-complexity", metavar="N", type=int,
        default=DEFAULT_MODEL_COMPLEXITY, choices=[0, 1, 2],
        help="MediaPipe Holistic model complexity: 0=lite, 1=full, 2=heavy (default: 1).",
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Skip videos whose .npy already exists.",
    )
    parser.add_argument(
        "--limit", metavar="N", type=int, default=None,
        help="Process only the first N videos (useful for smoke tests).",
    )

    args = parser.parse_args(argv)

    dataset_root = _resolve_dataset_root(args.dataset)
    out_dir      = _resolve_out_dir(args.out_dir)

    if not dataset_root.is_dir():
        log.error("Dataset root not found: %s", dataset_root)
        return 1

    log.info("Dataset root   : %s", dataset_root)
    log.info("Output dir     : %s", out_dir)
    log.info("Resize width   : %s", args.resize_width if args.resize_width > 0 else "no resize")
    log.info("Workers        : %d", args.workers)
    log.info("Model complex. : %d", args.model_complexity)
    log.info("Resume mode    : %s", args.resume)
    log.info("Limit          : %s", args.limit or "none")

    # Collect tasks
    log.info("Scanning dataset...")
    tasks = collect_video_tasks(
        dataset_root,
        out_dir,
        resume=args.resume,
        limit=args.limit,
    )

    if not tasks:
        log.info("No videos to process (all done or dataset empty).")
        return 0

    log.info("Found %d videos to process.", len(tasks))

    # Run extraction
    t0 = time.time()
    results = run_batch(
        tasks,
        resize_width=args.resize_width,
        model_complexity=args.model_complexity,
        workers=args.workers,
    )
    elapsed = time.time() - t0

    print_summary(results, elapsed, out_dir)

    # Return non-zero if any failures
    n_failed = sum(1 for r in results if not r["success"])
    return 1 if n_failed > 0 else 0


if __name__ == "__main__":
    # On Windows, ProcessPoolExecutor requires the freeze_support guard.
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
