"""
Build vocab.json for the INCLUDE ISL dataset.

Reads the include_metadata.csv / include_summary.json produced by
catalog_include.py and writes vocab.json:

    {
      "label_to_idx": {"<class_name>": <int>, ...},
      "idx_to_label": {"<int>": "<class_name>", ...},
      "metadata": { ... }
    }

Labels are sorted alphabetically (stable across runs, deterministic).
A category-qualified key "<Category>/<ClassName>" is also stored so
classes with identical names in different categories are unambiguous.

Thresholds
----------
--warn-threshold N   flag classes with fewer than N videos (default 10)

Usage
-----
    python video_model/dataset/build_vocab.py
    python video_model/dataset/build_vocab.py --warn-threshold 12
    python video_model/dataset/build_vocab.py --include-summary path/to/include_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Paths (relative to project root, two levels up from this file)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                  # video_model/dataset/
_PROJECT = _HERE.parent.parent                           # project root

DEFAULT_SUMMARY   = _HERE / "include_summary.json"
DEFAULT_OUT_VOCAB = _HERE / "vocab.json"

DEFAULT_WARN_THRESHOLD = 10   # flag classes with fewer videos than this


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def load_class_list(summary_path: Path) -> List[Tuple[str, str, int]]:
    """
    Parse include_summary.json and return a sorted list of
    (category, class_name, video_count) tuples.
    """
    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)

    rows: List[Tuple[str, str, int]] = []
    for cat, info in summary["categories"].items():
        for cls_name, cnt in info["videos_per_class"].items():
            rows.append((cat, cls_name, cnt))

    return rows


def build_vocab(
    rows: List[Tuple[str, str, int]],
    warn_threshold: int = DEFAULT_WARN_THRESHOLD,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Build the vocab mapping from the class list.

    Sort order: alphabetical by class_name (case-insensitive),
    tie-broken by category name.

    Returns
    -------
    vocab   : dict with keys label_to_idx, idx_to_label, metadata
    flagged : list of {category, class_name, video_count} dicts for thin classes
    """
    # Sort: (class_name.lower(), category) for stable, alphabetical ordering
    sorted_rows = sorted(rows, key=lambda r: (r[1].lower(), r[0]))

    label_to_idx: Dict[str, int] = {}
    idx_to_label: Dict[str, str] = {}
    # Also keep a category-qualified mapping for full disambiguation
    qualified_to_idx: Dict[str, int] = {}
    idx_to_qualified: Dict[str, str] = {}
    idx_to_meta: Dict[str, Dict[str, Any]] = {}

    flagged: List[Dict[str, Any]] = []

    for idx, (cat, cls, cnt) in enumerate(sorted_rows):
        label_to_idx[cls] = idx
        idx_to_label[str(idx)] = cls

        qualified = f"{cat}/{cls}"
        qualified_to_idx[qualified] = idx
        idx_to_qualified[str(idx)] = qualified

        idx_to_meta[str(idx)] = {
            "category": cat,
            "class_name": cls,
            "video_count": cnt,
        }

        if cnt < warn_threshold:
            flagged.append({
                "idx": idx,
                "category": cat,
                "class_name": cls,
                "video_count": cnt,
            })

    total_videos = sum(r[2] for r in rows)

    vocab: Dict[str, Any] = {
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "qualified_to_idx": qualified_to_idx,
        "idx_to_qualified": idx_to_qualified,
        "idx_to_meta": idx_to_meta,
        "metadata": {
            "dataset": "INCLUDE",
            "description": (
                "Indian Sign Language (ISL) dataset. "
                "Labels are canonical class names from folder metadata. "
                "Sorted alphabetically (case-insensitive) then by category."
            ),
            "num_classes": len(label_to_idx),
            "total_videos": total_videos,
            "warn_threshold": warn_threshold,
            "num_flagged_thin_classes": len(flagged),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }

    return vocab, flagged


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_report(
    vocab: Dict[str, Any],
    flagged: List[Dict[str, Any]],
    warn_threshold: int,
    out_path: Path,
) -> None:
    meta = vocab["metadata"]
    n = meta["num_classes"]
    total = meta["total_videos"]

    print()
    print("=" * 62)
    print("  INCLUDE vocab.json  --  BUILD REPORT")
    print("=" * 62)
    print(f"  Total word classes : {n}")
    print(f"  Total videos       : {total}")
    print(f"  Avg videos/class   : {total / n:.1f}")
    print(f"  Index range        : 0  to  {n - 1}")
    print(f"  Output path        : {out_path}")
    print()

    # Category breakdown
    cat_counts: Dict[str, int] = {}
    for info in vocab["idx_to_meta"].values():
        cat = info["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    print("  CLASSES PER CATEGORY")
    for cat, count in sorted(cat_counts.items()):
        print(f"    {cat:<30}  {count:>3} classes")

    print()
    if flagged:
        print(f"  [!] THIN CLASSES  (fewer than {warn_threshold} videos)")
        print(f"      {'idx':>4}  {'Videos':>6}  Category / Class")
        print("      " + "-" * 48)
        for f in sorted(flagged, key=lambda x: x["video_count"]):
            print(f"      [{f['idx']:>3}]  {f['video_count']:>6}  "
                  f"{f['category']} / {f['class_name']}")
        print()
        print(f"  --> {len(flagged)} class(es) flagged as thin "
              f"(< {warn_threshold} videos).")
    else:
        print(f"  [OK] All {n} classes have >= {warn_threshold} videos.")

    print()
    print("  SAMPLE MAPPINGS  (first 5 / last 5)")
    items = sorted(vocab["label_to_idx"].items(), key=lambda x: x[1])
    for cls, idx in items[:5]:
        print(f"    {idx:>4}  {cls}")
    print(f"    ...")
    for cls, idx in items[-5:]:
        print(f"    {idx:>4}  {cls}")
    print()
    print("=" * 62)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build INCLUDE vocab.json from catalog summary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--include-summary",
        metavar="PATH",
        default=str(DEFAULT_SUMMARY),
        help=f"Path to include_summary.json (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=str(DEFAULT_OUT_VOCAB),
        help=f"Output vocab.json path (default: {DEFAULT_OUT_VOCAB})",
    )
    parser.add_argument(
        "--warn-threshold",
        metavar="N",
        type=int,
        default=DEFAULT_WARN_THRESHOLD,
        help=(
            f"Flag classes with fewer than N videos "
            f"(default: {DEFAULT_WARN_THRESHOLD})"
        ),
    )
    args = parser.parse_args(argv)

    summary_path = Path(args.include_summary)
    out_path = Path(args.out)

    if not summary_path.exists():
        print(f"[ERROR] include_summary.json not found: {summary_path}", file=sys.stderr)
        print("  Run catalog_include.py first.", file=sys.stderr)
        return 1

    rows = load_class_list(summary_path)
    vocab, flagged = build_vocab(rows, warn_threshold=args.warn_threshold)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    print(f"[OK] vocab.json written --> {out_path}")
    print_report(vocab, flagged, args.warn_threshold, out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
