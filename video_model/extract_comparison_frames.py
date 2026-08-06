"""
Extract frame samples and analyze visual differences (camera angle, framing, lighting,
resolution, background) between S01 (weak fold 0), S03 (weak fold 2), and S05 (strong fold 4).
"""

import shutil
from pathlib import Path
import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent          # video_model/
_PROJECT = _HERE.parent                          # project root
_ARTIFACTS_DIR = Path(r"C:\Users\kvket\.gemini\antigravity-ide\brain\739ba277-4b62-4e9a-9859-debb534971f3")

out_dir = _HERE / "evaluation_frames"
out_dir.mkdir(parents=True, exist_ok=True)

samples = {
    "S01": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_5177.MOV",
    "S03": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_5335.MOV",
    "S05": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_9368.MOV",
}

print("=" * 76)
print("  VISUAL & CAMERA DIFFERENCE ANALYSIS: SIGNERS S01 vs S03 vs S05")
print("=" * 76)

for signer_id, video_path in samples.items():
    if not video_path.exists():
        print(f"[ERROR] Video path not found: {video_path}")
        continue

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    # Pick 3 representative frames (25%, 50%, 75%)
    target_indices = [int(total_frames * 0.25), int(total_frames * 0.50), int(total_frames * 0.75)]
    extracted_paths = []
    brightness_list = []
    contrast_list = []

    for idx_pos, f_idx in enumerate(target_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Calculate mean brightness & contrast
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        brightness_list.append(mean_brightness)
        contrast_list.append(contrast)

        # Save frame image
        frame_filename = f"{signer_id.lower()}_loud_frame{idx_pos + 1}.jpg"
        save_path = out_dir / frame_filename
        cv2.imwrite(str(save_path), frame)
        extracted_paths.append(save_path)

        # Also copy to artifacts dir
        artifact_save_path = _ARTIFACTS_DIR / frame_filename
        shutil.copy(str(save_path), str(artifact_save_path))

    cap.release()

    avg_bright = np.mean(brightness_list) if brightness_list else 0.0
    avg_contrast = np.mean(contrast_list) if contrast_list else 0.0

    print(f"\n  SIGNER {signer_id}:")
    print(f"    Sample Video         : {video_path.name}")
    print(f"    Resolution           : {width}x{height}")
    print(f"    FPS                  : {fps:.1f}")
    print(f"    Total Frames         : {total_frames}")
    print(f"    Mean Brightness      : {avg_bright:.1f} / 255.0  (Lighting)")
    print(f"    Mean Contrast (Std)  : {avg_contrast:.1f}  (Background Separation)")
    print(f"    Extracted Frames     : {[p.name for p in extracted_paths]}")

print("\n" + "=" * 76)
