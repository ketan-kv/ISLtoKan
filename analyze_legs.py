import os
import random
import glob
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, ".")
from video_model.preprocessing.video_extractor import MediaPipeVideoExtractor

# MediaPipe pose landmarks 25-32 correspond to the legs/feet.
# In our 345-dim vector, pose is the first 99 dims (33 landmarks * 3).
# Landmarks 25-32 are indices 25*3 = 75 to 33*3 = 99.
LEG_START_DIM = 75
LEG_END_DIM = 99

def analyze_training_data():
    npy_files = glob.glob("video_model/preprocessing/processed/include/**/*.npy", recursive=True)
    if not npy_files:
        print("No training .npy files found.")
        return

    sample_size = min(500, len(npy_files))
    sampled_files = random.sample(npy_files, sample_size)
    
    all_leg_data = []
    
    for f in sampled_files:
        try:
            seq = np.load(f)
            # seq shape is (T, 345)
            leg_data = seq[:, LEG_START_DIM:LEG_END_DIM]
            all_leg_data.append(leg_data)
        except Exception as e:
            pass
            
    if not all_leg_data:
        return
        
    all_leg_data = np.concatenate(all_leg_data, axis=0)
    
    print("=== TRAINING DATA LEG LANDMARKS (Dims 75-98) ===")
    print(f"Sampled {sample_size} files, total frames: {all_leg_data.shape[0]}")
    print(f"  Mean: {np.mean(all_leg_data):.4f}")
    print(f"  Std : {np.std(all_leg_data):.4f}")
    print(f"  Min : {np.min(all_leg_data):.4f}")
    print(f"  Max : {np.max(all_leg_data):.4f}")
    print(f"  % exactly zero: {np.mean(all_leg_data == 0) * 100:.2f}%")
    print("  Per-landmark means (X, Y, Z):")
    
    means = np.mean(all_leg_data, axis=0)
    stds = np.std(all_leg_data, axis=0)
    
    lm_names = [
        "25: L Knee", "26: R Knee", "27: L Ankle", "28: R Ankle",
        "29: L Heel", "30: R Heel", "31: L Foot Idx", "32: R Foot Idx"
    ]
    
    for i, name in enumerate(lm_names):
        idx = i * 3
        print(f"    {name:<15}: X={means[idx]:>7.3f}±{stds[idx]:<5.3f} | Y={means[idx+1]:>7.3f}±{stds[idx+1]:<5.3f} | Z={means[idx+2]:>7.3f}±{stds[idx+2]:<5.3f}")

def analyze_live_camera():
    print("\n=== LIVE CAMERA LEG LANDMARKS (Dims 75-98) ===")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
        
    # Let camera warm up
    for _ in range(10):
        cap.read()
        
    try:
        extractor = MediaPipeVideoExtractor()
        
        live_leg_data = []
        frames_to_capture = 30
        
        print(f"Capturing {frames_to_capture} frames...")
        for _ in range(frames_to_capture):
            ret, frame = cap.read()
            if not ret:
                break
                
            vec = extractor.extract_frame(frame)
            leg_data = vec[LEG_START_DIM:LEG_END_DIM]
            live_leg_data.append(leg_data)
            
        if not live_leg_data:
            print("No frames captured.")
            return
            
        live_leg_data = np.array(live_leg_data)
        
        print(f"  Mean: {np.mean(live_leg_data):.4f}")
        print(f"  Std : {np.std(live_leg_data):.4f}")
        print(f"  Min : {np.min(live_leg_data):.4f}")
        print(f"  Max : {np.max(live_leg_data):.4f}")
        print(f"  % exactly zero: {np.mean(live_leg_data == 0) * 100:.2f}%")
        
        means = np.mean(live_leg_data, axis=0)
        stds = np.std(live_leg_data, axis=0)
        
        lm_names = [
            "25: L Knee", "26: R Knee", "27: L Ankle", "28: R Ankle",
            "29: L Heel", "30: R Heel", "31: L Foot Idx", "32: R Foot Idx"
        ]
        
        print("  Per-landmark means (X, Y, Z):")
        for i, name in enumerate(lm_names):
            idx = i * 3
            print(f"    {name:<15}: X={means[idx]:>7.3f}±{stds[idx]:<5.3f} | Y={means[idx+1]:>7.3f}±{stds[idx+1]:<5.3f} | Z={means[idx+2]:>7.3f}±{stds[idx+2]:<5.3f}")

    finally:
        cap.release()
        try:
            extractor.close()
        except:
            pass

if __name__ == "__main__":
    analyze_training_data()
    analyze_live_camera()
