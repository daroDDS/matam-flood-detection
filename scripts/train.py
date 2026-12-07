#!/usr/bin/env python3
"""
=============================================================================
STEP 2: Train YOLOv8-Seg for Flood Detection
=============================================================================

Optimized for: MacBook Pro M4 with 24 GB RAM
  - Uses MPS (Metal Performance Shaders) — Apple's GPU acceleration
  - MPS on M4 is much faster than CPU, though slower than NVIDIA CUDA

Usage:
  cd sen12flood_yolo
  python scripts/train.py

Prerequisites:
  pip install ultralytics
  (Must have run convert_to_yolo.py first)
"""

from ultralytics import YOLO
import os
import platform


def get_device():
    """
    Detect the best available device for your Mac.
    
    M4 MacBook Pro supports MPS (Metal Performance Shaders) which gives
    GPU-like acceleration. Much faster than CPU training.
    """
    import torch
    
    if torch.cuda.is_available():
        return "0"         # NVIDIA GPU (not on Mac, but just in case)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"       # Apple Silicon GPU (M4!) — THIS IS YOUR CASE
    else:
        return "cpu"       # Fallback


def train():
    # ================================================================
    # CONFIGURATION
    # ================================================================
    BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_YAML   = os.path.join(BASE_DIR, "datasets_yolo", "flood_dataset.yaml")
    
    MODEL_SIZE  = "n"       # "n"=nano — best for M4 Mac to start
    EPOCHS      = 100       # Training rounds
    BATCH_SIZE  = 16        # M4 with 24GB can handle 16 at 640px
    IMAGE_SIZE  = 640       # Must match conversion
    # ================================================================
    
    device = get_device()
    
    print("=" * 60)
    print("  YOLOv8-Seg Training — Flood Detection")
    print("=" * 60)
    print(f"\n  Machine:    {platform.machine()} / {platform.system()}")
    print(f"  Device:     {device}" + (" (Apple M4 GPU!)" if device == "mps" else ""))
    print(f"  Model:      YOLOv8{MODEL_SIZE}-seg")
    print(f"  Epochs:     {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Image size: {IMAGE_SIZE}")
    
    if not os.path.exists(DATA_YAML):
        print(f"\n  ❌ Dataset config not found: {DATA_YAML}")
        print(f"     Run convert_to_yolo.py first!")
        return
    
    # Load pre-trained YOLOv8 segmentation model
    model = YOLO(f"yolov8{MODEL_SIZE}-seg.pt")
    
    print(f"\n  Starting training...\n")
    
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        
        # Learning rate
        lr0=0.01,
        lrf=0.01,
        
        # Augmentation (helps model generalize to Matam)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,       # Important for satellite images
        mosaic=1.0,
        
        # Training
        device=device,
        workers=4,         # M4 has plenty of CPU cores for data loading
        patience=20,       # Stop early if no improvement
        save=True,
        save_period=10,
        val=True,
        plots=True,
        
        # Output
        project=os.path.join(BASE_DIR, "runs", "flood_detection"),
        name="train",
        exist_ok=True,
    )
    
    best_model = os.path.join(BASE_DIR, "runs", "flood_detection", "train", "weights", "best.pt")
    
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\n  Best model: {best_model}")
    print(f"  Plots:      runs/flood_detection/train/results.png")
    print(f"\n  NEXT STEP → Predict on your Matam images:")
    print(f"    python scripts/predict.py")


if __name__ == "__main__":
    train()
