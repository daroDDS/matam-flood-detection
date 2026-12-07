#!/usr/bin/env python3
"""
=============================================================================
STEP 3: Flood Detection — HYBRID (YOLO + SAR Change Detection)
=============================================================================
FIXED: Your SAR data is already in dB scale (values: -41 to +5).
No log conversion needed — direct dB difference.

Usage:
  cd sen12flood_yolo
  python scripts/predict.py
"""

import os
import glob
import numpy as np
import cv2
import rasterio
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


# ================================================================
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "runs", "flood_detection", "train", "weights", "best.pt")
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "results")
TILE_SIZE   = 640
OVERLAP     = 64
CONF        = 0.10

# Change detection: a drop of 3 dB means the area got ~2x darker
# Typical flood signature is 3-8 dB drop in VV backscatter
CD_THRESHOLD_DB = 3.0
# ================================================================

TEMPORAL_ORDER = {
    "MatamBeforeMay":       "May (Before)",
    "MatamDuringJuly":      "July (During)",
    "MatamDuringSeptember": "September (During)",
    "MatamAfterNovember":   "November (After)",
}
BEFORE_IMAGE = "MatamBeforeMay"


def normalize_sar_to_uint8(band, lower_pct=2, upper_pct=98):
    band = np.nan_to_num(band, nan=0.0, posinf=0.0, neginf=0.0)
    p_low = np.percentile(band, lower_pct)
    p_high = np.percentile(band, upper_pct)
    if p_high - p_low < 1e-6:
        return np.zeros_like(band, dtype=np.uint8)
    clipped = np.clip(band, p_low, p_high)
    return ((clipped - p_low) / (p_high - p_low) * 255).astype(np.uint8)


def read_sar_bands(tif_path):
    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
        h, w = src.height, src.width
        vv = src.read(1).astype(np.float32)
        vh = src.read(2).astype(np.float32) if src.count >= 2 else vv.copy()
    return vv, vh, profile, h, w


def make_3channel(vv, vh):
    ratio = np.where(np.abs(vh) > 1e-10, vv / (vh + 1e-10), 0.0)
    return cv2.merge([normalize_sar_to_uint8(ratio),
                      normalize_sar_to_uint8(vh),
                      normalize_sar_to_uint8(vv)])


def detect_flood_by_change(vv_before_db, vv_during_db, threshold_db=3.0):
    """
    SAR Change Detection — data is ALREADY in dB.
    
    Your data: VV values range from -41 to +5 dB.
    
    Logic:
      - Before (May): land areas around -10 to -15 dB
      - During flood: those areas drop to -20 to -30 dB (water is dark)
      - Difference = before - during: positive = area got darker = flood
      - Threshold at 3 dB = area became at least 2x darker
    
    Example:
      May pixel = -12 dB (dry land)
      Sept pixel = -22 dB (flooded)
      Difference = -12 - (-22) = +10 dB → clearly flooded
    """
    # Handle NaN
    vv_before_clean = np.nan_to_num(vv_before_db, nan=-30.0)
    vv_during_clean = np.nan_to_num(vv_during_db, nan=-30.0)
    
    # Direct dB difference (no log conversion — data is already in dB!)
    diff = vv_before_clean - vv_during_clean
    
    # Positive diff = area got darker = potential flood
    flood_mask = (diff > threshold_db).astype(np.uint8)
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    flood_mask = cv2.morphologyEx(flood_mask, cv2.MORPH_OPEN, kernel)
    flood_mask = cv2.morphologyEx(flood_mask, cv2.MORPH_CLOSE, kernel)
    
    # Remove small regions (< 500 pixels)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(flood_mask, connectivity=8)
    clean_mask = np.zeros_like(flood_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 500:
            clean_mask[labels == i] = 1
    
    return clean_mask


def predict_tiled_yolo(model, full_img, tile_size=640, overlap=64, conf=0.10):
    h, w = full_img.shape[:2]
    stride = tile_size - overlap
    flood_mask = np.zeros((h, w), dtype=np.uint8)
    flood_tiles = 0
    temp_path = os.path.join(OUTPUT_DIR, "_temp_tile.png")

    for row_start in tqdm(range(0, h - overlap, stride), desc="      YOLO tiles", leave=False):
        for col_start in range(0, w - overlap, stride):
            row_end = min(row_start + tile_size, h)
            col_end = min(col_start + tile_size, w)
            tile = full_img[row_start:row_end, col_start:col_end]
            pad_h = tile_size - tile.shape[0]
            pad_w = tile_size - tile.shape[1]
            if pad_h > 0 or pad_w > 0:
                tile = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            cv2.imwrite(temp_path, tile)
            results = model.predict(source=temp_path, imgsz=tile_size, conf=conf,
                                   iou=0.45, retina_masks=True, save=False, verbose=False)
            result = results[0]
            if result.masks is not None and len(result.masks) > 0:
                tile_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
                for m in result.masks.data:
                    mn = m.cpu().numpy()
                    mr = cv2.resize(mn, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
                    tile_mask = np.maximum(tile_mask, (mr > 0.5).astype(np.uint8))
                actual_h = row_end - row_start
                actual_w = col_end - col_start
                flood_mask[row_start:row_end, col_start:col_end] = np.maximum(
                    flood_mask[row_start:row_end, col_start:col_end],
                    tile_mask[:actual_h, :actual_w])
                flood_tiles += 1
    if os.path.exists(temp_path):
        os.remove(temp_path)
    return flood_mask, flood_tiles


def predict():
    print("=" * 65)
    print("  FLOOD DETECTION — Matam Region")
    print("  Hybrid: YOLO + SAR Change Detection (dB fixed)")
    print("=" * 65)

    if not os.path.exists(MODEL_PATH):
        print(f"\n  ❌ Model not found: {MODEL_PATH}"); return

    tif_files = sorted([f for f in glob.glob(os.path.join(DATA_DIR, "*.tif"))
                       if not f.endswith('.aux.xml')])
    if not tif_files:
        print(f"\n  ❌ No .tif files in {DATA_DIR}/"); return

    def sort_key(p):
        order = list(TEMPORAL_ORDER.keys())
        try: return order.index(Path(p).stem)
        except ValueError: return 99
    tif_files = sorted(tif_files, key=sort_key)

    print(f"\n  Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"  Reading reference (May)...")
    before_path = os.path.join(DATA_DIR, f"{BEFORE_IMAGE}.tif")
    vv_before, _, _, _, _ = read_sar_bands(before_path)
    print(f"  Reference: VV range [{np.nanmin(vv_before):.1f}, {np.nanmax(vv_before):.1f}] dB")
    print(f"  Change detection threshold: {CD_THRESHOLD_DB} dB")

    results_list = []
    print()

    for tif_path in tif_files:
        stem = Path(tif_path).stem
        label = TEMPORAL_ORDER.get(stem, stem)
        is_before = (stem == BEFORE_IMAGE)

        print(f"  ═══ [{label}] ═══")
        vv, vh, profile, orig_h, orig_w = read_sar_bands(tif_path)
        full_img = make_3channel(vv, vh)
        print(f"      Size: {orig_w}×{orig_h}")
        print(f"      VV range: [{np.nanmin(vv):.1f}, {np.nanmax(vv):.1f}] dB, mean={np.nanmean(vv):.1f}")

        # Method 1: YOLO
        print(f"      Method 1: YOLO...")
        yolo_mask, yolo_tiles = predict_tiled_yolo(model, full_img, TILE_SIZE, OVERLAP, CONF)
        yolo_pct = (yolo_mask > 0).sum() / yolo_mask.size * 100
        print(f"      YOLO: {yolo_pct:.1f}% ({yolo_tiles} tiles)")

        # Method 2: Change detection
        if is_before:
            cd_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            cd_pct = 0.0
            print(f"      Change det: skipped (reference image)")
        else:
            print(f"      Method 2: Change detection vs May...")
            min_h = min(vv.shape[0], vv_before.shape[0])
            min_w = min(vv.shape[1], vv_before.shape[1])
            cd_raw = detect_flood_by_change(
                vv_before[:min_h, :min_w],
                vv[:min_h, :min_w],
                threshold_db=CD_THRESHOLD_DB
            )
            cd_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            cd_mask[:min_h, :min_w] = cd_raw
            cd_pct = (cd_mask > 0).sum() / cd_mask.size * 100
            print(f"      Change det: {cd_pct:.1f}%")

        # Combine
        combined = np.maximum(yolo_mask, cd_mask)
        combined_pct = (combined > 0).sum() / combined.size * 100
        print(f"      ✅ Combined: {combined_pct:.1f}%")

        # Save masks
        profile.update(dtype=rasterio.uint8, count=1, compress='lzw')
        for suffix, mask in [("flood_mask", combined), ("yolo_only", yolo_mask), ("change_det", cd_mask)]:
            with rasterio.open(os.path.join(OUTPUT_DIR, f"{stem}_{suffix}.tif"), 'w', **profile) as dst:
                dst.write(mask, 1)

        # Visual overlay
        ds = 2048
        scale = ds / max(orig_h, orig_w)
        dh, dw = int(orig_h*scale), int(orig_w*scale)
        img_s = cv2.resize(full_img, (dw, dh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(combined, (dw, dh), interpolation=cv2.INTER_NEAREST)
        ov = img_s.copy()
        if mask_s.any():
            blue = np.zeros_like(img_s); blue[:,:] = [255, 80, 0]
            m3 = np.stack([mask_s]*3, axis=-1).astype(bool)
            ov = np.where(m3, (img_s*0.4+blue*0.6).astype(np.uint8), img_s)
            c, _ = cv2.findContours(mask_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, c, -1, (0,0,255), 1)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{stem}_flood_map.png"), ov)

        results_list.append({'stem': stem, 'label': label, 'img_small': img_s,
            'mask_small': mask_s, 'flood_pct': combined_pct,
            'yolo_pct': yolo_pct, 'cd_pct': cd_pct})
        print()

    # Figures
    print(f"  Creating figures...")
    n = len(results_list)
    fig, axes = plt.subplots(2, n, figsize=(5*n, 10))
    if n == 1: axes = axes.reshape(2, 1)
    for i, r in enumerate(results_list):
        rgb = cv2.cvtColor(r['img_small'], cv2.COLOR_BGR2RGB)
        axes[0,i].imshow(rgb); axes[0,i].set_title(f"{r['label']}\n(SAR)", fontsize=10); axes[0,i].axis('off')
        ov = rgb.copy()
        if r['mask_small'].any():
            red = np.zeros_like(rgb); red[:,:,0]=255
            m3 = np.stack([r['mask_small']]*3, axis=-1).astype(bool)
            ov = np.where(m3, (rgb*0.4+red*0.6).astype(np.uint8), rgb)
        c = 'red' if r['flood_pct']>5 else 'green'
        axes[1,i].imshow(ov); axes[1,i].set_title(f"Flood: {r['flood_pct']:.1f}%", fontsize=11, fontweight='bold', color=c); axes[1,i].axis('off')
    plt.suptitle("Matam Flood Detection — YOLO + Change Detection", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "flood_comparison.png"), dpi=200, bbox_inches='tight'); plt.close()

    fig2, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(n); w = 0.25
    ax.bar(x-w, [r['yolo_pct'] for r in results_list], w, label='YOLO', color='#3498db', alpha=0.8)
    ax.bar(x,   [r['cd_pct'] for r in results_list],   w, label='Change Detection', color='#e67e22', alpha=0.8)
    ax.bar(x+w, [r['flood_pct'] for r in results_list], w, label='Combined', color='#e74c3c', alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels([r['label'] for r in results_list])
    ax.set_ylabel("Flood Extent (%)"); ax.set_title("Matam — Flood Detection Breakdown"); ax.legend()
    for i, r in enumerate(results_list):
        ax.text(i+w, r['flood_pct']+0.3, f"{r['flood_pct']:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "flood_timeline_chart.png"), dpi=200, bbox_inches='tight'); plt.close()

    with open(os.path.join(OUTPUT_DIR, "flood_statistics.txt"), 'w') as f:
        f.write("FLOOD DETECTION — Matam Region, Senegal\n")
        f.write(f"Method: Hybrid (YOLO + Change Detection, threshold={CD_THRESHOLD_DB}dB)\n")
        f.write("="*55 + "\n\n")
        f.write(f"{'Period':<25} {'YOLO':>8} {'ChgDet':>8} {'Combined':>10}\n")
        f.write(f"{'─'*25} {'─'*8} {'─'*8} {'─'*10}\n")
        for r in results_list:
            f.write(f"{r['label']:<25} {r['yolo_pct']:>7.1f}% {r['cd_pct']:>7.1f}% {r['flood_pct']:>9.1f}%\n")

    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Period':<25} {'YOLO':>7} {'ChgDet':>8} {'Combined':>10}")
    print(f"  {'─'*25} {'─'*7} {'─'*8} {'─'*10}")
    for r in results_list:
        icon = "🔴" if r['flood_pct']>5 else "🟢"
        print(f"  {icon} {r['label']:<23} {r['yolo_pct']:>5.1f}% {r['cd_pct']:>7.1f}% {r['flood_pct']:>8.1f}%")
    print(f"\n  Files in: {OUTPUT_DIR}/")
    print(f"  💡 Adjust CD_THRESHOLD_DB: lower=more sensitive, higher=stricter")


if __name__ == "__main__":
    predict()
