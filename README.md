# Flood Detection and Early Warning System for the Matam Region, Senegal

A satellite-based flood detection and early warning system combining multi-sensor remote sensing data with machine learning to map flood extent, estimate water depth, and assess population impact in the Matam Region of Senegal.

## Overview

The Senegal River basin experiences severe annual flooding, particularly in the Matam Region. This project builds an end-to-end pipeline that:

1. **Detects flood extent** using XGBoost classification on 41 multi-sensor features (Sentinel-2, Sentinel-1 SAR, SRTM DEM)
2. **Estimates flood depth** using the FwDET method (Cohen et al., 2018)
3. **Assesses population impact** using WorldPop 2020 gridded population data
4. **Forecasts future floods** using GloFAS v4 discharge predictions calibrated against historical events

## Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | 1.00 |
| IoU (Jaccard) | 95.24% |
| Overall Accuracy | 97.50% |
| 2024 Flood Extent | 619 km² (UNOSAT reference: 570 km², +8.6%) |
| Mean Flood Depth | 0.93 m |
| Population Affected (2024) | 31,861 |

## Data Sources

| Source | Resolution | Purpose |
|--------|-----------|---------|
| Sentinel-2 SR Harmonized | 10 m | Optical imagery, spectral indices (NDWI, MNDWI, AWEIsh, etc.) |
| Sentinel-1 GRD | 10 m | SAR backscatter (VV, VH), cloud-independent flood detection |
| SRTM DEM | 30 m | Elevation, slope, aspect for terrain analysis |
| WorldPop | 100 m | Gridded population estimates |
| GloFAS v4 | — | River discharge forecasting |
| UNOSAT | — | Validation reference (Product ID: FL20241025SEN) |

## Methodology

### Feature Engineering
41 features across 4 sensor groups:
- **Spectral bands** (6): B2, B3, B4, B8, B11, B12
- **Spectral indices** (14): NDWI, MNDWI, AWEIsh, AWEInsh, WRI, NDVI, SAVI, EVI, BSI, NDBI, NDMI, TCW, TCG, TCB
- **Change indices** (14): Pre-flood vs. flood temporal differences
- **SAR features** (4): VV, VH, VV_change, VH_change
- **Terrain features** (3): Elevation, slope, aspect

### Training Sample Generation
400 satellite-verified points (200 flooded, 200 dry) using automated criteria:
- Flooded: NDWI > 0.2 AND NDWI_change > 0.1 AND slope < 5°
- Dry: NDWI < -0.1 AND slope > 5° AND elevation > regional median

### Model Comparison
Three classifiers compared with 5-fold cross-validation:

| Model | AUC | Accuracy | IoU |
|-------|-----|----------|-----|
| XGBoost | 1.00 | 97.50% | 95.24% |
| SVM (RBF) | 1.00 | 97.50% | 95.24% |
| CNN (MLP) | 1.00 | 96.25% | 92.68% |

### SHAP Explainability
Top 5 features by SHAP importance: MNDWI, MNDWI_chg, AWEIsh, NDWI, AWEInsh

### Hybrid Feature Selection
Reduced from 41 to 10 features (SHAP + correlation with sensor diversity enforcement) with no loss in accuracy.

## Project Structure

```
matam-flood-detection/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Flood_Detection_Matam.ipynb    # Main Colab notebook (full pipeline)
├── scripts/
│   └── train.py                       # YOLOv8-seg training script (experimental)
├── docs/
│   └── Matam_Flood_Research_Paper.docx
└── data/
    └── README.md                      # Data access instructions
```

## Getting Started

### Prerequisites
- Google Earth Engine account (for satellite data access)
- Google Colab (recommended) or local Python environment

### Running the Notebook
1. Open `notebooks/Flood_Detection_Matam.ipynb` in Google Colab
2. Authenticate with Google Earth Engine when prompted
3. Run cells sequentially — the notebook is organized in modules:
   - **Module A**: Sentinel-2 spectral indices
   - **Module B**: Sentinel-1 SAR processing
   - **Module C**: SRTM DEM terrain features
   - **Module D**: XGBoost training and classification
   - **Module E**: Flood mapping and depth estimation (FwDET)
   - **Module F**: Population impact assessment (WorldPop)
   - **Module G**: Time series analysis and GloFAS forecasting

### Requirements
See `requirements.txt` for Python dependencies. Most are pre-installed in Google Colab.

## Note on YOLO Approach

An initial attempt using YOLOv8n-seg on the SEN12-FLOOD dataset was abandoned after 49 epochs / 38 hours of training (best mAP50 = 0.249). The pixel-level XGBoost approach proved far more effective for satellite flood mapping.

## Author

**Daro Dieng Sarr**
Dakar American University of Science and Technology (DAUST), Senegal

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

- Cohen, S. et al. (2018). Estimating Floodwater Depths from Flood Inundation Maps and Topography. *JAWRA*, 54(4), 847–858.
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*, 785–794.
- Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 30, 4765–4774.
- UNOSAT (2024). Satellite detected water extent over Matam. Product ID: FL20241025SEN.
