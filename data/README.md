# Data Sources

The satellite data used in this project is accessed directly through Google Earth Engine (GEE) and does not need to be downloaded manually. The notebook handles all data retrieval.

## GEE Collections Used

| Collection | GEE ID | Description |
|-----------|--------|-------------|
| Sentinel-2 SR | `COPERNICUS/S2_SR_HARMONIZED` | Surface reflectance, 10 m |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | SAR backscatter, 10 m |
| SRTM DEM | `USGS/SRTMGL1_003` | Elevation, 30 m |
| WorldPop | `WorldPop/GP/100m/pop/SEN` | Population density, 100 m |

## GEE Project

The notebook uses GEE project ID: `d-flood-modeling`

You will need your own GEE project. Register at: https://earthengine.google.com/

## Validation Data

- UNOSAT Product ID: FL20241025SEN (October 2024 flood extent for Matam Region)
- Available at: https://unosat.org/products/FL20241025SEN

## Study Area

Matam and Kanel departments, Matam Region, Senegal
- Approximate bounds: 14.5°N – 15.8°N, 12.0°W – 14.0°W
- Area: ~29,616 km²
