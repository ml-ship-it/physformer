# PhysFormer

Official PyTorch implementation of **PhysFormer: A Multi-Scale Transformer with Semi-Analytical Spectral Constraints for Deep-Water Satellite-Derived Bathymetry**.

## Introduction

PhysFormer is a deep-water satellite-derived bathymetry (SDB) framework designed to improve depth inversion performance in optically challenging waters, especially in the **20–30 m** depth range.

The model combines:
- a hierarchical Transformer encoder,
- a **multi-scale input (MSI)** strategy,
- and a **spectral reconstruction branch (SRB)** based on a semi-analytical ocean-optics forward model.

## Project Structure

```text
.
├── configs/
│   ├── train.yaml
│   └── eval.yaml
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── src/
│   └── physformer/
│       ├── data/
│       ├── engine/
│       ├── models/
│       └── utils/
├── requirements.txt
├── LICENSE
└── README.md
```

## Data Sources

* **Bathymetry dataset**: [https://coast.noaa.gov/dataviewer/](https://coast.noaa.gov/dataviewer/)
* **Sentinel-2 imagery**: [https://browser.dataspace.copernicus.eu/](https://browser.dataspace.copernicus.eu/)

Please prepare the bathymetric reference data in CSV format and the Sentinel-2 imagery in GeoTIFF format, then update the paths in the configuration files.

## Training

```bash
python scripts/train.py --config configs/train.yaml
```

## Evaluation

```bash
python scripts/evaluate.py --config configs/eval.yaml --split test
```

## License

This project is released under the **MIT License**. See `LICENSE` for details.
