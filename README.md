# SOD AI — Geospatial Object Intelligence

An interactive portfolio application showcasing an end-to-end oriented object detection and geospatial analysis system developed by Sumasri Dandi.

## Model Performance

| Test metric | Result |
|---|---:|
| mAP@50 | 86.81% |
| mAP@50–95 | 55.29% |
| Precision | 82.51% |
| Recall | 82.69% |

## Technologies

- Python
- PyTorch
- YOLO11n-OBB
- Rasterio
- GeoPandas
- Shapely
- Streamlit
- Plotly

## Portfolio Features

- Model performance dashboard
- Training history visualization
- Per-class evaluation
- Interactive spatial measurement demonstration
- Downloadable numerical reports

## Deployment Scope

The public portfolio presents recorded evaluation results. Live inference is supported by the original local application but is not enabled in this deployment.

Trained checkpoints, raw DOTA imagery and annotations are not distributed.

## Evaluation Limitations

Results are based on a custom DOTA-v1.0 subset and are not an official DOTA benchmark. Potential pretraining overlap should be considered.

## Developer

Sumasri Dandi — Geospatial AI and Computer Vision

GitHub: https://github.com/SumasriDandi