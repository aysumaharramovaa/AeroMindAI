# AeroMind AI

**Autonomous Drone Intelligence & Infrastructure Inspection System**
(AI Engineering + Computer Vision + RAG)

A drone collects images and sensor data over an infrastructure site (bridges, power lines,
substations, industrial facilities). The AI system detects potential problems, compares them
with previous inspections and generates an explainable report for the operator.

## Pipeline

| Stage | Technology |
|-------|------------|
| Computer Vision | YOLOv8, OpenCV, ByteTrack |
| Anomaly Detection | scikit-learn (Isolation Forest) |
| RAG Assistant | LangChain, ChromaDB, Sentence Transformers |
| Report Generator | LLM API |
| Backend / Dashboard | FastAPI, Streamlit |

More details: [docs/architecture.md](docs/architecture.md)

## Roadmap

- [x] Part 1 - Project setup and environment
- [x] Part 2 - Object detection with YOLOv8
- [x] Part 3 - Object tracking with ByteTrack
- [x] Part 4 - Infrastructure defect detection (custom dataset)
- [ ] Part 5 - Sensor data and anomaly detection
- [ ] Part 6 - RAG: document ingestion (ChromaDB)
- [ ] Part 7 - RAG: question answering with sources
- [ ] Part 8 - Inspection history storage
- [ ] Part 9 - LLM report generator
- [ ] Part 10 - FastAPI backend
- [ ] Part 11 - Streamlit dashboard and AI Assistant
- [ ] Part 12 - Drone simulation (PX4 + Gazebo) and final polish

## Quick start

```bash
conda env create -f environment.yml
conda activate aeromind
python scripts/check_env.py
```

## Usage

Object detection on an image or a video (Part 2):

```bash
python scripts/detect.py --source data/raw/your_image_or_video.mp4
```

Annotated output and a JSON report (boxes, classes, confidences, class counts) are saved to
`outputs/detections/`.

Object tracking with persistent IDs and movement trails (Part 3):

```bash
python scripts/track.py --source data/raw/your_video.mp4
```

Saves a tracked video and a JSON report (unique object counts, per-object track summaries)
to `outputs/tracking/`.

Defect model training on a corrosion dataset (Part 4):

```bash
python scripts/check_dataset.py --data data/raw/defects/data.yaml
python scripts/preview_labels.py --data data/raw/defects/data.yaml --split valid --num 12
python scripts/merge_classes.py --data data/raw/defects/data.yaml --out data/raw/corrosion --name corrosion
python scripts/train.py --data data/raw/corrosion/data.yaml --epochs 50 --name corrosion
python scripts/detect.py --source data/raw/some_image.jpg --model corrosion_best.pt
```

See [docs/defect-detection.md](docs/defect-detection.md) for dataset and training notes.

## Project structure

```
aeromind-ai/
├── aeromind/        # main Python package
├── configs/         # YAML configuration
├── data/            # raw and processed data (not tracked by git)
├── docs/            # documentation
├── models/          # trained weights (not tracked by git)
├── outputs/         # generated results (not tracked by git)
└── scripts/         # helper and runnable scripts
```
