# Infrastructure defect detection (Part 4)

The pretrained YOLOv8 model (COCO) detects people, cars and similar objects. It does **not**
know corrosion or cracks, so a defect model has to be fine-tuned on a labeled dataset.

## Dataset

- **Source:** Roboflow Universe, project `corrosion-detection` by `yatishs-workspace` (version 1)
  https://universe.roboflow.com/yatishs-workspace/corrosion-detection-z8iw3/dataset/1
- **License:** CC BY 4.0 - credit the original author when sharing results.
- Datasets are not tracked by git. Download the YOLOv8 export and extract it to `data/raw/defects/`.
- VisDrone is useful for object detection from a drone view, **not** for structural defects.

### Preparation

The original export has 20 classes with numeric names (`1`, `10`, `11`, ...) that have no
documented meaning, plus a mix of bounding-box and polygon labels. Checked with
`scripts/preview_labels.py`: the labels mostly mark rusty areas. So:

1. All classes are merged into a single class, `corrosion`.
2. Every label (box or polygon) is converted to a bounding box.

```bash
python scripts/check_dataset.py --data data/raw/defects/data.yaml
python scripts/preview_labels.py --data data/raw/defects/data.yaml --split valid --num 12
python scripts/merge_classes.py --data data/raw/defects/data.yaml --out data/raw/corrosion --name corrosion
```

## Training

```bash
python scripts/train.py --data data/raw/corrosion/data.yaml --epochs 5 --imgsz 416 --fraction 0.1 --name corrosion   # quick test
python scripts/train.py --data data/raw/corrosion/data.yaml --epochs 50 --name corrosion                          # full run
python scripts/detect.py --source data/raw/some_image.jpg --model corrosion_best.pt
```

`train.py` writes a clean `data_aeromind.yaml`, trains YOLOv8, copies the best weights to
`models/corrosion_best.pt` and prints precision, recall and mAP on the validation split.

## Limitations (be honest about them)

- Label quality varies: some boxes cover whole objects, a few cover things that are not rust.
- The images contain augmentation noise. If augmented copies of the same photo ended up in both
  the train and validation splits, validation scores are optimistic. `merge_classes.py` prints
  a rough check for this.
- A single `corrosion` class says nothing about severity or type.
- Training on CPU is slow. Use a GPU or Google Colab for a full run.
- The model flags *potential* visual defects. A human operator makes the final decision.
