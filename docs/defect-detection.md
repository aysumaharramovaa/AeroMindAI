# Infrastructure defect detection (Part 4)

The pretrained YOLOv8 model (COCO) detects people, cars and similar objects. It does **not**
know cracks or corrosion, so a defect model has to be fine-tuned on a labeled dataset.

## Dataset

- VisDrone is useful for object detection from a drone view, **not** for structural defects.
- For defects, use a labeled dataset (for example from Roboflow Universe: search for
  "corrosion detection" or "crack detection") exported in **YOLOv8** format.
- Place the extracted dataset in `data/raw/defects/` (it must contain `data.yaml`, `train/`,
  `valid/` and optionally `test/`). Datasets are not tracked by git.
- Check the dataset license before using it in a public project and credit the source.

## Workflow

```bash
python scripts/check_dataset.py --data data/raw/defects/data.yaml
python scripts/train.py --data data/raw/defects/data.yaml --epochs 5 --imgsz 416   # quick test
python scripts/train.py --data data/raw/defects/data.yaml --epochs 50              # full run
python scripts/detect.py --source data/raw/some_image.jpg --model defects_best.pt
```

`train.py` fixes common Roboflow path issues automatically (writes `data_aeromind.yaml`),
trains a YOLOv8 model, copies the best weights to `models/defects_best.pt` and prints
precision, recall and mAP on the validation split.

## Notes

- Training on CPU is slow. A GPU (or a free Google Colab GPU) is recommended for a full run.
- Report mAP honestly. Small public datasets often contain near-duplicate images, so
  validation scores can be optimistic compared with real inspection footage.
- The model flags *potential* visual defects. A human operator makes the final decision.
