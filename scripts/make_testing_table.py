"""
Testing table: 100 training images -> predicted E. coli count, actual count,
accuracy.

    .venv/Scripts/python.exe scripts/make_testing_table.py [--algo rfdetr]
        [--actual path/to/filled_table.csv]

Predicted = detections with confidence >= 0.30 (the Upload tab default),
tiled, no CLAHE (stored images are already enhanced) - same as the Upload tab.
Without --actual the Actual column is blank and Accuracy is an Excel formula;
with --actual the hand counts are copied in (matched by Sample number) and
Accuracy is written as a number.

Samples: every original training image, topped up to 100 with rotated/flipped
(__d4-*) copies, each from a different original.

Writes outputs/testing_table/testing_table_<algo>.csv and copies each sample
image to outputs/testing_table/samples/<NNN>_<name> so it can be counted by hand.
"""
import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.inference import RFDETRDetector, YOLOv9Detector  # noqa: E402

N, CONF = 100, 0.30
TRAIN = ROOT / "data" / "ecoli" / "images" / "train"
OUT = ROOT / "outputs" / "testing_table"


def accuracy(pred: int, actual: int) -> float:
    """(1 - |P - A| / A) x 100, floored at 0; A = 0 scores 100 only if P = 0."""
    if actual == 0:
        return 100.0 if pred == 0 else 0.0
    return round(max(0.0, 1 - abs(pred - actual) / actual) * 100, 2)


assert accuracy(275, 351) == 78.35 and accuracy(30, 16) == 12.5
assert accuracy(0, 0) == 100 and accuracy(1, 0) == 0 and accuracy(40, 10) == 0

ap = argparse.ArgumentParser()
ap.add_argument("--algo", choices=["yolov9", "rfdetr"], default="yolov9")
ap.add_argument("--actual", type=Path, help="filled table CSV with hand counts")
a = ap.parse_args()

actuals = {}
if a.actual:
    with a.actual.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["Sample"].isdigit() and row["Actual no. of Ecoli"].strip():
                actuals[int(row["Sample"])] = int(row["Actual no. of Ecoli"])

images = sorted(TRAIN.glob("*.png"))
originals = [p for p in images if "__d4-" not in p.name]
by_source = {}
for p in images:
    if "__d4-" in p.name:
        by_source.setdefault(p.name.split("__d4-")[0], []).append(p)
rng = random.Random(0)
extra = [rng.choice(v) for v in by_source.values()]
rng.shuffle(extra)
samples = originals + extra[: N - len(originals)]
assert len(samples) == N and len(set(samples)) == N, len(samples)

cfg = load_config(str(ROOT / "config.yaml"))
if a.algo == "yolov9":
    det = YOLOv9Detector(
        str(ROOT / cfg.model.weights), device=cfg.model.device, imgsz=cfg.model.imgsz,
        conf_threshold=CONF, iou_threshold=cfg.model.iou_threshold, class_names=cfg.classes,
    )
else:
    weights = ROOT / cfg.rfdetr.weights
    assert weights.exists(), f"no fine-tuned RF-DETR at {weights}"  # else COCO = untrained
    det = RFDETRDetector(
        str(weights), variant=cfg.rfdetr.variant, resolution=cfg.rfdetr.resolution,
        num_queries=cfg.rfdetr.num_queries, device=cfg.model.device,
        conf_threshold=CONF, iou_threshold=cfg.model.iou_threshold, class_names=cfg.classes,
    )

(OUT / "samples").mkdir(parents=True, exist_ok=True)
rows = [["Sample", "Predicted no. of Ecoli", "Actual no. of Ecoli", "Accuracy (%)"]]
scores = []
for i, path in enumerate(samples, 1):
    shutil.copy2(path, OUT / "samples" / f"{i:03d}_{path.name}")
    pred = len(det.predict(cv2.imread(str(path)), tiled=True))
    if i in actuals:
        scores.append(accuracy(pred, actuals[i]))
        rows.append([i, pred, actuals[i], scores[-1]])
    else:
        r = i + 1  # spreadsheet row (row 1 = header)
        rows.append([i, pred, "", f'=IF(C{r}="","",IF(C{r}=0,IF(B{r}=0,100,0),'
                                  f'ROUND(MAX(0,1-ABS(B{r}-C{r})/C{r})*100,2)))'])
    print(f"{i:3d}  {pred:5d}  {path.name}")
mean = (round(sum(scores) / len(scores), 2) if len(scores) == N
        else f'=IFERROR(ROUND(AVERAGE(D2:D{N + 1}),2),"")')
rows.append(["Mean accuracy", "", "", mean])

out = OUT / f"testing_table_{a.algo}.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerows(rows)
print("wrote", out, "| mean accuracy:", mean)
