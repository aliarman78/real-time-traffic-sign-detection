"""Compare the five original Step 26b images against saved predictions."""
import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / 'results/step26/predictions.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['model']=='final']
failed = False
for image in sorted({r['image'] for r in rows}):
    boxes = json.loads((Path(sys.argv[1]) / (image+'.jpg.json')).read_text())
    errors = []
    for row in rows:
        if row['image']!=image:
            continue
        target = [float(row[k]) for k in ('x1','y1','x2','y2')]
        candidates = [(max(abs(a-b) for a,b in zip(target,box['xyxy'])), i)
                      for i,box in enumerate(boxes) if box['class_id']==int(row['cls'])]
        if not candidates:
            failed = True
            print(image, 'missing class',row['name'])
            continue
        error,idx = min(candidates)
        boxes.pop(idx)
        errors.append(error)
    print(image,len(errors),'matched by class,',len(boxes),'extra, max coordinate error (px)',round(max(errors,default=0),3))
    failed |= bool(boxes) or max(errors,default=0)>3
sys.exit(int(failed))
