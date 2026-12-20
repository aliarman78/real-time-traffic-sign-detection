"""Run the verified R8 checkpoint on one image or a folder of images."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHA256 = 'aa729b3c870a654d0b25107908441e593ac728c10543c8bff0f9a4afa2b6707d'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights/best.pt')
    parser.add_argument('--device', default='cpu', help='cpu or a CUDA device index')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--out', type=Path, default=Path('runs/r8'))
    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error('Set --conf above 0 and at most 1.')
    if not args.weights.is_file() or hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA256:
        parser.error('Missing or mismatched R8 checkpoint. See MODEL.md.')
    files = sorted(args.source.iterdir()) if args.source.is_dir() else [args.source]
    files = [p for p in files if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}]
    if not files:
        parser.error('Supply an image or a folder containing images.')
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    names = json.loads((ROOT / 'weights/classes.json').read_text())
    if model.names != dict(enumerate(names)):
        raise ValueError('Class order differs from the R8 training labels.')
    args.out.mkdir(parents=True, exist_ok=False)
    for path in files:
        result = model.predict(source=str(path.resolve()), imgsz=1024, conf=args.conf,
                               device=args.device, verbose=False)[0]
        detections = []
        for x1,y1,x2,y2,score,index in result.boxes.data.cpu().tolist():
            detections.append(dict(label=names[int(index)], class_id=int(index),
                                   confidence=score, xyxy=[x1,y1,x2,y2]))
        (args.out / (path.name+'.json')).write_text(json.dumps(detections, indent=2))
        result.save(filename=str(args.out / (path.name+'.jpg')))
        print(f'{path.name}  {len(detections)} detections')


if __name__ == '__main__':
    main()
