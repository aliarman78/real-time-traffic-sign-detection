"""Check class order and split records. Optionally inspect the original tar files locally."""
import csv
import json
import argparse
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archives', type=Path, help='Optional path to 01_dataset')
args = parser.parse_args()
names = json.loads((root/'weights/classes.json').read_text())
lines = (root/'configs/TT100K_45class.yaml').read_text().splitlines()
if len(set(names)) != 33 or lines[lines.index('names:')+1:] != [f'  {i}: {n}' for i,n in enumerate(names)]:
    raise ValueError('Unexpected class mapping or order')
with (root/'configs/splits.csv').open() as f:
    rows = list(csv.DictReader(f))
if len({r['image'] for r in rows}) != len(rows):
    raise ValueError('Repeated image filename')
with (root/'results/step12/split_statistics_upgrade.csv').open() as f:
    stats = {r['split']:r for r in csv.DictReader(f)}
groups = {}
for split in ('train','val','test'):
    group = {r['image']:int(r['instances']) for r in rows if r['split']==split}
    groups[split] = group
    actual = len(group),sum(group.values()),sum(v==0 for v in group.values())
    if actual != tuple(int(stats[split][k]) for k in ('images','instances','background_images')):
        raise ValueError(split)
    print(split,actual,'images, instances, background images')
if sum(map(len,groups.values())) != len(rows):
    raise ValueError('Unknown split')
print('33 classes and split records verified.')
if args.archives:
    for filename,folder,splits in [('TT100K_33class_trainval_1024.tar','TT33_1024',['train','val']),
                                   ('TT100K_33class_test.tar','TT33_test',['test'])]:
        with tarfile.open(args.archives/filename,'r:') as archive:
            files = [m.name.removeprefix('./') for m in archive if m.isfile()]
        for split in splits:
            prefix = f'{folder}/images/{split}/'
            found = [p[len(prefix):] for p in files if p.startswith(prefix) and p.endswith('.jpg')]
            if sorted(found) != sorted(groups[split]):
                raise ValueError(f'{filename} {split} image list differs from saved records')
            print(split,'archive filenames match')
