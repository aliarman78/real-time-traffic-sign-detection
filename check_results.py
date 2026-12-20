"""Check reported metrics from saved CSVs with Python 3. No GPU required."""
import csv
from pathlib import Path
from statistics import mean, stdev

def rows(step, name):
    path = Path(__file__).parent / 'results' / f'step{step}' / (name + '.csv')
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check(actual, target, digits=3):
    if round(float(actual), digits) != target:
        raise ValueError((actual, target))

runs = rows(19, 'results_step19')
for group, expected in zip(rows(19, 'seed_summary'), [(0.838,0.004),(0.926,0.004)]):
    sample = [float(r['test_mAP50']) for r in runs if r['run'].startswith(group['group'][:2]+'_')]
    assert len(sample)==3
    for fn, field, target in zip((mean,stdev),('mean','SD'),expected):
        check(fn(sample), target)
        check(fn(sample), round(float(group['test_mAP50_'+field]),9),9)
    print(group['group'],round(mean(sample),4),round(stdev(sample),4))

models = rows(12,'results_upgrade') + rows(15,'results_R8') + runs + rows(23,'results_step23') + rows(25,'results_step25')
scores = {}
for row in models:
    if '_seed' in row['run']:
        continue
    model = row['run'].split('_')[0]
    value = float(row['test_mAP50'])
    check(value,round(scores.setdefault(model,value),6),6)
assert len(scores)==11
for i,v in enumerate([.834,.921,.802,.928,.739,.856,.840,.930,.865,.880,.690],1):
    check(scores[f'R{i}'],v)
for step,model,value in [(14,'R4_',.530),(15,'R8_',.839)]:
    x, = [r for r in rows(step,'robustness_step'+str(step)) if r['condition']=='motion_blur_15px' and r['model'].startswith(model)]
    check(x['mAP50'],value)
for step,delta in [(16,.094),(23,.048),(25,-.048)]:
    check(rows(step,'bootstrap_paired_differences')[0]['difference'],delta)
for precision,fps,score in [('FP16',62.6,.928),('INT8',84.1,.922)]:
    r, = [r for r in rows(18,'tensorrt_int8') if r['engine'].startswith('R8_') and r['engine'].endswith(precision)]
    check(r['FPS'],fps,1)
    check(1000/float(r['pipeline_ms']),fps,1)
    check(r['test_mAP50'],score)
ap = rows(17,'per_class_ap_std45')
base,final = [{r['class']:float(r['AP50']) for r in ap if r['run'].startswith(prefix)} for prefix in ('R1_','R8_')]
assert len(base)==len(final)==45 and all(final[k]>base[k] for k in base)
check(mean(base.values()),.792)
check(mean(final.values()),.901)
for step,file,expected in [(20,'cctsdb_results',[.401,.529,.515,.338]),(22,'cctsdb_trained_official',[.815,.860])]:
    values=[round(float(r['mAP50']),3) for r in rows(step,file) if r['group']=='all']
    assert values==expected,values
check(rows('20b','cctsdb_bootstrap_differences')[0]['diff'],.127)
check(rows(21,'second_stage_bootstrap')[-1]['diff'],.013)
for r in rows(24,'background_check'):
    if r['set']=='full_folder':
        other, = [q for q in rows(10,'results_test_split') if q['condition']=='other_standard_check' and q['model']==r['model']]
        check(r['mAP50'],round(float(other['mAP50']),8),8)
print('Selected checks passed across 15 result groups.')

def overlap(a,b):
    def area(r):
        return (r[2]-r[0])*(r[3]-r[1])
    x,y,u,v = [float(a[k]) for k in ('x1','y1','x2','y2')]
    X,Y,U,V = [float(b[k]) for k in ('x1','y1','x2','y2')]
    inter = max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
    return inter/(area((x,y,u,v))+area((X,Y,U,V))-inter)

for image in rows(26,'figure_images'):
    gt=[g for g in rows(26,'ground_truth') if g['image']==image['image']]
    assert len(gt)==int(image['signs'])
    for model,key in [('baseline','base'),('yolo11s','y11'),('final','final')]:
        preds=[p for p in rows(26,'predictions') if p['image']==image['image'] and p['model']==model and float(p['conf'])>=0.25]
        correct=wrong=missed=0
        for g in gt:
            score,index=max(((overlap(g,p),i) for i,p in enumerate(preds)),default=(0,None))
            if score<0.5:
                missed+=1
            elif preds.pop(index)['cls']==g['cls']:
                correct+=1
            else:
                wrong+=1
        assert [correct,wrong,missed,len(preds)]==[int(image[key+'_'+field]) for field in ('correct','wrong','missed','fa')],(model,image['image'])
print('Figure counts match the saved boxes for all five scenes and three models.')
