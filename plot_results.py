"""Rebuild the README chart with matplotlib from the seed 0 tables."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent

def table(path):
    with (root / 'results' / path).open() as f:
        return list(csv.DictReader(f))

clean = table('step12/results_upgrade.csv') + table('step15/results_R8.csv')
blur = table('step14/robustness_step14.csv') + table('step15/robustness_step15.csv')
models = ['R1_', 'R4_', 'R8_']
values = [[float(next(row[key] for row in data if row[field].startswith(model)
                      and row.get('condition','motion_blur_15px')=='motion_blur_15px'))
           for model in models] for data, key, field in
          [(clean,'test_mAP50','run'), (blur,'mAP50','model')]]
fig, ax = plt.subplots(figsize=(10,4.1))
fig.subplots_adjust(left=.26, right=.935, bottom=.15, top=.76)
fig.text(.038,.877,'How motion blur changes detection performance',size=18,weight='bold',color='#112b45')
fig.text(.04,.795,'TT100K   /   33 classes   /   seed 0   /   mAP@0.5',size=11,color='#43586c')
for i,(scores,label,color) in enumerate(zip(values,['Clean','15 px horizontal blur'],['#254d83','#008579'])):
    bars=ax.barh([2-j+.16-i*.32 for j in range(3)],scores,.255,color=color,label=label)
    ax.bar_label(bars,fmt='%.3f',padding=5,color=color,weight='bold',fontsize=11)
ax.set_yticks([2,1,0],['640 px','1024 px','1024 px + blur training'])
ax.set_xlim(0,1)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#dee6eb')
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=9,labelsize=11,colors='#29435c')
ax.legend(loc='lower right',bbox_to_anchor=(1.05,1),frameon=False,ncol=2,fontsize=11)
fig.savefig(root/'figures'/'motion-blur.png',dpi=170)
