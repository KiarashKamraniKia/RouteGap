import argparse,json
from pathlib import Path
from routegap.storage import writable
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);d=writable(p.parse_args().folder)
r=json.loads((d/'summary.json').read_text())
fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
for i,k in enumerate(['full','oracle','near','11','10','01','00','interaction']):
    v=r['interaction'] if k=='interaction' else r['methods'][k]['d']
    ax.errorbar(i,v['mean'],yerr=[[v['mean']-v['lo']],[v['hi']-v['mean']]],fmt='o',
                color='#a74c22' if i==7 else '#126a71',lw=2.5,capsize=5)
ax.set_xticks(range(8),['Full','Source','Near','11','10','01','00','Interaction'])
ax.set_ylabel('Mean contrast (nats), 95% bootstrap CI')
ax.set_title(f"RouteGap   /   {r['split']}   /   {r['n']} units",loc='left')
ax.axhline(0,color='#4b6176',ls='--',lw=1);ax.spines[['right','top']].set_visible(False)
fig.savefig(d/'contrast.png',dpi=180)
