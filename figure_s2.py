"""Replot the four archived arms using the paired estimates from paired.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent / "results"
with (folder/'results.csv').open(newline='',encoding='utf8') as f:
    data = {(int(r['round']),r['metric']):[float(r[c]) for c in ['estimate','low95','high95']]
            for r in csv.DictReader(f) if r['scope']=='pool'}
fig,axes = plt.subplots(1,2,figsize=(10.5,3.65),sharey=True,layout='constrained')
for ax,arms,title in zip(axes,[['R','A1','A2','D'],['R0','A1','A2','A0']],
                         ['July baseline','December replay baseline']):
    for k,arm in enumerate(arms):
        for rd in (1,2,3):
            m,lo,hi=data[rd,'K_'+arm]
            ax.errorbar(rd+(k-1.5)*.13,m,yerr=[[m-lo],[hi-m]],fmt=['o','s','^','D'][k],
                        color=['#39567f','#be591e','#278266','#794992'][k],
                        markersize=4,capsize=3,lw=1.35,label=arm if rd==1 else None)
    ax.axhline(0,color='.6',lw=.8)
    ax.set(xticks=[1,2,3],xlabel='Round',title=title,xlim=(.55,3.45),ylim=(-.04,.29))
    ax.legend(ncol=4,frameon=False,loc='upper center',columnspacing=.9,handletextpad=.2)
axes[0].set_ylabel('Convergence K')
fig.savefig(folder/'K_by_arm.png',dpi=240)
