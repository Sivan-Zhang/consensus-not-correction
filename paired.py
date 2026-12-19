"""Offline analysis of the SCSI-3 stance panel, including the exploratory drift comparisons.
Run with Python and NumPy. Writes results/results.csv (replaced on rerun). No network or API calls.
"""
from pathlib import Path
import csv
import itertools
import numpy as np

folder = Path(__file__).resolve().parent
models = ('deepseek', 'glm', 'kimi', 'qwen')
conditions = ('support_dominant', 'balanced', 'oppose_dominant')
arms = ('D','R','A0','R0','A1','A2')
rng = np.random.default_rng(20261214)
B = 20000
values = {}
(folder/'results').mkdir(exist_ok=True)
with (folder/'data'/'measurements.csv').open(encoding='utf8',newline='') as f:
    for m,t,j,c,r,a,i,s in list(csv.reader(f))[1:]:
        key = (m,t,j,c,int(r),a,i)
        assert key not in values
        values[key] = float(s)
roots = sorted({k[:3] for k in values})
assert len(roots)==108 and len(values)==1296+3888*6

def group(rd,arm):
    x = np.array([[[values[(*k,c,rd,arm,f'Agent_{i}')] for i in range(1,5)]
                   for c in conditions] for k in roots])
    d = np.mean([abs(x[:,:,i]-x[:,:,j]) for i,j in itertools.combinations(range(4),2)],axis=0)
    return x.mean(2), d, x.std(2)

def distance(m,ref):
    return abs(m[:,[0,2]]-ref[:,[1]])

# One shared root draw matrix for all arms, conditions, directions and rounds.
panels = {}
cells = []
for model in models:
    topics = sorted({t for m,t,j in roots if m==model})
    blocks = [np.array([i for i,k in enumerate(roots) if k[:2]==(model,t)]) for t in topics]
    assert len(blocks)==6 and all(len(x)==(6 if model=='deepseek' else 4) for x in blocks)
    cells.extend(blocks)
    ids = np.concatenate([x[rng.integers(0,len(x),(B,len(x)))] for x in blocks],axis=1)
    panels[model] = np.vstack([np.concatenate(blocks),ids])

m1,d1,sd1 = group(0,'T')
base = distance(m1,m1)
rows = []
def record(rd,scope,metric,draws):
    q = np.quantile(draws[1:],[.025,.975,.05,.95])
    rows.append([rd,scope,metric,draws[0],*q])

for rd in (1,2,3):
    cols = {'span_T1':m1[:,0]-m1[:,2]}
    for arm in arms:
        m,d,sd = group(rd,arm)
        k = d1-d
        c = base-distance(m,m)
        fixed = base-distance(m,m1)
        conv = k[:,[0,2]]>1e-9
        if arm in ('D','A0'):
            print(rd,arm,'without correction / converging',int((conv & (c<=1e-9)).sum()),int(conv.sum()))
        for i in (0,1,2):
            cols[f'M{i}_{arm}'] = m[:,i]
            cols[f'K{i}_{arm}'] = k[:,i]
        for i in (0,1):
            cols[f'C{i}_{arm}'] = c[:,i]
            cols[f'F{i}_{arm}'] = fixed[:,i]
        for name,v in [('K',k),('C',c),('fixed',fixed),('signed',m-m1),('H',abs(m-m1)),('SD',sd-sd1)]:
            cols[name+'_'+arm] = v.mean(1)
        cols['span_'+arm] = m[:,0]-m[:,2]
        cols['A_'+arm] = distance(m,m).sum(1)
        cols['cross_'+arm] = ((m[:,0]<m[:,1]-1e-9)|(m[:,2]>m[:,1]+1e-9)).astype(float)
    for a,b in [('D','R'),('A0','R0'),('A1','R0'),('A0','A1'),('A0','A2'),('A2','R0'),('D','A1')]:
        for k in ['K','C','fixed','H','signed','SD','cross','A','C0','C1','F0','F1','K0','K1','K2']:
            cols[k+'_'+a+'-'+b] = cols[k+'_'+a]-cols[k+'_'+b]
        if a+'-'+b in ('D-R','A1-R0'):
            print(rd,a,b,'negative cells',sum(int(cols['signed_'+a+'-'+b][x].mean()<-1e-9) for x in cells))
    for k in ('C','K'):
        cols[k+'_diff'] = cols[k+'_A0-R0']-cols[k+'_D-R']
    # Quantile bootstrap. The first row is the observed panel.
    for name,x in cols.items():
        draws = {model:x[indices].mean(1) for model,indices in panels.items()}
        draws['pool'] = np.mean(list(draws.values()),axis=0)
        if name=='span_T1':
            den = draws
        for scope,y in draws.items():
            record(rd,scope,name,y)
            if name=='span_D':
                record(rd,scope,'retention',y/den[scope])
with (folder/'results'/'results.csv').open('w',encoding='utf8',newline='') as f:
    out = csv.writer(f)
    out.writerow(['round','scope','metric','estimate','low95','high95','low90','high90'])
    out.writerows(rows)
