"""Pitch-vs-LOS decomposition of cone exits (docs/cone-exit-analysis.md section 2).
Reads runs/analysis-cone-exit-2026-09-26/exits.csv produced by tools/analyze_cone_exit.py.
"""
import csv,math,statistics as st
from pathlib import Path
E=list(csv.DictReader(open('runs/analysis-cone-exit-2026-09-26/exits.csv')))
f=lambda e,k: float(e[k])
cache={}
res=[]
for e in E:
    if e['killed_round']!='False' or f(e,'dir_change_deg')<=90: continue
    p=Path(e['run'],'candidate',e['cell'],e['round']+'.csv')
    if p not in cache: cache[p]=list(csv.DictReader(open(p)))
    r=cache[p]; i=int(e['tick'])
    qs=[float(r[j]['a_own_q_radps']) for j in range(i-30,i)]
    rs=[float(r[j]['a_own_r_radps']) for j in range(i-30,i)]
    nose_el=-math.degrees(sum(qs)/60)   # nose pitching up lowers target elevation
    nose_az=-math.degrees(sum(rs)/60)
    del_=f(e,'exit_el')-f(e,'start_el'); daz=f(e,'exit_az')-f(e,'start_az')
    res.append((del_,nose_el,del_-nose_el,daz,nose_az,daz-nose_az, st.mean(float(r[j]['a_own_g_acc']) for j in range(i-30,i)), st.mean(float(r[j]['b_own_g_acc']) for j in range(i-30,i)), st.mean(float(r[j]['a_elevator']) for j in range(i-30,i))))
print('n',len(res))
names=['d_el','nose_el','los_el','d_az','nose_az','los_az','nzA','nzB','elevA']
for k,n in enumerate(names):
    v=sorted(x[k] for x in res); print(f'{n:8s} median {st.median(v):7.2f}  p10 {v[len(v)//10]:7.2f}  p90 {v[9*len(v)//10]:7.2f}')
dom=sum(1 for x in res if abs(x[1])>abs(x[2])); print('nose-dominated el change',dom,'of',len(res))
print('nose pitch-up (q>0 integral) count',sum(1 for x in res if x[1]<0))
