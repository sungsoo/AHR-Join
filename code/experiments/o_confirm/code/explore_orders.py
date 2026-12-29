#!/usr/bin/env python3
"""The exploration before plan 19 (not a test): ten orders for the candidates of the learned score on the FIRST half of the DBLP--Scholar queries behind the free keys, 600 samples, with and without the factor 1/sqrt(i).

    python explore_orders.py first_half.npz > exploration_orders.txt

first_half.npz holds five scores for every candidate pair and no text. The script was moved here from a work folder; only the paths changed.
"""
import sys
from pathlib import Path

import numpy as np

import run_o_confirm as o

L = o.lm; q, x = L.q, L.x; D = np.load(Path(sys.argv[1])); n = len(D["truth"])
Q={'easy':np.zeros(n,bool),'n0':D['n0'],'similarity':D['learned'],'partner':D['truth'],'asked':np.zeros(len(D['n0']),int),'key_calls':0,'exact_right':D['exact_right'],'exact_wrong':0}
c0=L.Residual(Q,D['learned']); print('N',c0.N,'scan',c0.scan.sum(),'pi',round(c0.pi,3)); rng=np.random.default_rng(7); S=[c0.draw(rng) for _ in range(600)]; print('n',np.mean([a for a,_ in S]))
rk=lambda a: np.argsort(np.argsort(a,kind='stable'),kind='stable')/len(a)
O={s:D[s] for s in ('learned','jaccard','tfidf','trigram','neural')}; O|={'mean tri+learned':D['trigram']+D['learned'],'prod':D['trigram']*D['learned'],'rank mean':rk(D['trigram'])+rk(D['learned']),'mean of 3 strings':D['jaccard']+D['tfidf']+D['trigram'],'mean of 5 ranks':sum(rk(D[s]) for s in ('learned','jaccard','tfidf','trigram','neural'))}
for name,a in O.items():
    c=L.Residual(Q,a); r=[]
    for mixed in (True,False):
        value=L.spread(c,D['learned']) if mixed else None
        if value is None:
            o=np.lexsort((np.arange(len(c.sim)),-c.sim)); value=np.empty(len(o)); value[o]=np.arange(len(o),0,-1.)
        C=L.Cut(c,value); t=[]; cal=[]
        for m,drawn in S:
            s=drawn[c.has[drawn]]; vis=np.zeros(c.W,bool); vis[drawn]=True; t.append(C.deliver('mixed',q.cut(C.partner['mixed'][s],m),vis)); cal.append(c.scan[drawn].sum())
        T=L.told(t); r.append(f"{T['calls']:8.0f} low {100*T['low']:4.1f}")
    print(f"{name:20s} scan {c.scan.sum():6d} calib {np.mean(cal):6.0f} | mixed {r[0]} | raw {r[1]}")
