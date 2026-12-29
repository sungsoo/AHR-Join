"""Independent check of experiment 17 with the Jaccard score. Written from the text of the paper; imports nothing of this project.

    python check_independent.py FOLDER_OF_DBLP_SCHOLAR OUTPUT.json        (tableA.csv, tableB.csv, train/valid/test.csv; about 15 seconds)

It builds the free keys, the candidates (Jaccard similarity of the words of title and authors, floor .10), the scan and one cut again, with other random samples.
"""
import csv, re, sys, json, unicodedata, collections, numpy as np, time
from scipy import sparse, stats
t0=time.time(); D=sys.argv[1].rstrip('/')+'/'
rd=lambda f:list(csv.DictReader(open(D+f,encoding='utf-8')))
A,B=rd('tableA.csv'),rd('tableB.csv'); part=collections.defaultdict(set)
for f in('train','valid','test'):
    for r in rd(f+'.csv'):
        if r['label']=='1': part[r['rtable_id']].add(r['ltable_id'])
norm=lambda s:re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKD',s or '').encode('ascii','ignore').decode().lower())
def year(s):
    try: return str(int(float(s)))
    except ValueError: return ''
stop=set("a an and as at by for from in is its of on or the to using via with".split()); print(len(stop),'function words')
def keys(r):
    t=norm(r['title']); y=year(r['year']); g=''.join(t); c=[w for w in t if w not in stop]; a=norm((r['authors'] or '').split(',')[0])
    return [(' '.join(t),y) if t and y else None,' '.join(t) if len(t)>=2 else None,g if len(g)>=12 else None,frozenset(c) if len(c)>=2 else None,(tuple(c[:3]),a[-1]) if len(c)>=3 and a else None]
idx=[collections.defaultdict(list) for _ in range(5)]
for i,r in enumerate(A):
    for d,k in zip(idx,keys(r)):
        if k is not None: d[k].append(i)
link=[]
for r in B:
    h=(-1,-1)
    for s,(d,k) in enumerate(zip(idx,keys(r))):
        if k is not None and len(d.get(k,()))==1: h=(d[k][0],s); break
    link.append(h)
has=[r['id'] in part for r in B]; ok=[h[0]>=0 and A[h[0]]['id'] in part.get(r['id'],()) for h,r in zip(link,B)]
print('queries',len(B),'matchable',sum(has),'links',sum(h[0]>=0 for h in link),'right',sum(ok),'wrong',sum(h[0]>=0 and not o for h,o in zip(link,ok)),'share',sum(ok)/sum(has))
W=[i for i,h in enumerate(link) if h[0]<0]; print('residual queries',len(W))
voc={}; 
def mat(R):
    r,c=[],[]
    for i,x in enumerate(R):
        for w in set(norm(' '.join([x['title'] or '',x['authors'] or '']))): r.append(i); c.append(voc.setdefault(w,len(voc)))
    return r,c,len(R)
a,b=mat(A),mat([B[i] for i in W]); M=[sparse.csr_matrix((np.ones(len(r)),(r,c)),shape=(n,len(voc))) for r,c,n in(a,b)]; la,lb=[np.asarray(m.sum(1)).ravel() for m in M]
I=(M[1]@M[0].T).tocsr(); I.sort_indices(); row=np.repeat(np.arange(I.shape[0]),np.diff(I.indptr)); s=I.data/(la[I.indices]+lb[row]-I.data); keep=s>=.10-1e-12; row,col,s=row[keep],I.indices[keep],s[keep]
o=np.lexsort((col,-s,row)); row,col,s=row[o],col[o],s[o]; st=np.searchsorted(row,np.arange(len(W)+1)); rank=np.arange(len(row))-st[row]+1
ids={r['id']:i for i,r in enumerate(A)}; P=np.zeros(len(W),int)
for q,i in enumerate(W):
    t={ids[x] for x in part.get(B[i]['id'],())}
    if t:
        v=[k for k in range(st[q],st[q+1]) if col[k] in t]; P[q]=rank[v[0]] if v else -1
L=np.diff(st); scan=np.where(P>0,P,L); print('partners above floor',(P>0).sum(),'below',(P<0).sum(),'pairs',len(row),'scan',scan.sum(),'pi above floor',sum(ok)/(sum(ok)+(P>0).sum()))
mix=s/np.sqrt(rank); order=np.argsort(-mix,kind='stable'); place=np.empty(len(order),int); place[order]=np.arange(len(order)); hit=np.where(P>0)[0]; pp=np.full(len(W),-1); pp[hit]=place[st[hit]+P[hit]-1]; N=len(hit)
c=max(k for k in range(100) if stats.beta.ppf(.05,100-k,k+1)>=.95); print('tolerated failures at n=100:',c)
rg=np.random.default_rng(77); low=lowU=0; cost=[]; R=1000
for _ in range(R):
    o=rg.permutation(len(W)); f=np.cumsum(P[o]>0); m=int(np.searchsorted(f,100))+1; n=max(100,int(np.ceil(99*(len(W)-1+1)/(m-1)/40))); m=int(np.searchsorted(f,n))+1 if n<=N else len(W)
    S=o[:m]; found=S[P[S]>0]; nn=len(found); cc=max(k for k in range(nn) if stats.beta.ppf(.05,nn-k,k+1)>=.95) if nn!=100 else c
    cut=np.sort(pp[found])[::-1][cc]; rest=np.ones(len(W),bool); rest[S]=False; sel=place<=cut; cnt=np.zeros(len(W),int); np.add.at(cnt,row[sel],1)
    good=(P>0)&(pp<=cut); got=np.count_nonzero(good&rest)+nn; low+=got<.95*N; ask=scan[S].sum()+np.where(good,P,cnt)[rest].sum(); cost.append(ask)
print('one cut: short',low/R,'mean questions',np.mean(cost),'of scan',np.mean(cost)/scan.sum(),'sec',round(time.time()-t0))
json.dump({"queries":len(B),"matchable":int(sum(has)),"links":int(sum(h[0]>=0 for h in link)),"right":int(sum(ok)),"residual queries":len(W),"partners above the floor":int((P>0).sum()),"below":int((P<0).sum()),"candidate pairs":len(row),"scan":int(scan.sum()),"one cut":{"runs":R,"seed":77,"low":low/R,"calls":float(np.mean(cost))}},open(sys.argv[2],'w'),indent=1)
