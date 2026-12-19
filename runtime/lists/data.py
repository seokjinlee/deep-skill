import numpy as np,torch,io,hashlib
from zipfile import ZipFile
from functools import lru_cache
@lru_cache(maxsize=2)
def unpack(path,key):
    with ZipFile(path) as z,np.load(io.BytesIO(z.read(key+'.npz')),allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def stream(path,seed):
    # Only flat training data available here.
    raw=unpack(path,'flat')
    g=np.random.default_rng([seed,19883])
    d=g.permutation(10);o=g.permutation(4)
    flat={}
    for k,rows in raw.items():
        b=rows.copy()
        b[:,1:2]=d[b[:,1:2]]
        b[:,2]=o[b[:,2]]
        b[:,3:]=d[b[:,3:]]
        flat[int(k)]=b
    assert [len(flat[n]) for n in range(2,6)]==[349,3413,7995,6852]
    return flat,d,o

def schedule(data,seed,pol,smoke=False):
    rng=np.random.default_rng([seed,456])
    big=[];small=[]
    for n in range(2,6):
        order=rng.permutation(len(data[n]))
        for j in range(0,len(order),64):
            (small if n==2 else big).append(data[n][order[j:j+64]])
    rng.shuffle(big)
    if smoke:big=big[:8]
    cut=(len(small)+len(big))//4
    total=len(small)+len(big)-cut
    pos=set({'early':range(len(small)),'late':range(total-len(small),total),
        'mixed':rng.choice(total,len(small),replace=False)}[pol])
    a=iter(big);b=iter(small)
    return [next(b) if i in pos else next(a) for i in range(total+cut)],cut

def replay(data,seed,smoke=False):
    rng=np.random.default_rng([seed,2993])
    return [data[n][rng.integers(len(data[n]),size=64)] for n in rng.permutation(np.repeat([2,3,4,5],1 if smoke else 40))]

def order_graph(rows):
    # Winner is above loser. All observed unequal pairs must be selective.
    for k in range(4):
        prior={i:set() for i in range(10)}
        for y,op,a,b in rows:
            if op!=k:continue
            if y not in (a,b):break
            if a!=b:prior[y].add(a if y==b else b)
        else:
            ordering=[]
            while prior:
                eligible=[v for v,t in prior.items() if not t]
                if len(eligible)!=1:break
                j=eligible[0];ordering.append(j);del prior[j]
                for p in prior.values():p.discard(j)
            if len(ordering)==10:return k,np.argsort(ordering)
    return None

def evidence(batches):
    obs=set()
    for i,b in enumerate(batches,1):
        if b.shape[1]==5:
            obs.update(map(tuple,b[:,1:].tolist()))
            q=order_graph(obs)
            if q is not None:return i,q
    return None,None

def hashes(batches,cut):
    buf=[b[:,0].astype('<i8').tobytes() for b in batches]
    h=lambda x:hashlib.sha256(b''.join(x)).hexdigest()
    return dict(trace=h(buf),multiset=h(sorted(buf)),tail=h(buf[-cut:]),
          larger=h([a for a,b in zip(buf,batches) if b.shape[1]>5]),binary=h([a for a,b in zip(buf,batches) if b.shape[1]==5]))
