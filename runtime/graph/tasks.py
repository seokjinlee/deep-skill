"""Independent synthetic multi-parent teachers and warmup-only graph recovery."""
from itertools import permutations, product
import hashlib
import numpy as np

D,W,K,H=8,12,6,4
T=D*W-1
G=list(permutations(range(3)))
MUL=np.array([[G.index(tuple(a[e] for e in b)) for b in G] for a in G])
MAPS=np.array(list(permutations(range(K))))
BITS=((np.arange(16)[:,None]>>np.arange(H))&1)
def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data,dtype='<i8').tobytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)

class Teacher:
    def __init__(self,seed):
        self.seed=seed
        # Path parity alone does not ensure equal local edge support. Reject
        # graphs violating that condition before any outcomes or fits exist.
        self.draw=0
        bits=np.array([(0,*v) for v in product((0,1),repeat=7)])
        while True:
            r=self.rng(1+1000*self.draw)
            self.fam=np.stack([r.permutation(np.repeat(np.arange(3),4)) for _ in range(D)]).ravel()
            self.parents=np.full((T+1,2),-1,dtype=int)
            for i in range(W,T+1):
                opts=np.arange((i//W-1)*W,(i//W)*W)
                self.parents[i]=r.choice(opts[self.fam[opts]==self.fam[i]],2,replace=False)
            path=self.paths(np.full(len(bits),T),bits)
            def edges(mask):
                return set(zip(path[mask,1:].ravel(),bits[mask,1:].ravel()))
            parity=bits.sum(1)%2
            if edges(parity==0)==edges(parity==1):break
            self.draw+=1
            require(self.draw<1000,'could not draw a parity-matched teacher')
        self.maps=np.vstack([MAPS[r.choice(len(MAPS),W,replace=False)] for _ in range(D)])
        self.pos=r.integers(4,size=D)
        self.par=seed%2
        self.anc=[None]*D;self.anc[-1]=np.array([T])
        for d in range(D-2,-1,-1):self.anc[d]=np.unique(self.parents[self.anc[d+1]])
    def rng(self,n):
        return np.random.default_rng([self.seed,24541,n])
    def active(self,pack):
        return BITS[pack,self.pos]
    def paths(self,i,b):
        path=np.full((len(i),D),-1)
        for d in reversed(range(D)):
            use=i//W==d
            path[use,d]=i[use]
            if d:
                ix=path[:,d]>=0
                path[ix,d-1]=self.parents[path[ix,d],b[ix,d]]
        return path
    def label(self,ids,x,b):
        path=self.paths(ids,b)
        y=np.zeros(len(ids),dtype=int)
        for d in range(D):
            u=path[:,d]
            y=np.where(u>=0,MUL[y,self.maps[u,x[:,d]]],y)
        return y
    def sample(self,ids,stream,held=False):
        r=self.rng(stream)
        x=r.integers(K,size=(len(ids),D))
        pack=r.integers(16,size=x.shape)
        b=self.active(pack)
        # Strict target parity. Flip one fair bit when needed.
        flip=((b[:,1:].sum(1)+self.par+int(held))%2)*(ids==T)
        pack[:,1]^=flip<<self.pos[1]
        b[:,1]^=flip
        return np.column_stack([ids,x,pack,self.label(ids,x,b)])
    def relabel(self,z):
        z[:,-1]=self.label(z[:,0],z[:,1:9],self.active(z[:,9:17]))

def possible(z,b,x,y):
    """Conservative propagation. Test consistency on cells with determined parents only."""
    idx=np.arange(W*W)
    pp=np.stack((idx//W,idx%W))
    state=z[np.arange(len(y))[:,None],pp[b]]
    cell=np.where(state<0,36,K*x[:,None]+state)
    table=np.full((W*W,37),-1,dtype=np.int64)
    # Repeated cells need not have stable write order. The consistency check
    # below rejects all conflicting writes, irrespective of which value survived.
    table[idx[None,:],cell]=y[:,None]
    table[:,36]=-1
    good=np.flatnonzero(((state<0)|(table[idx[None,:],cell]==y[:,None])).all(0))
    return pp[:,good].T,table[good]

def infer(warm,known_pos=None):
    """Only published tags, symbols, packed observations and outcomes enter infer()."""
    ids,x,pack,y=warm[:,0],warm[:,1:9],warm[:,9:17],warm[:,-1]
    z=np.full((len(ids),W),-1,dtype=int)
    for u in range(W):
        ix=ids==u
        root=np.full(K,-1,dtype=int)
        root[x[ix,0]]=y[ix]
        require(np.array_equal(root[x[ix,0]],y[ix]),'nondeterministic root')
        z[:,u]=root[x[:,0]]
    parents={};cue_options=[]
    for d in range(1,D):
        later=np.flatnonzero(ids//W>d)
        symbols=BITS[pack[:,d]]
        candidates={}
        tags=range(d*W,(d+1)*W) if d<D-1 else [T]
        for h in (range(H) if known_pos is None else [int(known_pos[d])]):
            c={}
            for u in tags:
                ix=ids==u
                pairs,table=possible(z[ix],symbols[ix,h],x[ix,d],y[ix])
                if not len(pairs):break
                c[u]=(pairs,table)
            if len(c)==len(tags):candidates[h]=c
        require(len(candidates)>0,'no admissible cue')
        cue_options.append(list(candidates))
        nxt=np.full_like(z,-1)
        for u in tags:
            all_pairs=[]; first=None
            for h,c in candidates.items():
                pairs,table=c[u]
                all_pairs.append(pairs)
                if not len(later):continue
                # Chunk large ambiguous candidate sets to bound peak memory.
                for start in range(0,len(pairs),12):
                    a=pairs[start:start+12]
                    st=z[later[:,None],a.T[symbols[later,h]]]
                    cell=np.where(st<0,36,6*x[later,d,None]+st)
                    v=table[start+np.arange(len(a))[None,:],cell]
                    if first is None:first=v[:,0].copy()
                    first[~(v==first[:,None]).all(axis=1)]=-1
                    if (first<0).all():break
            parents[u]=np.unique(np.vstack(all_pairs))+(d-1)*W
            if first is not None:nxt[later,u%W]=first
        z=nxt
    pools=[None]*D;pools[-1]=np.array([T])
    for d in range(D-2,-1,-1):
        pools[d]=np.unique(np.concatenate([parents[i] for i in pools[d+1]]))
    return pools[:-1],cue_options

def make(seed,smoke=False):
    t=Teacher(seed)
    steps,batch,warm=(9,16,2) if smoke else (960,128,96)
    early=3*(steps-warm)//4
    pre=t.sample(t.rng(2).integers(T+1,size=batch*warm),3)
    order=np.arange(steps-warm)
    levels=order%7
    t.rng(4).shuffle(levels[:early]);t.rng(5).shuffle(levels[early:])
    slots=np.arange(early);slots=slots[slots%5!=0]
    order[slots]=slots[np.argsort(levels[slots],kind='stable')]
    counts=np.where(np.arange(len(levels))<early,batch*3//4,batch//4)
    target=t.sample(np.full(int(sum(batch-counts)),T),6)
    repeats=np.repeat(levels,counts)
    draw=t.rng(7).random(len(repeats))
    target_blocks=np.split(target,np.cumsum(batch-counts)[:-1])
    true=t.anc[:-1]
    # Fallback comparison replaces exactly the first three levels of the true
    # support by another family with equal repetition multiplicities.
    remote=true.copy()
    for j in range(3):
        opts=np.arange(W*j,W*(j+1))
        unrelated=opts[t.fam[opts]==(t.fam[T]+1)%3]
        remote[j]=t.rng(40+j).choice(unrelated,len(true[j]),replace=False)
    streams={};audits={};info={}
    for variant in ['known','hidden']:
        groups,choices=infer(pre,t.pos if variant=='known' else None)
        for j,w in enumerate(true):
            require(set(w)<=set(groups[j]),'discovery lost a true ancestor')
            require(int(t.pos[j+1]) in choices[j],'discovery lost a true cue')
        control=[]
        for j,g in enumerate(groups):
            r=t.rng(60+j)
            while True:
                perm=r.permutation(W)
                if np.all(perm!=np.arange(W)):break
            control.append(W*j+perm[g%W])
        vals=dict(inferred=groups,permuted=control,oracle=true,remote=remote)
        info[variant]=dict(offers=choices,pools={k:[a.tolist() for a in v] for k,v in vals.items()})
        for kind,opts in vals.items():
            ids=np.zeros(len(draw),dtype=int)
            for j,level in enumerate(opts):
                ix=repeats==j
                ids[ix]=level[(draw[ix]*len(level)).astype(int)]
            source=t.sample(ids,8)
            src_blocks=np.split(source,np.cumsum(counts)[:-1])
            for ordered in ([False,True] if kind in ('inferred','permuted') else [False]):
                schedule=kind+('_ordered' if ordered else '')
                key=(variant,schedule)
                blocks=[src_blocks[i] for i in (order if ordered else np.arange(len(order)))]
                post=np.stack([np.vstack([a,b]) for a,b in zip(blocks,target_blocks)])
                stream=np.concatenate([pre.reshape(warm,batch,-1),post])
                streams[key]=stream
                audits['_'.join(key)]=dict(trace=digest(stream),multiset=hashlib.sha256(''.join(sorted(map(digest,blocks))).encode()).hexdigest(),tail=digest(post[early:]))
                require(np.array_equal(np.concatenate([v[n:] for n,v in zip(counts,post)]),target),'target exposure changed')
                if ordered:
                    prev=audits['_'.join((variant,kind))]
                    require(all(prev[k]==audits['_'.join(key)][k] for k in ('tail','multiset')),'ordered multiset changed')
        for u,v in [('inferred','permuted'),('oracle','remote')]:
            a,b=[streams[variant,m][warm:] for m in (u,v)]
            require(np.array_equal(a[:,:,1:-1],b[:,:,1:-1]),'symbol or cue mismatch')
            def hist(y):return np.sort(np.bincount(y[:,:,0].ravel(),minlength=T+1)[:84].reshape(7,W),axis=1)
            require(np.array_equal(hist(a),hist(b)),'repetition mismatch')
            if u=='oracle':require(np.array_equal(a[levels>=3],b[levels>=3]),'nonremote changed')
    # Both learners see the exact same rows, in the same order, with the
    # same warm-up-only controller output. Neither receives a true bit index.
    info['guided']=info['hidden']
    for (variant,kind),stream in list(streams.items()):
        if variant=='hidden':
            streams['guided',kind]=stream
            audits['guided_'+kind]=audits['hidden_'+kind].copy()
    n=128 if smoke else 4096
    test=t.sample(np.full(n,T),10,held=True)
    seen=t.sample(np.full(n//2,T),11)
    dev=t.sample(np.full(32 if smoke else 512,T),12)
    whole=np.concatenate([pre[pre[:,0]==T],target])
    def paths(z):
        b=t.active(z[:,9:17])
        return set(map(tuple,b[:,1:])),b[:,1:].sum(1)%2
    a,p=paths(whole);b,q=paths(test)
    require((p==t.par).all() and (q!=t.par).all() and a.isdisjoint(b),'invalid split')
    if not smoke:require(len(a)==len(b)==64,'missing target paths')
    edges=lambda z:set(zip(t.paths(z[:,0],t.active(z[:,9:17]))[:,1:].ravel(),t.active(z[:,9:17])[:,1:].ravel()))
    if not smoke:require(edges(whole)==edges(test),'target edge mismatch')
    off=np.setdiff1d(np.arange(84),np.concatenate(true))
    off=t.sample(np.repeat(off,2 if smoke else 16),13)
    details=dict(rejected_graphs=t.draw,curricula=info,streams=audits,truth=t.pos.tolist(),warm=digest(pre),targets=digest(target),test=digest(test),train_paths=len(a),test_paths=len(b))
    return t,streams,details,dict(test=test,dev=dev,seen=seen,off=off)
