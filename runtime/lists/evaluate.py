"""Only for evaluation. Exact semantics never supply training gradients or select models."""
import random
from collections import defaultdict
import numpy as np,torch
from .data import unpack

def value(k,x):
    if k==0:return max(x)
    if k==1:return min(x)
    if k==2:
        z=sorted(x);n=len(x)
        return (z[(n-1)//2]+z[n//2])//2
    return sum(x)%10

def generate(seed,per_depth):
    # Two affected chains meet below the root. Only one substitution survives the merge.
    rng=random.Random(723879+seed)
    def apply(k,n,children):
        slots=rng.sample(range(n),len(children)); base=rng.choices(range(10),k=n)
        results=[]
        for u in range(3):
            x=list(base);digits=base.copy()
            for j,z in zip(slots,children):x[j],digits[j]=z[u]
            results.append(((k,tuple(x)),value(k,digits)))
        return results
    def extend(child):
        for _ in range(200):
            z=apply(rng.randrange(4),rng.randrange(2,6),[child])
            if len(set(y for _,y in z))>1:return z
        raise RuntimeError('propagation')
    def make(depth):
        cut=rng.randrange(2,depth)
        for _ in range(500):
            a,b=rng.sample(range(10),2)
            left=[(v,v) for v in [a,b,a]];right=[(v,v) for v in [a,a,b]]
            for i in range(depth-cut):
                left=extend(left);right=extend(right)
            z=apply(rng.randrange(3),rng.randrange(2,6),[left,right])
            if z[0][1]==z[2][1] and z[1][1]!=z[0][1]:break
        else:raise RuntimeError('merge')
        for i in range(cut-1):z=extend(z)
        assert z[0][1]!=z[1][1] and z[0][1]==z[2][1]
        return z
    groups=defaultdict(list);roots=[];labels=[];cache={}
    def encode(x):
        if isinstance(x,int):return x,0
        if x in cache:return cache[x]
        op,kids=x
        ix,h=zip(*(encode(v) for v in kids))
        height=1+max(h);idx=10+len(cache)
        groups[height,len(kids)].append((idx,op,*ix))
        cache[x]=(idx,height)
        return idx,height
    for depth in [5,8,12]:
        for _ in range(per_depth):
            t=make(depth)
            idx,h=zip(*(encode(x) for x,y in t));assert set(h)=={depth}
            roots.append(idx);labels.append([y for x,y in t])
    return dict(roots=np.array(roots),labels=np.array(labels),total=len(cache)+10,
              **{f'b{h:02d}_{n}':np.array(b) for (h,n),b in sorted(groups.items())})

def pack(panel,ops):
    blocks=[]
    for key in sorted(panel):
        if key.startswith('b'):
            b=panel[key]
            blocks.append((torch.tensor(b[:,0]),torch.tensor(ops[b[:,1]]),torch.tensor(b[:,2:])))
    return blocks,torch.tensor(panel['roots']),int(panel['total']),panel['labels']

def test_inputs(seed,ops,digits,size=256):
    g=np.random.default_rng([seed,7529])
    out=[]
    for n in [2,3,4,5,6,8,10]:
        # Binary inputs exhaustive. At all other arities sample uniformly for each op.
        if n==2:x=np.indices((10,10)).reshape(2,-1).T
        else:x=g.integers(0,10,(size,n))
        y=np.array([x.max(1),x.min(1),np.median(x,axis=1).astype(int),x.sum(1)%10])
        out.append((torch.tensor(ops.repeat(len(x))),torch.tensor(np.tile(digits[x],(4,1))),y))
    return out

@torch.no_grad()
def trees(net,ranks,perm,blocks,roots,n,y):
    s=torch.empty(n,dtype=torch.long)
    s[:10]=torch.tensor(perm)
    for j,op,x in blocks:
        for start in range(0,len(j),2048):
            sl=slice(start,start+2048)
            s[j[sl]]=net(op[sl],s[x[sl]],ranks).argmax(1)
    p=np.argsort(perm)[s[roots].numpy()]
    return p,(p==y)

@torch.no_grad()
def local(net,ranks,perm,grid,wide):
    values=[];truth=[];stats={}
    for op,x,y in grid:
        n=x.size(1)
        if n>5 and not wide:break
        pred=np.argsort(perm)[net(op,x,ranks).argmax(1).numpy()].reshape(y.shape)
        values.append(pred);truth.append(y)
        stats['arity'+str(n)]=float((pred==y).mean())
        if n==2:stats['sum2']=float((pred[3]==y[3]).mean())
    if wide:
        stats['wide']=sum(stats['arity'+str(i)] for i in (6,8,10))/3
    return stats,np.concatenate(values,axis=1)

def ambiguity(panel):
    """Evaluation only. All 1,000 functions from symbolic/control.py, in canonical coordinates.
    Only three arity-2 MIN cells can vary. The endpoint rule is exact at larger arities.
    A fixed table is used at every node of a tree, including both edited branches.
    """
    vals=np.indices((10,10,10)).reshape(3,1000)
    a,b=np.indices((10,10))
    m=np.broadcast_to(np.minimum(a,b),(1000,10,10)).copy()
    for (i,j),v in zip(((2,8),(3,4),(3,7)),vals):
        m[:,i,j]=m[:,j,i]=v
    v=np.empty((int(panel['total']),1000),dtype='u1')
    v[:10]=np.arange(10)[:,None]
    w=np.arange(1000)
    for key in sorted(k for k in panel if k.startswith('b')):
        for op in range(4):
            block=panel[key];keep=block[block[:,1]==op]
            if not len(keep):continue
            x=v[keep[:,2:]]
            if op==0:y=x.max(1)
            if op==1:
                y=m[w,x[:,0],x[:,1]] if x.shape[1]==2 else x.min(1)
            if op==2:
                z=np.sort(x,axis=1)
                y=(z[:,(x.shape[1]-1)//2]+z[:,x.shape[1]//2])//2
            if op==3:y=x.sum(1)%10
            v[keep[:,0]]=y
    outcomes=v[panel['roots']]
    assert np.array_equal(outcomes[:,:,233],panel['labels'])
    return (outcomes!=panel['labels'][:,:,None]).any((1,2))
