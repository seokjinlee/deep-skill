"""Rooted, hidden multi-parent skill graph. Public entry point run()."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .tasks import make, require, D,W,K,H,T,BITS

VARIANTS=('known','hidden','guided')
SCHEDULES=('inferred','permuted','inferred_ordered','permuted_ordered','oracle','remote')
CELLS=[(v,s) for v in VARIANTS for s in SCHEDULES]
METRICS=['accuracy','nll','mean_nll','seen','root_accuracy','patch_gap','parent','cue','selector','precision','recall','support','random_cue','off_target']
RATE=.06

class Router(nn.Module):
    """Leading axis indexes independent cells. No softmax, loss mean or clipping crosses cells."""
    def __init__(self,seed,cells,pos):
        super().__init__()
        n=len(cells)
        g=torch.Generator(device='cpu').manual_seed(seed*113+7)
        def param(a):return nn.Parameter(a.unsqueeze(0).expand(n,*a.shape).clone())
        self.routes=param(.1*torch.randn(D-1,2,W,W,generator=g))
        self.root=param(.15*torch.randn(K,W,K,generator=g)+.7*torch.eye(K)[0])
        self.laws=param(.15*torch.randn(D-1,K,W,K,K,generator=g)+.7*torch.eye(K))
        self.choice=param(torch.zeros(D-1,H))
        # Empty rows for hidden cells. Only explicit variants receive a position.
        fixed=np.zeros((n,D-1,H),np.float32)
        for j,(variant,_) in enumerate(cells):
            if variant=='known':fixed[j,np.arange(D-1),pos[1:]]=1
        self.register_buffer('fixed',torch.from_numpy(fixed))
        self.register_buffer('free',torch.from_numpy((fixed.sum(-1,keepdims=True)==0).astype(np.float32)))
        self.register_buffer('allowed',torch.ones(n,D-1,H,dtype=torch.bool))
        self.register_buffer('bits',torch.from_numpy(BITS).float())
        self.register_buffer('symbols',torch.eye(K))
        self.register_buffer('target',torch.eye(T+1))
    def restrict(self,cells,offers):
        """Mask guided logits using the hidden controller's warm-up candidates only."""
        require(len(offers)==D-1,'wrong cue depth')
        mask=np.ones((len(cells),D-1,H),dtype=bool)
        for d,positions in enumerate(offers):
            require(set(positions)<=set(range(H)),'invalid cue position')
            # An uninformative or empty offer leaves all four logits available.
            if positions:
                for i,(v,_) in enumerate(cells):
                    if v=='guided':mask[i,d]=np.isin(np.arange(H),positions)
        self.allowed.copy_(torch.as_tensor(mask,device=self.allowed.device))
    def cue(self):
        return self.fixed+self.free*self.choice.masked_fill(~self.allowed,-torch.inf).softmax(-1)
    def forward(self,rows,patch=None):
        n,m=rows.shape[:2]
        bits=self.bits[rows[:,:,10:17]]
        q=(bits*self.cue()[:,None]).sum(-1)
        p=self.routes.softmax(-1)
        # Convert table indexing to a batched matrix multiply. All selectors are constants.
        x=self.symbols[rows[:,:,1:9]].transpose(1,2)
        h=(x[:,0]@self.root.softmax(-1).flatten(2)).reshape(n,m,W,K)
        a=(x[:,1:]@self.laws.softmax(-1).flatten(3)).reshape(n,D-1,m,W,K,K)
        if patch is not None:
            which,donors=patch
            h=torch.where(which,donors,h)
        states=[h]
        for j in range(D-1):
            left=p[:,j,0,None]@h
            right=p[:,j,1,None]@h
            z=torch.lerp(left,right,q[:,:,j,None,None])
            h=(z.unsqueeze(-2)@a[:,j]).squeeze(-2)
            states.append(h)
        bank=torch.cat(states,2)
        out=(self.target[rows[:,:,0]].unsqueeze(-2)@bank).squeeze(-2)
        return out,states[0]

def losses(net,z):
    p,_=net(z)
    return -p.gather(2,z[:,:,-1:]).clamp_min(1.e-30).log().mean((1,2))

def update(net,opt,rows):
    opt.zero_grad(set_to_none=True)
    losses(net,rows).sum().backward()
    grad=[w.grad for w in net.parameters()]
    norm=torch.stack([g.flatten(1).square().sum(1) for g in grad]).sum(0).sqrt()
    coef=(norm+1e-6).reciprocal().clamp_max(1.)
    for g in grad:g.mul_(coef.view(-1,*([1]*(g.ndim-1))))
    opt.step()
    return norm.detach()

def tensor(rows,n,device):
    return torch.as_tensor(rows,dtype=torch.long,device=device).unsqueeze(0).expand(n,-1,-1)

@torch.no_grad()
def predict(net,rows,device):
    probs=[]
    for chunk in np.array_split(rows,(len(rows)+127)//128):
        p,_=net(tensor(chunk,len(net.root),device))
        probs.append(p)
    p=torch.cat(probs,dim=1).cpu().numpy()
    require(np.isfinite(p).all() and np.allclose(p.sum(2),1,atol=2e-5),'invalid predictive distribution')
    return p

@torch.no_grad()
def diagnose(t,panels,net,device):
    n=len(net.root)
    out={}
    for field in ['test','seen','off']:
        data=panels[field]
        p=predict(net,data,device)
        out[field]=p.argmax(2)
        out[field+'_y']=data[:,-1]
        if field=='test':
            out['test_p']=p
            out['test_truep']=np.take_along_axis(p,data[None,:,-1:],axis=2).squeeze(2)
    test=panels['test']
    random=test.copy()
    # Intervene only at active cue positions. Keep symbols, other bits and labels fixed.
    random[:,10:17]^=t.rng(88).integers(2,size=(len(random),7))<<t.pos[None,1:]
    out['random']=predict(net,random,device).argmax(2)
    z=test[:128]
    donor=z.copy()
    donor[:,1]=(donor[:,1]+1)%K
    t.relabel(donor)
    require((donor[:,-1]!=z[:,-1]).all(),'ineffective donor')
    out['donor_y']=donor[:,-1]
    src=t.paths(z[:,0],t.active(z[:,9:17]))[:,0]
    foil=t.anc[0][(np.searchsorted(t.anc[0],src)+1)%len(t.anc[0])]
    require((src!=foil).all(),'foil must be disjoint from active root')
    _,donor_h=net(tensor(donor,n,device))
    for key,index in [('path',src),('foil',foil)]:
        mask=torch.as_tensor(index[:,None]==np.arange(W)[None,:],device=device)[None,:,:,None]
        pred,_=net(tensor(z,n,device),(mask,donor_h))
        out[key]=pred.argmax(2).cpu().numpy()
    all_x=np.repeat(z,K,axis=0)
    all_x[:,1]=np.tile(np.arange(K),len(z))
    t.relabel(all_x)
    out['cycle_y']=all_x[:,-1].reshape(-1,K)
    require((np.sort(out['cycle_y'],axis=1)==np.arange(K)).all(),'root input not preserved')
    out['cycle']=predict(net,all_x,device).argmax(2).reshape(n,-1,K)
    route=net.routes.argmax(-1).cpu().numpy()
    out['edges']=np.concatenate([route[:,j][:,:,t.anc[j+1]%W].transpose(0,2,1) for j in range(7)],axis=1)
    out['edge_y']=t.parents[np.concatenate(t.anc[1:])]%W
    out['cue_p']=net.cue().cpu().numpy()
    out['cue_y']=t.pos[1:]
    return out

def fit(t,streams,details,panels,cells,device,smoke=False):
    n=len(cells)
    model=Router(t.seed,cells,t.pos).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=.01,foreach=False)
    data=np.stack([streams[k] for k in cells],axis=1)
    times=[];curve=[];norms=[]
    warm=2 if smoke else 96
    snapshots={}
    dev=tensor(panels['dev'],n,device)
    def monitor(i):
        with torch.no_grad():
            curve.append(losses(model,dev))
            times.append(i)
    monitor(0)
    # Bound accelerator memory by transferring training tensors in short slices.
    for start in range(0,len(data),64):
        batch=torch.as_tensor(data[start:start+64],device=device,dtype=torch.long)
        for j,z in enumerate(batch.unbind(0),start+1):
            norms.append(update(model,opt,z))
            if j%40==0 or j in (96,len(data)):monitor(j)
            if j==warm:
                require(bool(model.allowed.all()),'premature cue restriction')
                for key,value in model.named_parameters():
                    snapshots['warm_'+key]=value.detach().cpu().numpy().copy()
                for i,(v,s) in enumerate(cells):
                    if v=='guided' and ('hidden',s) in cells:
                        u=cells.index(('hidden',s))
                        require(streams[v,s] is streams['hidden',s],'guided exposure changed')
                        for a in snapshots.values():
                            np.testing.assert_allclose(a[i],a[u],rtol=1e-5,atol=1e-6)
                model.restrict(cells,details['curricula']['hidden']['offers'])
    out=diagnose(t,panels,model,device)
    out.update(snapshots,warm_step=np.array(warm),allowed=model.allowed.cpu().numpy())
    out['steps']=np.array(times)
    out['dev_curve']=torch.stack(curve,dim=1).cpu().numpy()
    out['norms']=torch.stack(norms,dim=1).cpu().numpy()
    for key,value in model.named_parameters():out['weight_'+key]=value.detach().cpu().numpy()
    out['cells']=np.array(['_'.join(k) for k in cells])
    for a in out.values():
        if np.issubdtype(a.dtype,np.number):require(np.isfinite(a).all(),'nonfinite graph output')
    return out

def decode(t,details,values,cells):
    rows=[]
    ancestors=set(np.concatenate(t.anc[:-1]))
    for i,(v,s) in enumerate(cells):
        c=details['curricula'][v]
        groups=c['pools'][s.removesuffix('_ordered')]
        g=set(sum(groups,[]))
        def acc(pred,gold):
            return float(np.mean(values[pred][i]==values[gold]))
        trend=values['dev_curve'][i].astype(float)
        times=values['steps']
        mean=float(np.dot(np.diff(times),trend[1:]+trend[:-1])/(2*times[-1]))
        row=dict(variant=v,schedule=s,accuracy=acc('test','test_y'),
                 nll=float(-np.log(np.maximum(1.e-30,values['test_truep'][i]).astype(float)).mean()),
                 mean_nll=mean,seen=acc('seen','seen_y'),
                 root_accuracy=float((values['cycle'][i]==values['cycle_y']).all(1).mean()),
                 patch_gap=acc('path','donor_y')-acc('foil','donor_y'),
                 parent=acc('edges','edge_y'),
                 cue=float((values['cue_p'][i].argmax(1)==t.pos[1:]).mean()),
                 selector=float(np.mean([len(z)==1 for z in c['offers']])),
                 precision=len(g&ancestors)/len(g),recall=len(g&ancestors)/len(ancestors),
                 support=len(g)/84,random_cue=acc('random','test_y'),off_target=acc('off','off_y'))
        rows.append(row)
    return rows

def run(seed,device,directory,archive,smoke=False):
    """The synthetic panel needs no external data or access to other panels."""
    t,streams,info,panels=make(seed,smoke)
    out=fit(t,streams,info,panels,CELLS,device,smoke)
    rows=decode(t,info,out,CELLS)
    info.update(teacher_seed=int(seed),init_seed=int(seed*113+7),rate=RATE,steps=len(streams[CELLS[0]]),batch=streams[CELLS[0]].shape[1],restriction_after_step=int(out['warm_step']))
    dest=Path(directory)/'graph.npz'
    np.savez_compressed(dest,**out)
    with np.load(dest,allow_pickle=False) as saved:
        require(all(np.array_equal(saved[k],v) for k,v in out.items()),'artifact mismatch')
    return dict(rows=rows,diagnostics=info)
