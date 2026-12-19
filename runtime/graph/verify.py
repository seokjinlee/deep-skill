"""Use python -m graph.verify from the extracted package's runtime directory."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from . import CELLS,SCHEDULES,Router,diagnose,decode,update,RATE
from .tasks import make,require,Teacher,product,MUL,D,K,W,T,H,infer,digest

def check_streams(streams,info,warm):
    """Re-derive the controller inputs from the learner-visible rows only."""
    pre=streams['hidden','inferred'][:warm].reshape(-1,18)
    require(info['warm']==digest(pre),'wrong discovery data')
    found,offers=infer(pre)
    for v in ('hidden','guided'):
        require(info['curricula'][v]['offers']==offers,'wrong candidates')
        require(info['curricula'][v]['pools']['inferred']==[a.tolist() for a in found],
                'wrong recovered support')
    for s in SCHEDULES:
        ref=streams['hidden',s]
        require(np.array_equal(ref[:warm].reshape(-1,18),pre),'changed warm-up dose')
        require(np.array_equal(ref,streams['guided',s]),'guided training stream mismatch')
        require(info['streams']['hidden_'+s]==info['streams']['guided_'+s],'trace mismatch')
    return offers

def check(seed=6059):
    """Test held-out parity and depth, forward passes and per-model optimization."""
    t,streams,info,panels=make(seed,True)
    check_streams(streams,info,2)
    for row in np.concatenate([streams[CELLS[0]].reshape(-1,18),panels['test']]):
        u=row[0];trace=[]
        while True:
            d=u//W
            trace.append(t.maps[u,row[1+d]])
            if d==0:break
            b=(row[9+d]>>t.pos[d])&1
            u=t.parents[u,b]
        answer=0
        for symbol in reversed(trace):answer=MUL[answer,symbol]
        require(answer==row[-1],'serial generator disagrees')
    # Exhaustively check the two families of paths. The root has no branch.
    bits=np.array([(0,*v) for v in product((0,1),repeat=7)])
    paths=t.paths(np.full(len(bits),T),bits)
    require(len(set(map(tuple,paths)))==128,'paths not distinct')
    def edges(mask):return set(zip(paths[mask,1:].ravel(),bits[mask,1:].ravel()))
    parity=bits.sum(1)%2
    require(edges(parity==0)==edges(parity==1),'parity loses a local edge')
    # Fabricate an exact solver to verify route orientation, test labels and
    # patch directions. These weights do not enter either training or scoring.
    exact=Router(seed,[(v,'inferred') for v in ('known','hidden','guided')],t.pos)
    exact.restrict([('known','inferred'),('hidden','inferred'),('guided','inferred')],
                   info['curricula']['hidden']['offers'])
    with torch.no_grad():
        for p in exact.parameters():p.fill_(-100.)
        for x in range(K):
            for u in range(W):exact.root[:,x,u,t.maps[u,x]]=100.
        for d in range(1,D):
            exact.choice[:,d-1,t.pos[d]]=100.
            for j in range(W):
                u=d*W+j
                for b in range(2):
                    exact.routes[:,d-1,b,j,t.parents[u,b]%W]=100.
                for x in range(K):
                    exact.laws[:,d-1,x,j,range(K),MUL[:,t.maps[u,x]]]=100.
        evidence=diagnose(t,panels,exact,'cpu')
        for pred,true in [('test','test_y'),('off','off_y'),('path','donor_y'),
                          ('foil','test_y'),('edges','edge_y'),('cycle','cycle_y')]:
            require((evidence[pred]==evidence[true]).all(),pred+' positive control failed')
    require(Teacher(6052).draw==1,'graph rejection regression')
    keys=[CELLS[0],CELLS[-2],CELLS[6]]
    batch=Router(seed,keys,t.pos)
    single=[Router(seed,[k],t.pos) for k in keys]
    opt=torch.optim.AdamW(batch.parameters(),lr=RATE,weight_decay=.01,foreach=False)
    opts=[torch.optim.AdamW(m.parameters(),lr=RATE,weight_decay=.01,foreach=False) for m in single]
    with torch.no_grad():
        for m in [batch]+single:m.root.mul_(20);m.laws.mul_(20)
        # An intentionally ambiguous offer must preserve both candidate weights.
        # Empty and full offers retain every position. No truth values enter here.
        fake=[[0,2],[],[3],list(range(H)),[1,3],[0],[0,1,3]]
        probe=Router(seed,keys,(t.pos+1)%H)
        require(torch.equal(probe.cue()[1:],batch.cue()[1:]),'cue truth exposed')
        require(torch.all(probe.cue()[1:]==1/H),'initial cue distribution')
        probe.choice[1,:,2].fill_(.5)
        before=probe.cue().clone()
        probe.restrict(keys,fake)
        changed=probe.cue()
        torch.testing.assert_close(before[[0,2]],changed[[0,2]])
        for d,positions in enumerate(fake):
            p=before[1,d].clone()
            if positions:p[[j for j in range(H) if j not in positions]]=0.
            torch.testing.assert_close(changed[1,d],p/p.sum())
    seen_clipped=False
    for j,rows in enumerate(np.stack([streams[k] for k in keys],1)):
        data=torch.tensor(rows)
        if j==0:
            # Force only the first cell to receive a high-norm gradient.
            data[0,:,0]=0;data[0,:,1]=0
            data[0,:,-1]=batch.root[0,0,0].detach().argmin()
        with torch.no_grad():
            out,_=batch(data)
            torch.testing.assert_close(out.sum(-1),torch.ones_like(out[...,0]))
        norms=update(batch,opt,data)
        seen_clipped=seen_clipped or bool((norms>1.).any())
        for i,(m,adam) in enumerate(zip(single,opts)):
            adam.zero_grad(set_to_none=True)
            p,_=m(data[i:i+1])
            loss=-p[0,torch.arange(len(p[0])),data[i,:,-1]].clamp_min(1.e-30).log().mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            adam.step()
            for b,s in zip(batch.parameters(),m.parameters()):
                torch.testing.assert_close(b[i],s[0],atol=2e-4,rtol=1e-4)
        if j==1:
            batch.restrict(keys,fake)
            for k,m in zip(keys,single):m.restrict([k],fake)
    require(seen_clipped,'clipping not exercised')
    print('Graph checks passed. Gradient clipping exercised:',seen_clipped)

def verify(directory,seed,smoke=False,device='cpu'):
    """Reconstruct all non-history metrics from the saved weights and generator."""
    t,streams,info,panels=make(seed,smoke)
    with np.load(Path(directory)/'graph.npz',allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    require(list(a['cells'])==['_'.join(z) for z in CELLS],'unexpected cells')
    m=Router(seed,CELLS,t.pos).to(device)
    warm=2 if smoke else 96
    require(int(a['warm_step'])==warm,'wrong restriction time')
    offers=check_streams(streams,info,warm)
    m.restrict(CELLS,offers)
    require(np.array_equal(m.allowed.cpu().numpy(),a['allowed']),'wrong cue mask')
    require((a['cue_p'][~a['allowed']]==0).all(),'eliminated cue retained')
    for s in SCHEDULES:
        i,j=[CELLS.index((v,s)) for v in ('hidden','guided')]
        np.testing.assert_allclose(a['norms'][i,:warm],a['norms'][j,:warm],rtol=1e-5,atol=1e-6)
        for key,value in m.named_parameters():
            snap=a['warm_'+key]
            require(snap.shape==tuple(value.shape),'wrong warm-up shape')
            np.testing.assert_allclose(snap[i],snap[j],rtol=1e-5,atol=1e-6)
    with torch.no_grad():
        for k,v in m.named_parameters():v.copy_(torch.from_numpy(a['weight_'+k]).to(device))
    b=diagnose(t,panels,m,device)
    for field in ('test_p','test_truep','cue_p'):
        np.testing.assert_allclose(b[field],a[field],rtol=1e-4,atol=1e-5)
    for field in ('test_y','off_y','seen_y','donor_y','cycle_y','edge_y','edges','cue_y'):
        require(np.array_equal(b[field],a[field]),'changed '+field)
    require(np.array_equal(a['test_p'].argmax(2),a['test']),'incorrect test argmax')
    require(np.array_equal(np.take_along_axis(a['test_p'],a['test_y'][None,:,None],axis=2)[:,:,0],a['test_truep']),'incorrect test likelihood')
    require(a['norms'].shape==(len(CELLS),9 if smoke else 960),'wrong step count')
    expect=[0,9] if smoke else sorted({0,96,*range(40,961,40)})
    require(a['steps'].tolist()==expect and a['dev_curve'].shape==(len(CELLS),len(expect)),'wrong monitors')
    for z in a.values():
        if np.issubdtype(z.dtype,np.number):require(np.isfinite(z).all(),'nonfinite outputs')
    # Exact ties and near ties may change argmax after device conversion.
    for field in ('test','seen','off','path','foil','cycle','random'):
        count=int((b[field]!=a[field]).sum())
        if count:print('Review cross-device argmax differences',field,count)
    rows=decode(t,info,a,CELLS)
    print(json.dumps(rows,indent=1,allow_nan=False))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path);p.add_argument('--seed',type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cpu')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.folder:
        if args.seed is None:p.error('Use --seed with --folder')
        verify(args.folder,args.seed,args.smoke,args.device)
    else:check()
