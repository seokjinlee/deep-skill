"""Independent paired ListOps fits. Training sees flat inputs and output labels only."""
import copy,hashlib,json
from pathlib import Path
import numpy as np
import torch
from .nets import make
from .data import stream,schedule,replay,evidence,hashes,unpack
from .evaluate import generate,pack,test_inputs,trees,local,ambiguity

VARIANTS=('compact_infer','compact_known','legacy_infer','legacy_known','tree',
          'compact_scrambled','gru','delta2','compact_slow_infer','compact_slow_known','compact_defer_infer')
SCHEDULES=('early','mixed','late')
CELLS=[(v,s) for v in VARIANTS for s in SCHEDULES if (s!='late' or v not in ('compact_scrambled','gru','delta2')) and (s!='early' or v!='compact_defer_infer')]
SCORES=['triple','d5','d8','d12','original','flip','foil','binary','sm2','flat','triples663','test','strict245','ambiguous_share','invariant_errors','ambiguous_errors']
METRICS=['params','rate']+SCORES+['replay_'+k for k in SCORES]
def sha(a):return hashlib.sha256(a).hexdigest()
def parameters(m):
    return sha(b''.join(p.detach().cpu().numpy().tobytes() for p in m.parameters()))

def panels(archive,seed,op,dig,smoke):
    fresh=generate(seed,4 if smoke else 128)
    ref=unpack(archive,'panel') if not smoke else fresh
    if not smoke:
        assert ref['labels'].shape==(10000,3) and (ref['edit_depth']>4).sum()==663
        m=ref['edit_depth']>4
        strict=m&(ref['same_substitution']==1)&(ref['foil_parent_changed']==1)
        assert strict.sum()==245
    else:m=strict=np.ones(len(ref['labels']),dtype=bool)
    grid=test_inputs(seed,op,dig,32 if smoke else 256)
    return pack(fresh,op),pack(ref,op),m,strict,grid,ambiguity(fresh)

@torch.no_grad()
def measure(net,ranks,digits,pan,wide):
    # Evaluate a detached copy with one deterministic CPU decoder on all devices.
    m=copy.deepcopy(net).cpu().eval();ranks=ranks.cpu()
    fresh,ref,mask,strict,grid,dispute=pan
    a,correct=trees(m,ranks,digits,*fresh)
    b,ok=trees(m,ranks,digits,*ref)
    ss,c=local(m,ranks,digits,grid,wide)
    triple=correct.all(1).reshape(3,-1)
    r=dict(triple=triple.mean(),d5=triple[0].mean(),d8=triple[1].mean(),d12=triple[2].mean(),
           original=correct[:,0].mean(),flip=correct[:,1].mean(),foil=correct[:,2].mean(),
           binary=ss['arity2'],sm2=ss['sum2'],flat=np.mean([ss['arity'+str(k)] for k in (2,3,4,5)]),
           triples663=ok[mask].all(1).mean(),test=ok[:,0].mean(),strict245=ok[strict].all(1).mean())
    miss=~triple.reshape(-1)
    r.update(ambiguous_share=dispute.mean(),invariant_errors=(miss&~dispute).mean(),ambiguous_errors=(miss&dispute).mean())
    if wide:r['wide']=ss['wide']
    metrics={k:float(v) for k,v in r.items()}
    arrays={'deep':a.astype('u1'),'reference':b.astype('u1'),'local':c.astype('u1'),'ranks':ranks.numpy()}
    for k,v in m.state_dict().items():
        z=v.detach().numpy()
        assert np.isfinite(z).all()
        arrays['p_'+k]=z
    return metrics,arrays

def run(seed,device,directory,archive,smoke=False):
    d,perm,ops=stream(archive,seed)
    tail=replay(d,seed,smoke)
    pan=panels(archive,seed,ops,perm,smoke)
    init={};paths={};output=[];traces={}
    encoded_order=torch.tensor(np.argsort(perm),device=device)
    unknown=torch.arange(10,device=device)
    init_law=None
    extras={'ambiguous':pan[5],'deep_y':pan[0][-1].astype('u1'),'reference_y':pan[1][-1].astype('u1'),
            'local_y':np.concatenate([z[2] for z in pan[4]],axis=1).astype('u1')}
    for s in SCHEDULES:
        batches,cut=schedule(d,seed,s,smoke)
        first=len(batches);n=first+len(tail)
        h=hashes(batches,cut);e,sol=evidence(batches+tail)
        if not smoke:assert first==293 and e and e<=first and cut==73
        true_order=np.argsort(perm)
        if sol is not None:
            assert np.array_equal(sol[1],true_order) or np.array_equal(sol[1],9-true_order)
        ids=np.concatenate([b[:,0] for b in batches])
        if not smoke:assert len(ids)==len(set(ids.tolist()))==18609
        paths[s]=dict(**h,at=e,source=int(sol[0]) if sol else None,cut=cut,first=first,
                      rank=sol[1].tolist() if sol else None)
        extras[s+'_ids']=np.concatenate([b[:,0] for b in batches+tail]).astype('<i4')
        extras[s+'_sizes']=np.array([len(b) for b in batches+tail],dtype='i4')
        ready=torch.tensor(sol[1],device=device) if sol else unknown
        data=[torch.tensor(b,device=device) for b in batches+tail]
        for v,pol in CELLS:
            if pol!=s:continue
            net=make(v,seed)
            if v.startswith(('legacy','compact')):
                z=net.law().detach()
                if init_law is None:init_law=z
                torch.testing.assert_close(z,init_law,atol=1e-7,rtol=1e-6)
            digest=parameters(net)
            assert init.setdefault(v,digest)==digest
            net=net.to(device)
            rate=.006 if v in ('gru','delta2') else (.04 if 'slow' in v else .08)
            opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.001,foreach=False)
            ranks=unknown if v.endswith(('infer','scrambled')) else encoded_order
            key=v+'-'+s
            row={'variant':v,'schedule':s,'params':sum(p.numel() for p in net.parameters()),'rate':rate}
            losses=[];values={}
            for idx,b in enumerate(data,1):
                # 'ready' is an offline cache of the first unique solution to the *observed prefix*.
                if idx==e and v.endswith('infer'):ranks=ready
                # Defer routes all pre-discovery operands through the symmetric fold.
                defer=v=='compact_defer_infer' and (e is None or idx<e)
                p=net(b[:,2],b[:,3:],None if defer else ranks)
                loss=-p.gather(1,b[:,1:2]).clamp_min(1e-24).log().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False)
                losses.append(torch.stack((loss.detach(),norm.detach())))
                opt.step()
                if idx in (first,n):
                    prefix='' if idx==first else 'replay_'
                    score,arr=measure(net,ranks,perm,pan,not v.startswith('legacy'))
                    row.update({prefix+k:x for k,x in score.items()})
                    values.update({prefix+k:x for k,x in arr.items()})
            hist=torch.stack(losses).cpu().numpy()
            assert np.isfinite(hist).all()
            values['loss_norm']=hist
            np.savez_compressed(directory/(key+'.npz'),**values)
            output.append(row)
    for k in ['tail','multiset','larger','binary']:assert len({h[k] for h in paths.values()})==1
    if not smoke:assert len({h['trace'] for h in paths.values()})==3
    np.savez_compressed(directory/'inputs.npz',**extras)
    return dict(rows=output,diagnostics=dict(digit_perm=perm.tolist(),op_perm=ops.tolist(),initializations=init,schedules=paths,
                real_test=not smoke,per_depth=4 if smoke else 128,replay=len(tail)))
