"""Matched GPU jobs with atomic units, periodic snapshots and checked resume."""
import argparse,importlib,json,math,os,platform,shutil,sys,tempfile,time,traceback,zipfile
import multiprocessing as mp
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import report as rp

def dump(obj):
    return (json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
def atomic(path,b):
    f=path.with_suffix('.temp')
    f.write_bytes(b);os.replace(f,path)
def jobs(mode,w,workers):
    """Balance by seed index within each panel. Spread panels across the run."""
    z=[]
    for p,ids in rp.PLAN['modes'][mode].items():
        off=1 if mode=='smoke' and p=='graph' else 0
        for j,s in enumerate(ids):
            if (j+off)%workers==w:z.append(((j+.5)/len(ids),p,s))
    return [(p,s) for _,p,s in sorted(z)]
def worker(w,workers,args,mode,ident,deadline,stopping):
    import torch,numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cpu' if args.cpu else 'cuda:'+str(w))
    if not args.cpu:torch.cuda.set_device(device)
    env=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
             cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=None if args.cpu else torch.cuda.get_device_name(w),
             deterministic='warn_only',tf32=False,worker=w,workers=workers)
    print('Worker',w,env,flush=True)
    timing={}
    for p,s in jobs(mode,w,workers):
        key=f'{p}-{s}';path=args.out/'units'/key
        if path.exists():continue
        needed=max(8,1.3*timing.get(p,0))
        if stopping.is_set() or time.monotonic()+needed>deadline:break
        start=time.monotonic()
        print('Start',w,key,flush=True)
        if not args.cpu:
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        temp=Path(tempfile.mkdtemp(prefix=key+'-',dir=args.out/'work'))
        try:
            panel=importlib.import_module(p)
            obj=panel.run(s,device,temp,rp.ROOT/'data.zip',smoke=(mode=='smoke'))
            if not args.cpu:torch.cuda.synchronize()
            files={f.name:rp.sha(f.read_bytes()) for f in temp.iterdir()}
            sec=time.monotonic()-start
            obj.update(mode=mode,panel=p,study_id=ident,seed=s,seconds=sec,files=files,env=env,device=str(device),
                       peak_mib=0 if args.cpu else torch.cuda.max_memory_allocated()/2**20)
            raw=dump(obj);rp.record(json.loads(raw),mode,key,ident)
            (temp/'record.json').write_bytes(raw)
            os.rename(temp,path)
            timing[p]=max(timing.get(p,0),sec)
            print('Done',w,key,round(sec,2),'s',flush=True)
        except BaseException:
            stopping.set()
            atomic(args.out/f'failure{w}.txt',traceback.format_exc().encode())
            raise
        finally:
            if temp.exists():shutil.rmtree(temp)
def snapshot(root,mode,ident,started,workers,phase,errors):
    recs={};index={}
    for k in rp.expected(mode):
        d=root/'units'/k
        if not d.exists():continue
        raw=(d/'record.json').read_bytes()
        recs[k]=rp.record(json.loads(raw),mode,k,ident)
        index[k]=rp.sha(raw)
    done=len(recs)==len(rp.expected(mode))
    status=dict(mode=mode,study_id=ident,completed=index,complete=done,phase=phase,errors=errors,
                workers=workers,seconds=time.monotonic()-started,
                missing=sorted(set(rp.expected(mode))-set(recs)))
    if phase=='closed':status['phase']='failed' if errors else 'complete' if done else 'partial'
    data=rp.analyze(recs,mode)
    tmp=root.parent/'results.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
        z.writestr('index.json',dump(status))
        for k,b in data.items():z.writestr(k,b)
        for key,r in sorted(recs.items()):
            for k in ['record.json',*r['files']]:
                name='units/'+key+'/'+k;z.write(root/name,name)
    os.replace(tmp,root.parent/'results.zip')
    atomic(root.parent/'status.json',dump(status))
    print('Saved',len(index),'/',len(rp.expected(mode)),status['phase'],flush=True)
    return status
def run(args):
    started=time.monotonic();deadline=started+60*args.minutes-min(40,6*args.minutes)
    rp.check(__debug__,'Do not disable assertions')
    rp.check(not args.cpu or args.mode=='smoke','CPU is only for smoke')
    rp.check(1<=args.minutes<=700,'Out of budget range')
    ident=rp.version();args.out=args.out.resolve();root=args.out
    for k in ['results.zip','status.json','results.tmp']:rp.check(not (root.parent/k).exists(),'Use a fresh destination')
    root.mkdir(exist_ok=False,parents=True);(root/'units').mkdir();(root/'work').mkdir()
    errors=[];n=0
    try:
        if args.resume:rp.read_zip(args.resume,args.mode,root)
        import torch
        n=args.workers if args.cpu else min(torch.cuda.device_count(),args.workers)
        rp.check(n>0,'CUDA is mandatory. Check the assigned accelerator')
        if n!=args.workers:print('Actual concurrent GPUs',n,'requested',args.workers,flush=True)
        ctx=mp.get_context('spawn');stop=ctx.Event()
        procs=[ctx.Process(target=worker,args=(j,n,args,args.mode,ident,deadline,stop)) for j in range(n)]
        for proc in procs:proc.start()
        last=-1;previous=0
        while any(p.is_alive() for p in procs):
            if any(p.exitcode not in (None,0) for p in procs):stop.set()
            if time.monotonic()>deadline:
                stop.set()
                if time.monotonic()>deadline+180:
                    for p in procs:
                        if p.is_alive():p.terminate()
            count=sum(1 for _ in (root/'units').iterdir())
            if count!=last and (time.monotonic()-previous>60 or count-last>=6):
                snapshot(root,args.mode,ident,started,n,'running',errors);last=count;previous=time.monotonic()
            time.sleep(.5)
        for i,p in enumerate(procs):
            p.join()
            if p.exitcode:errors.append('Worker %d exited %d'%(i,p.exitcode))
    except Exception:
        errors.append(traceback.format_exc())
        traceback.print_exc()
    status=snapshot(root,args.mode,ident,started,n,'closed',errors)
    checked=rp.read_zip(root.parent/'results.zip',args.mode)
    print(rp.analyze(checked,args.mode)['REPORT.md'].decode().replace('→','->'),flush=True)
    # Retain just the checked archive and launcher receipts, plus any failure logs.
    shutil.rmtree(root/'units');shutil.rmtree(root/'work')
    if errors:return 2
    return 0 if status['complete'] else 3
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--mode',choices=list(rp.PLAN['modes']),required=True)
    q.add_argument('--workers',type=int,choices=[1,2],default=1)
    q.add_argument('--minutes',type=int,default=10)
    q.add_argument('--out',type=Path,required=True)
    q.add_argument('--resume',type=Path)
    q.add_argument('--cpu',action='store_true')
    sys.exit(run(q.parse_args()))
