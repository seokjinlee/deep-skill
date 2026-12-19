"""Standard library scientific verifier. No imports of model code or unpickling."""
import argparse,collections,csv,hashlib,io,json,math,statistics as st,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'plan.json').read_bytes())
def check(ok,why):
    if not ok:raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def version():
    m=(ROOT/'MANIFEST.json').read_bytes()
    for k,d in json.loads(m)['files'].items():check(sha((ROOT/k).read_bytes())==d,'Runtime changed '+k)
    return sha(m)
def expected(mode):
    return {f'{p}-{s}':(p,s) for p,ids in PLAN['modes'][mode].items() for s in ids}
def artifacts(panel):
    if panel=='scan':return {'scan_rows.npz','scan_models.pt'}
    if panel=='graph':return {'graph.npz'}
    return {'inputs.npz'}|{v+'-'+s+'.npz' for v,s in PLAN['units']['lists']['cells']}
def record(r,mode,key,study_id):
    p,s=expected(mode)[key]
    check((r['panel'],r['seed'],r['mode'],r['study_id'])==(p,s,mode,study_id),'Identity '+key)
    check(r['device'].startswith('cuda:') or (mode=='smoke' and r['device']=='cpu'),'Device '+key)
    check(r['seconds']>0 and math.isfinite(r['seconds']) and r['peak_mib']>=0,'Timing')
    check(set(r['files'])==artifacts(p),'Artifacts '+key)
    cells=[tuple(c) for c in PLAN['units'][p]['cells']]
    rows=r['rows']; d=r['diagnostics']
    check(sorted((x['variant'],x['schedule']) for x in rows)==sorted(cells),'Cell mismatch '+key)
    for row in rows:
        keys=set(PLAN['units'][p]['metrics'])
        if p=='lists' and not row['variant'].startswith('legacy'):keys.update(['wide','replay_wide'])
        check(set(row)==keys|{'variant','schedule'},'Metrics '+key)
        for k in keys:
            x=row[k];check(type(x) in (int,float) and math.isfinite(x),'Non-finite '+k)
            if k in ('rate','params'):check(x>0,k)
            elif k in ('nll','mean_nll'):check(x>=-1.e-5,k)
            else:check((-1 if k=='patch_gap' else 0)<=x<=1,k)
        if p=='lists':
            for prefix in ('','replay_'):
                check(abs(sum(row[prefix+k] for k in ('triple','invariant_errors','ambiguous_errors'))-1)<1.e-9,'Error accounting')
                check(row[prefix+'ambiguous_errors']<=row[prefix+'ambiguous_share'],'Error subset')
    if mode!='smoke':
        if p=='lists':
            h=list(d['schedules'].values())
            check(d['per_depth']==128 and d['replay']==160 and d['real_test'],'Test regime')
            check(len(h)==3 and all(r['first']==293 and r['cut']==73 and 1<=r['at']<=220 for r in h),'Timing')
            for field in ('tail','multiset','larger','binary'):check(len({x[field] for x in h})==1,field)
            check(len({x['trace'] for x in h})==3,'duplicate curricula')
        if p=='graph':
            check(d['steps']==960 and d['batch']==128 and d['restriction_after_step']==96,'Graph budget')
            check(d['train_paths']==d['test_paths']==64,'Parity coverage')
            check(d['curricula']['hidden']==d['curricula']['guided'],'Different controller')
            for k,x in d['streams'].items():
                if k.startswith('hidden_'):check(d['streams'][k.replace('hidden_','guided_')]==x,'Guided stream')
                if k.endswith('_ordered'):
                    check(all(d['streams'][k[:-8]][z]==x[z] for z in ['multiset','tail']),'Order control')

        if p=='scan':check(d['steps']==64 and d['short_step']==16 and d['lookup_exact']==1,'SCAN audit')
    return r

def read_zip(path,mode,restore=None):
    """Validate every member against a fixed allowlist. Never execute saved states."""
    ident=version(); units=expected(mode); records={}
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist());check(len(names)==len(z.infolist()),'Duplicate member')
        check(sum(i.file_size for i in z.infolist())<=2**31,'Unexpectedly large archive')
        index=json.loads(z.read('index.json'))
        check((index['mode'],index['study_id'])==(mode,ident),'Study version or mode')
        allowed={'index.json','summary.csv','paired.csv','REPORT.md','contrasts.csv','fits.csv'}
        for key,digest in index['completed'].items():
            check(key in units,'Unexpected unit')
            base='units/'+key+'/'
            name=base+'record.json'; raw=z.read(name);allowed.add(name)
            check(sha(raw)==digest,'Bad record digest '+key)
            r=record(json.loads(raw),mode,key,ident);records[key]=r
            for field,d in r['files'].items():
                allowed.add(base+field)
                check(sha(z.read(base+field))==d,'Bad asset '+key+' '+field)
        check(index['complete']==(set(records)==set(units)),'Invalid completion flag')
        check(names==allowed,'Missing or unexpected archive member')
        for k,b in analyze(records,mode).items():check(z.read(k)==b,'Report disagreement '+k)
        if restore:
            for k in sorted(names):
                if k.startswith('units/'):
                    target=restore/k;target.parent.mkdir(exist_ok=True,parents=True)
                    with target.open('xb') as f:f.write(z.read(k))
    return records

def contrasts(r):
    data={(x['variant'],x['schedule']):x for x in r['rows']}
    p=r['panel']
    def f(v,s,k):return data[v,s][k]
    a={}
    if p=='lists':
        def gain(v,k='triple'):return f(v,'early',k)-f(v,'mixed',k)
        for b in ['legacy','compact','compact_slow']:
            a[b+'_timing_by_rank_access']=gain(b+'_infer')-gain(b+'_known')
            a[b+'_post_replay_interaction']=gain(b+'_infer','replay_triple')-gain(b+'_known','replay_triple')
            for c in ['_infer','_known']:
                v=b+c
                a[v+'_early_minus_mixed']=gain(v)
                a[v+'_early_minus_late']=f(v,'early','triple')-f(v,'late','triple')
                a[v+'_late_replay_gain']=f(v,'late','replay_triple')-f(v,'late','triple')
        for s in ('early','mixed','late'):
            a['compact_minus_legacy_'+s]=f('compact_infer',s,'triple')-f('legacy_infer',s,'triple')
        for s in ('mixed','late'):
            a['defer_minus_arbitrary_'+s]=f('compact_defer_infer',s,'triple')-f('compact_infer',s,'triple')
        for v in ['tree','compact_scrambled','gru','delta2']:
            a['compact_minus_'+v]=f('compact_infer','early','triple')-f(v,'early','triple')
        for k in ('invariant_errors','ambiguous_errors'):
            a['legacy_interaction_from_'+k]=gain('legacy_known',k)-gain('legacy_infer',k)
        for s,tr in r['diagnostics']['schedules'].items():
            if tr['at'] is not None:a['rank_step_'+s]=float(tr['at'])
        for name in ('legacy','compact'):
            a[name+'_early_access_check']=f(name+'_infer','early','triple')-f(name+'_known','early','triple')
            a[name+'_early_post_replay_level']=f(name+'_infer','early','replay_triple')
        a['compact_early_level']=f('compact_infer','early','triple')
        a['compact_wide_level']=f('compact_infer','early','wide')
    if p=='graph':
        for v in ['known','hidden','guided']:
            for k in ['accuracy','mean_nll','off_target','parent','patch_gap','root_accuracy']:
                for x,y in [('inferred','permuted'),('inferred_ordered','inferred'),('oracle','remote')]:
                    a[v+'_'+k+'_'+x+'_minus_'+y]=f(v,x,k)-f(v,y,k)
                a[v+'_'+k+'_identity_by_order']=f(v,'inferred_ordered',k)-f(v,'permuted_ordered',k)-f(v,'inferred',k)+f(v,'permuted',k)
        for m in ('accuracy','parent','cue','patch_gap','mean_nll','root_accuracy','off_target'):
            for op in ('inferred','permuted','inferred_ordered','oracle','remote'):
                a['guided_minus_hidden_'+op+'_'+m]=f('guided',op,m)-f('hidden',op,m)
            a['guided_by_source_'+m]=a['guided_minus_hidden_inferred_'+m]-a['guided_minus_hidden_permuted_'+m]
        a['hidden_minus_known_inferred']=f('hidden','inferred','accuracy')-f('known','inferred','accuracy')
    if p=='scan':
        for s in ['mixed','early']:
            for v in ('shared','local'):
                a['adaptive_minus_'+v+'_'+s]=f('adaptive',s,'paired')-f(v,s,'paired')
            for field in ('bare','exception'):
                entry=r['diagnostics']['probe'][s][field]
                a['adaptive_shift_to_'+field+'_'+s]=entry['paired']
                a['adaptive_max_drift_'+field+'_'+s]=entry['max_train_probability_error']
            a['backoff_minus_adaptive_'+s]=f('local',s,'backoff')-f('adaptive',s,'paired')
        for v in ['adaptive','local','shared']:
            for k in ['paired','short_paired','backoff']:
                a[v+'_'+k+'_mixed_minus_early']=f(v,'mixed',k)-f(v,'early',k)
        a['backoff_vs_adaptive_timing']=a['local_backoff_mixed_minus_early']-a['adaptive_paired_mixed_minus_early']
    return a

def table(header,rows):
    buf=io.StringIO(newline='');w=csv.writer(buf,lineterminator='\n');w.writerow(header)
    for row in rows:w.writerow([format(v,'.10g') if type(v)==float else v for v in row])
    return buf.getvalue().encode()
def analyze(records,mode):
    ready=set(records)==set(expected(mode));confirm=mode=='main' and ready
    lines=['# Skill depth | '+mode,'',f'{len(records)} / {len(expected(mode))} matched units verified.','']
    if not confirm:lines+=['**No hypothesis decision.** Only the complete main archive permits inference.','']
    obs=collections.defaultdict(list);cnt=collections.defaultdict(list);paired=[];fits=[];estimate={}
    for key,r in sorted(records.items()):
        p=r['panel'];s=r['seed']
        for row in r['rows']:
            for k,v in sorted(row.items()):
                if k in ['variant','schedule']:continue
                idx=p,row['variant'],row['schedule'],k
                obs[idx].append(v);fits.append([p,s,*idx[1:],v])
        for name,v in contrasts(r).items():
            paired.append([p,s,name,v]);cnt[p,name].append(v)
    # Two-sided 95% Student t critical values for df 15, 23, 31.
    def stats(x):
        n=len(x);m=st.mean(x);sd=st.stdev(x) if n>=2 else ''
        if confirm:
            h={16:2.131449546,24:2.06865761,32:2.039513446}[n]*sd/math.sqrt(n)
            return n,m,sd,m-h,m+h
        return n,m,sd,'',''
    for k,x in cnt.items():estimate[k]=stats(x)
    if ready and mode=='calibrate':
        worst={p:max(r['seconds'] for r in records.values() if r['panel']==p) for p in PLAN['units']}
        lines+=['## Feasibility','', 'Slowest seconds per matched unit by panel','']
        lines.extend(f'- {p} {v:.2f} s' for p,v in worst.items())
        lines+=['','Recommended study minutes with a 50% margin plus five minutes for startup and packaging','']
        for workers in (1,2):
            minutes=math.ceil(5+1.5*sum(worst[p]*math.ceil(len(ids)/workers) for p,ids in PLAN['modes']['main'].items())/60)
            lines.append(f'- {workers} worker(s) {minutes} minutes')
        lines+=['','Use measured concurrency only. Check actual devices, remaining quota, metering, session limits and launcher overhead.','']
    if confirm:
        cfg=PLAN['analysis']
        lines+=['## Locked decisions','','The two interactions use separate paired 97.5% intervals with a Bonferroni family budget of 5%.','']
        for panel,key in cfg['primaries'].items():
            n,m,sd,_,_=estimate[panel,key]
            half=cfg['critical'][str(n)]*sd/math.sqrt(n)
            lo,hi=m-half,m+half
            direction='positive' if lo>0 else ('opposite' if hi<0 else 'unresolved')
            lines+=[f'- {panel} · {key} {100*m:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}] pp. Direction is **{direction}**.']
        lines+=['','A positive interaction needs a positive simple effect in the intended arm to recommend a change. Check the following table.','']
        b=estimate['lists','compact_minus_legacy_early']
        floor=estimate['lists','compact_early_level'][1]
        small='retain compact' if b[3]>-cfg['retention_margin'] and floor>=cfg['early_floor'] else 'keep original as reference and leave simplification unconfirmed'
        lines+=[f'Early compact minus original {b[1]*100:+.2f} pp [{100*b[3]:+.2f}, {100*b[4]:+.2f}]. Compact mean {floor*100:.2f}%. Engineering rule → **{small}**.',
          '','Secondary intervals and the engineering decision use unadjusted paired 95% intervals. These estimates are descriptive. Seed uncertainty is conditional on the supplied generators and data.','',
          '| Panel | Paired contrast | Mean | Lower | Upper |','|---|---|---:|---:|---:|']
        for p,k in [('lists','legacy_infer_early_minus_mixed'),('lists','legacy_known_early_minus_mixed'),('lists','compact_timing_by_rank_access'),('lists','legacy_post_replay_interaction'),('graph','guided_minus_hidden_inferred_accuracy'),('graph','guided_minus_hidden_permuted_accuracy'),('graph','guided_accuracy_inferred_minus_permuted'),('graph','guided_accuracy_oracle_minus_remote'),('graph','guided_accuracy_inferred_ordered_minus_inferred'),('graph','hidden_accuracy_inferred_minus_permuted'),('graph','hidden_accuracy_oracle_minus_remote'),('graph','hidden_mean_nll_inferred_ordered_minus_inferred'),('graph','hidden_off_target_inferred_minus_permuted'),('scan','adaptive_paired_mixed_minus_early'),('scan','backoff_minus_adaptive_early')]:
            n,m,sd,lo,hi=estimate[p,k];lines.append(f'| {p} | {k} | {m:.4f} | {lo:.4f} | {hi:.4f} |')
        lines+=['','Values in the table are fractions except loss in nats. Negative loss contrasts favor the first schedule. Inspect all paired differences, controls and per-seed failures.','']
        lines+=['## Main results by condition','', 'The following percentages average complete matched units equally. Each endpoint uses its own scale and task.', '',
                '| Panel | Model | Practice | Measure | Mean % | SD in pp |','|---|---|---|---|---:|---:|']
        for (p,v,s,k),arr in sorted(obs.items()):
            if (p=='lists' and k in ('triple','replay_triple')) or (p=='scan' and (k=='paired' or (v=='local' and k=='backoff'))) or (p=='graph' and k=='accuracy'):
                lines.append(f'| {p} | {v} | {s} | {k} | {100*st.mean(arr):.2f} | {100*st.stdev(arr):.2f} |')
        lines+=['','Do not pool panels or treat individual evaluation examples as independent replications. Review summary.csv for cue and route recovery, error decomposition, depth, interference and survival after replay.','']
    cols=['n','mean','sd','lo95','hi95']
    return {'REPORT.md':('\n'.join(lines)+'\n').encode(),'fits.csv':table(['panel','seed','variant','schedule','metric','value'],fits),
     'summary.csv':table(['panel','variant','schedule','metric',*cols],([*k,*stats(x)] for k,x in sorted(obs.items()))),
     'paired.csv':table(['panel','seed','contrast','value'],paired),
     'contrasts.csv':table(['panel','contrast',*cols,'positive','zero','negative','min','median','max'],
           ([*k,*estimate[k],sum(t>0 for t in x),x.count(0),sum(t<0 for t in x),min(x),st.median(x),max(x)] for k,x in sorted(cnt.items())))}
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('archive',type=Path)
    q.add_argument('--mode',required=True,choices=list(PLAN['modes']))
    q.add_argument('--extract',type=Path,help='new directory for checked files')
    args=q.parse_args()
    if args.extract:args.extract.mkdir(parents=True,exist_ok=False)
    results=read_zip(args.archive,args.mode,args.extract)
    files=analyze(results,args.mode)
    if args.extract:
        for k,b in files.items():(args.extract/k).write_bytes(b)
    print(files['REPORT.md'].decode().replace('→','->'))
    if set(results)!=set(expected(args.mode)):raise SystemExit(3)
