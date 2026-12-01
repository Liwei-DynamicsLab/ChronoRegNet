"""Run the recorded modality-ablation design with a verified frozen runtime."""
from pathlib import Path
import argparse, importlib.util, json, os, sys, hashlib, time, subprocess
from datetime import datetime,timezone

R=Path(__file__).resolve().parents[1]
CODE=Path(__file__).resolve().parent
SNAPSHOT=None
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ['PYTHONUTF8']='1'
import numpy as np
import pandas as pd

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def rec(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())
def verify():
    protocol=read(R/'protocol.json')
    if protocol!=read(CODE.parent/'protocol.json'):
        raise ValueError('Campaign protocol differs from this source release; create a new campaign using the matching repository protocol')
    if read(R/'run_plan.json')!=read(CODE.parent/'run_plan.json'):
        raise ValueError('Campaign run plan differs from the registered design')
    for root,items in ((R,protocol['input_files']),(SNAPSHOT,protocol['runtime_files'])):
        for item in items:
            path=(root/item['path']).resolve()
            if not path.is_relative_to(root):raise ValueError('Source path escapes root')
            actual=rec(path)
            if actual['bytes']!=item['bytes'] or actual['sha256']!=item['sha256']:raise ValueError('Changed registered input: '+item['path'])
    assert protocol['scope']=='EXPERIMENTAL_ONLY' and protocol['authoritative_replacement_authorized'] is False
    return protocol
def load_train():
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    sys.path.insert(0,str(SNAPSHOT))
    spec=importlib.util.spec_from_file_location('frozen_train',SNAPSHOT/'src/stage1/02_train.py')
    train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
    return train
def bundle(directory,frame,title,claim,mode='input'):
    from html import escape
    palette=read(CODE/'palette.json')['palette']
    directory.mkdir(parents=True,exist_ok=True);frame.to_csv(directory/'source_data.csv',index=False)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="446.4pt" height="216pt" viewBox="0 0 446.4 216"><rect width="446.4" height="216" fill="white"/>']
    def text(x,y,s,size=9,anchor='start',weight='normal'):
        svg.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="#222">{escape(str(s))}</text>')
    def line(x1,y1,x2,y2,color='#222',width=1,dash=''):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def poly(x,y,color,width=1):svg.append(f'<polyline points="'+ ' '.join(f'{a:.3f},{b:.3f}' for a,b in zip(x,y))+f'" fill="none" stroke="{color}" stroke-width="{width}"/>')
    left,top,w,h=47.,42.,380.,131.
    text(12,17,title,11,weight='bold')
    line(left,top,left,top+h);line(left,top+h,left+w,top+h)
    if mode=='input':
        ymax=max(.1,float(frame.train_detection_fraction.max())*1.05)
        for i,row in enumerate(frame.itertuples()):
            bh=float(row.train_detection_fraction)/ymax*h;col=palette['C1'] if row.retained else palette['gray_light']
            svg.append(f'<rect x="{left+i*w/len(frame)}" y="{top+h-bh}" width="{w/len(frame)*.8}" height="{bh}" fill="{col}"/>')
        line(left,top+h-.01/ymax*h,left+w,top+h-.01/ymax*h,palette['C5'],1,'3 2')
        text(265,32,'Dashed line: 1% threshold',8)
        text(left+w/2,201,'Candidate genes in registered order',9,'middle')
        text(47,32,'Training detection fraction',8)
    elif mode=='fit':
        vals=np.r_[frame.trn_loss.to_numpy(),frame.val_loss.to_numpy()];vals=vals[np.isfinite(vals)];ymax=float(vals.max())*1.05
        xmax=float(frame.epoch.max())
        for name,col in [('trn_loss',palette['C5']),('val_loss',palette['C1'])]:
            m=np.isfinite(frame[name]);poly(left+frame.epoch[m]/xmax*w,top+h-frame[name][m]/ymax*h,col)
        line(left+30/xmax*w,top,left+30/xmax*w,top+h,palette['gray_dark'],1,'3 2')
        text(47,32,'Total loss',8);text(246,32,'Blue: training; red: validation',8);text(left+w/2,201,'Epoch',9,'middle')
    else:
        colors=[palette['C5'],palette['C4'],palette['C1']]
        keys=['rna_only','rna_atac_concat','rna_atac_poe']
        labels=['RNA only','Concatenation','PoE'];ymax=max(1,float(frame.mae_h.max())*1.15)
        for d in [0.,.1]:
            for j,key in enumerate(keys):
                values=frame.loc[(frame.arm==key)&(frame.dropout==d),'mae_h']
                x=left+(j+.5)*w/3+(-10 if d==0 else 10)
                for v in values:
                    y=top+h-v/ymax*h
                    svg.append(f'<circle cx="{x}" cy="{y}" r="2.7" fill="{colors[j]}"/>' if d==0 else f'<rect x="{x-2.5}" y="{y-2.5}" width="5" height="5" fill="{colors[j]}"/>')
                line(x-5,top+h-values.mean()/ymax*h,x+5,top+h-values.mean()/ymax*h,colors[j],2)
        text(47,32,'Validation circular MAE (h)',8);text(225,32,'Circle: omission 0; square: 0.1',8)
        for j,label in enumerate(labels):text(left+(j+.5)*w/3,190,label,9,'middle')
    for t in np.linspace(0,ymax,5):
        y=top+h-t/ymax*h;line(left-3,y,left,y);text(left-6,y+3,f'{t:.2g}',8,'end')
    if mode=='fit':
        for t in np.linspace(0,xmax,6):
            x=left+t/xmax*w;line(x,top+h,x,top+h+3);text(x,top+h+14,f'{t:.0f}',8,'middle')
    svg.append('</svg>');(directory/'checkpoint_figure.svg').write_text(''.join(svg),encoding='utf-8')
    subprocess.run([sys.executable,str(CODE/'render_svg.py'),str(directory/'checkpoint_figure.svg')],check=True)
    write(directory/'figure_manifest.json',dict(scope='EXPERIMENTAL_ONLY',authoritative_replacement_authorized=False,scientific_claim=claim,source_data=rec(directory/'source_data.csv'),protocol=rec(R/'protocol.json'),plot_code=rec(Path(__file__)),palette=rec(CODE/'palette.json'),seeds=[42,2026,3407],dpi=300,mode=mode))
    write(directory/'visual_qa_report.json',dict(status='PENDING_MANUAL_REVIEW',machine_checks='PASS',svg_editable_text=True,white_background=True,source_data_retained=True))
    (directory/'decision.md').write_text('Status: PENDING_MANUAL_REVIEW\n\n'+claim+'\n\nExperimental candidate; no authoritative replacement authorized.\n',encoding='utf-8')
def preflight():
    protocol=verify();train=load_train()
    cfg=train.get_train_config('mouse')
    for k,v in protocol['loss_contract'].items():assert getattr(cfg,k)==v,(k,getattr(cfg,k),v)
    from src.stage1.seed_selection import apply_seed_contract,validate_seed_training_split
    mc=train.get_model_config('mouse');contract=apply_seed_contract(mc,R/'inputs')
    assert mc.n_marker==79 and mc.n_hvg==1921 and mc.rna_dim==2000
    val=np.load(R/'inputs/val_idx.npy');idx=np.load(R/'inputs/train_idx.npy')
    validate_seed_training_split(contract,idx,20000)
    assert set(idx).isdisjoint(val) and len(idx)==len(val)==10000
    import torch
    x_r=np.load(R/'inputs/x_rna.npy',mmap_mode='r');x_a=np.load(R/'inputs/x_atac.npy',mmap_mode='r');ct=np.load(R/'inputs/ct_labels.npy')
    checks=[]
    for arm in ['rna_only','rna_atac_concat','rna_atac_poe']:
        c=train.get_train_config('mouse');c.use_rna=True;c.use_atac=arm!='rna_only';c.use_poe=arm=='rna_atac_poe';train.enforce_modality_loss_contract(c)
        model=train.ClockVAE.from_train_config(mc,c,n_conditions=1).cuda();model.eval()
        rows=idx[:16]
        args=[torch.tensor(x_r[rows],dtype=torch.float32,device='cuda'),torch.tensor(x_a[rows],dtype=torch.float32,device='cuda'),torch.tensor(ct[rows],dtype=torch.long,device='cuda'),torch.zeros(16,dtype=torch.long,device='cuda')]
        with torch.no_grad():out=model.predict_full(*args)
        assert torch.isfinite(out['theta_hat']).all() and torch.isfinite(out['kappa']).all()
        checks.append(dict(arm=arm,finite_prediction=True,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
        del model;torch.cuda.empty_cache()
    diagnostics=pd.read_csv(R/'inputs/seed_selection_audit.csv')
    bundle(R/'preflight/visualization',diagnostics,'Training-only seed detection: 79 retained candidates','79 of 104 registered candidates meet the 1% training RNA detection criterion; 1,921 background features complete the unchanged 2,000-dimensional input.')
    write(R/'preflight/preflight.json',dict(status='PASS',checks=checks,optimization_started=False,protocol=rec(R/'protocol.json'),device='CUDA',cuda=torch.cuda.get_device_name(),train_cells=10000,val_cells=10000))
    print('PREFLIGHT_PASS')
def fit(row):
    verify();train=load_train();output=R/'runs'/row['run']
    if output.exists():raise FileExistsError(output)
    for key in list(os.environ):
        if key.startswith('ABLATION_'):del os.environ[key]
    os.environ.update({'ABLATION_USE_RNA':str(row['use_rna']),'ABLATION_USE_ATAC':str(row['use_atac']),'ABLATION_USE_POE':str(row['use_poe']),'ABLATION_MODALITY_DROPOUT':str(row['dropout']),'ABLATION_VAL_IDX':str(R/'inputs/val_idx.npy')})
    argv=sys.argv
    try:
        sys.argv=['clockvae','--data_dir',str(R/'inputs'),'--run_dir',str(output),'--species','mouse','--seed',str(row['seed'])]
        args=train.parse_args()
    finally:sys.argv=argv
    train.train(args)
    if rec(output/'val_idx.npy')['sha256']!=rec(R/'inputs/val_idx.npy')['sha256']:raise RuntimeError('Split mismatch')
    import torch
    ckpt=torch.load(output/'checkpoints/best_model.pt',map_location='cuda',weights_only=False)
    model=train.ClockVAE.from_train_config(ckpt['model_cfg'],ckpt['train_cfg'],int(ckpt['n_conditions'])).cuda();model.load_state_dict(ckpt['model_state_dict'],strict=True);model.eval()
    from zt_calibration import fit_calibration,apply_calibration,circular_error_h
    val=np.load(R/'inputs/val_idx.npy');train_idx=np.load(R/'inputs/train_idx.npy');all_rows=np.r_[train_idx,val]
    rna=np.load(R/'inputs/x_rna.npy',mmap_mode='r');atac=np.load(R/'inputs/x_atac.npy',mmap_mode='r');ct=np.load(R/'inputs/ct_labels.npy');theta=np.load(R/'inputs/theta_true.npy')
    preds=[];kap=[]
    with torch.no_grad():
        for start in range(0,len(all_rows),128):
            rows=all_rows[start:start+128]
            tensors=[torch.tensor(rna[rows],dtype=torch.float32,device='cuda'),torch.tensor(atac[rows],dtype=torch.float32,device='cuda'),torch.tensor(ct[rows],dtype=torch.long,device='cuda'),torch.zeros(len(rows),dtype=torch.long,device='cuda')]
            out=model.predict_full(*tensors);preds.extend(out['theta_hat'].cpu().numpy().reshape(-1));kap.extend(out['kappa'].cpu().numpy().reshape(-1))
    pred=np.array(preds);train_pred=pred[:len(train_idx)];pred=pred[len(train_idx):];kap=kap[len(train_idx):]
    sample_ids=np.load(R/'inputs/sample_ids.npy');zt=np.load(R/'inputs/sample_zt.npy');cell_zt=zt[sample_ids] if len(zt)!=len(rna) else zt
    parameters=fit_calibration(train_pred,cell_zt[train_idx]);calibrated=apply_calibration(pred,parameters)
    err=circular_error_h(calibrated,theta[val]);raw_err=circular_error_h(pred,theta[val])
    assert np.isfinite(err).all()
    pd.DataFrame(dict(cell_index=val,theta_pred=pred,theta_calibrated=calibrated,theta_true=theta[val],error_h=err,raw_error_h=raw_err,kappa=kap)).to_csv(output/'validation_predictions.csv',index=False)
    pd.DataFrame(dict(cell_index=train_idx,theta_pred=train_pred,sample_zt_h=cell_zt[train_idx])).to_csv(output/'training_calibration_predictions.csv',index=False)
    evaluation=dict(**row,mae_h=float(err.mean()),raw_mae_h=float(raw_err.mean()),rmse_h=float(np.sqrt(np.mean(err**2))),n_cells=len(val),calibration=parameters,checkpoint=rec(output/'checkpoints/best_model.pt'),authoritative_replacement_authorized=False)
    write(output/'evaluation.json',evaluation)
    history=pd.read_csv(output/'training_history.csv')
    bundle(output/'visualization',history,f"{row['arm']}, omission {row['dropout']:g}, seed {row['seed']}",'Checkpoint selected by validation total loss after KL warm-up; truth used only for final validation scoring.','fit')
    print(json.dumps(evaluation))
def run():
    verify();gate=read(R/'preflight/preflight.json');assert gate['status']=='PASS'
    qa=read(R/'preflight/visualization/visual_qa_report.json');assert qa['status']=='PASS'
    if (R/'control/campaign.lock').exists():raise FileExistsError('Existing campaign lock')
    (R/'control').mkdir(exist_ok=True);(R/'control/campaign.lock').write_text(str(os.getpid()))
    plan=read(R/'run_plan.json');completed=[]
    try:
        for row in plan:
            if row['reuse_from']:
                source=R/'runs'/row['reuse_from']/'evaluation.json';evaluation=read(source);evaluation={**evaluation,**row,'reused_evaluation':rec(source)}
                destination=R/'runs'/row['run'];destination.mkdir(parents=True);write(destination/'evaluation.json',evaluation)
            else:
                write(R/'control/status.json',dict(status='RUNNING',started_at=now(),pid=os.getpid(),current=row,completed=completed,authoritative_replacement_authorized=False))
                log=R/'logs'/f"{row['run'].replace('/','_')}.log";log.parent.mkdir(exist_ok=True)
                with log.open('w',encoding='utf-8') as f:
                    subprocess.run([sys.executable,'-u',str(Path(__file__)),'fit','--root',str(R),'--snapshot-root',str(SNAPSHOT),'--run-key',row['run']],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
                evaluation=read(R/'runs'/row['run']/'evaluation.json')
            completed.append({k:evaluation[k] for k in ['run','arm','dropout','seed','mae_h']})
            pd.DataFrame(completed).to_csv(R/'incremental_results.csv',index=False)
        frame=pd.DataFrame(completed);bundle(R/'visualization',frame,'New seed-selection modality comparison','Seed-level validation circular MAE for RNA-only, concatenation and PoE under fixed dropout settings and the frozen 10,000/10,000 split.','summary')
        write(R/'control/status.json',dict(status='COMPLETE_PENDING_VISUAL_QA',completed_at=now(),completed=completed,authoritative_replacement_authorized=False))
    except Exception as exc:
        write(R/'control/status.json',dict(status='FAILED_RETAINED',updated_at=now(),error=str(exc),completed=completed,authoritative_replacement_authorized=False));raise
    finally:(R/'control/campaign.lock').unlink(missing_ok=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['check','preflight','run','fit']);parser.add_argument('--run-key');parser.add_argument('--root',type=Path,required=True);parser.add_argument('--snapshot-root',type=Path,required=True);args=parser.parse_args();R=args.root.resolve(strict=True);SNAPSHOT=args.snapshot_root.resolve(strict=True)
    if args.mode=='check':verify();print('REGISTERED_CAMPAIGN_SOURCE_AND_INPUT_PASS: fitting has not started')
    elif args.mode=='preflight':preflight()
    elif args.mode=='run':run()
    else:fit(next(r for r in read(R/'run_plan.json') if r['run']==args.run_key))
