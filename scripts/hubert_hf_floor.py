"""Where does the high SER of HuBERT-ECG on the high-frequency sweep come from? (19/11)
Compares saved diffusion counterfactuals (examples.npz) of HuBERT-ECG (runs/foundation/sweep_hf) and ResNet1D (runs/sweep_hf, seeds 0-2):
spectrum of the change, share of >40 Hz energy near lead/window boundaries, and >40 Hz share on ECGs with vs without the planted noise.
Run from the repo root: python scripts/hubert_hf_floor.py
"""
import numpy as np, glob, os, json
from scipy.signal import butter, sosfiltfilt
import sys
R=sys.argv[1] if len(sys.argv)>1 else 'runs'
fs=100.
f=np.fft.rfftfreq(1000,1/fs)
# one-sided spectrum weights (Parseval): every bin counts twice except DC and Nyquist (fixed 20/11/2026)
W=np.full(len(f),2.0); W[0]=1.0; W[-1]=1.0
sos=butter(6,40,btype='high',fs=fs,output='sos')
def load(model):
    base=f'{R}/foundation/sweep_hf' if model=='HuBERT' else f'{R}/sweep_hf'
    out=[]
    for rho in ['0.5','0.7','0.9','1.0']:
        for s in [0,1,2]:
            z=np.load(f'{base}/audit_rho{rho}_s{s}/examples.npz')
            m=z['flipped_free']
            out.append(dict(rho=float(rho),seed=s,x=z['x'][m],d=(z['cf_free']-z['x'])[m]))
    return out
res={}
for model in ['ResNet1D','HuBERT']:
    data=load(model)
    # artefact presence in x: power in 42-49 Hz
    allx=np.concatenate([o['x'] for o in data])
    rows=[]
    for o in data:
        x,d=o['x'],o['d']
        P=np.abs(np.fft.rfft(d,axis=-1))**2*W  # N,C,F
        Pt=P.sum(1)  # N,F
        tot=Pt.sum(-1)
        hf=Pt[:,f>40].sum(-1)/tot
        art=Pt[:,(f>=42)&(f<=49)].sum(-1)/tot
        ny=Pt[:,f>49].sum(-1)/tot
        b4=Pt[:,(f>40)&(f<42)].sum(-1)/tot
        # x artefact flag
        Px=(np.abs(np.fft.rfft(x,axis=-1))**2*W).sum(1)
        xart=Px[:,(f>=42)&(f<=49)].sum(-1)/Px.sum(-1)
        # time localisation of >40Hz edit energy
        dh=sosfiltfilt(sos,d,axis=-1)
        e=(dh**2).sum(1)  # N,L
        t=np.arange(1000)
        near=np.zeros(1000,bool)
        for c in [0,500,999]:
            near|=np.abs(t-c)<=10
        near_frac=(e[:,near].sum(-1)/e.sum(-1))
        rows.append(dict(rho=o['rho'],seed=o['seed'],n=len(d),hf=hf.mean(),art=art.mean(),ny=ny.mean(),b4=b4.mean(),
                         near=near_frac.mean(),near_exp=near.mean(),xart=xart,hf_each=hf))
    res[model]=rows
# report
for model,rows in res.items():
    print('=====',model)
    for rho in [0.5,0.7,0.9,1.0]:
        rr=[r for r in rows if r['rho']==rho]
        print(f"rho {rho}: hf>40 {np.mean([r['hf'] for r in rr]):.3f} | 42-49 {np.mean([r['art'] for r in rr]):.3f} | >49 {np.mean([r['ny'] for r in rr]):.3f} | 40-42 {np.mean([r['b4'] for r in rr]):.3f} | near-boundary share {np.mean([r['near'] for r in rr]):.3f} (uniform {rr[0]['near_exp']:.3f})")
# artefact split
for model,rows in res.items():
    xa=np.concatenate([r['xart'] for r in rows]); h=np.concatenate([r['hf_each'] for r in rows]); rho=np.concatenate([[r['rho']]*r['n'] for r in rows])
    thr=np.median(xa)
    print(model,'x artefact share quantiles',np.round(np.quantile(xa,[0.1,0.25,0.5,0.75,0.9]),4))
    for rv in [0.5,1.0]:
        m=rho==rv
        hi=xa>0.01
        assert (m&hi).any() and (m&~hi).any()
        print(f'  rho {rv}: edit hf share, ECG with artefact {h[m&hi].mean():.3f} (n={int((m&hi).sum())}), without {h[m&~hi].mean():.3f} (n={int((m&~hi).sum())})')
np.save(f'{R}/foundation/hf_floor_res.npy',res,allow_pickle=True)
# small summary for Fig. S3: share of the change above 40 Hz on ECGs with / without the planted noise
summary={}
for model,rows in res.items():
    xa=np.concatenate([r['xart'] for r in rows]); h=np.concatenate([r['hf_each'] for r in rows]); rho=np.concatenate([[r['rho']]*r['n'] for r in rows])
    summary[model]={str(q): {'with_noise': float(h[(rho==q)&(xa>0.01)].mean()), 'n_with': int(((rho==q)&(xa>0.01)).sum()),
                             'without_noise': float(h[(rho==q)&(xa<=0.01)].mean()), 'n_without': int(((rho==q)&(xa<=0.01)).sum()),
                             'near_boundary': float(np.mean([r['near'] for r in rows if r['rho']==q]))} for q in [0.5,0.7,0.9,1.0]}
json.dump(summary,open(f'{R}/foundation/hf_floor.json','w'),indent=2)
