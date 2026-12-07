"""Read fixed pilot cell histories, never infer equilibrium from censored cells."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'results/direct-pts-pilot'
BETAS={8:'2.711111111111',9:'3.05',10:'3.20',11:'3.40'}
SITES=[7,33,123,257,515,925,1419]; CAPS=[65536,65536,32768,32768,16384,16384,8192]
CRIT=student.ppf(.975,7); REPS=4000

def csv_out(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row))); w.writeheader(); w.writerows(rows)

def aggregate(end,means,a,b):
    sel=(end>a)&(end<=b)
    if b not in end or (a!=0 and a not in end): raise ValueError(f'not an observed bin edge: {a},{b}')
    return np.average(means[...,sel,:],axis=-2,weights=np.diff(np.r_[a,end[sel]]))

def shape(r,p): return p[0]*np.exp(-np.power(r/p[1],p[2]))+p[3]

def fit(r,y):
    lo=np.array([0,.1,.2,-1]); hi=np.array([2,20,8,1]); best=None
    for z in (1.,3.):
        start=[max(.1,min(1.9,float(y.max()-y.min()))),3.,z,np.clip(float(y.min()),-.95,.95)]
        f=least_squares(lambda p:shape(r,p)-y,start,bounds=(lo,hi),max_nfev=300)
        if best is None or f.cost<best.cost:best=f
    if not best.success or np.any((best.x-lo)/(hi-lo)<1.e-4) or np.any((hi-best.x)/(hi-lo)<1.e-4) or np.linalg.matrix_rank(best.jac)<4:return None
    return best.x

def main(work):
    table=[];diagn=[];tails=[];rowmap={}; science={}; extensions=[];fits={}; manifest=[]
    for b,beta in BETAS.items():
        boot=np.random.default_rng(41119+b).integers(0,8,(REPS,8)); ys=[]; rs=[]
        for r,(n,cap) in enumerate(zip(SITES,CAPS),1):
            row=dict(beta=beta,R=r,N_cav=n,planned_cap=cap,attempts_per_start=0,status='reference not released',t_eq=None);table.append(row);rowmap[b,r]=row
            if b>9:continue
            p=work/'cpu'/f'b{b:02}-R{r}.npz'
            with np.load(p) as x:
                end=x['bin_end']; means=x['means']; assert end[-1]==cap and means.shape==(8,2,2,len(end),3)
                times=2**np.arange(6,int(np.log2(cap))+1); passes=[]
                for T in times:
                    third=aggregate(end,means,T//2,3*T//4)[...,0]; fourth=aggregate(end,means,3*T//4,T)[...,0]
                    avg=(third+fourth)/2
                    v=np.stack([avg[...,0]-avg[...,1],fourth[...,0]-third[...,0],fourth[...,1]-third[...,1]],axis=-1).mean(axis=1)
                    mu=v.mean(axis=0); se=v.std(axis=0,ddof=1)/np.sqrt(8);lo=mu-CRIT*se;hi=mu+CRIT*se
                    ok=(lo>=-.05)&(hi<=.05); passes.append(all(ok))
                    for i,k in enumerate(['reference_minus_permuted','reference_fourth_minus_third','permuted_fourth_minus_third']):
                        diagn.append(dict(beta=beta,R=r,T=int(T),contrast=k,mean=mu[i],lo95=lo[i],hi95=hi[i],equivalent=bool(ok[i])))
                teq=next((int(times[k]) for k in range(1,len(times)) if all(passes[k-1:])),None)
                h=aggregate(end,means,cap//2,cap); rand=x['q_rand']; elapsed=x['elapsed']; assert (elapsed>0).all()
                for s in range(2):
                    q=h[:,:,s,0]; pn=q.mean(axis=1); bl,bh=np.quantile(pn[boot].mean(axis=1),[.025,.975]);
                    tails.append(dict(beta=beta,R=r,start=['reference','permuted'][s],sweep_cap=cap,core_q=q.mean(),core_q_lo95=bl,core_q_hi95=bh,occupancy_match=h[:,:,s,1].mean(),whole_q=h[:,:,s,2].mean()))
                row.update(status='converged' if teq else 'not converged at cap',attempts_per_start=int(n*cap),t_eq=teq,mean_cpu_wall_seconds=float(elapsed.mean()),cpu_attempts_per_s=float(n*cap/elapsed.mean()),undefined_qhat_centers=int((rand>=1).sum()))
                if teq is None:continue
                norm=np.divide(h[...,0].mean(axis=2)-rand,1-rand,out=np.full_like(rand,np.nan,dtype=float),where=rand<1)
                py=np.nanmean(norm,axis=1); assert np.isfinite(py).all(); lo,hi=np.quantile(py[boot].mean(axis=1),[.025,.975]);
                row.update(qhat=float(py.mean()),qhat_lo95=float(lo),qhat_hi95=float(hi),q_core=float(h[...,0].mean()),binary_match_core=float(h[...,1].mean()),Q_whole=float(h[...,2].mean()))
                rs.append(r);ys.append(py); science[b,r]=py
                target=np.arange(1,5)*teq
                # Cell files can be supplemented by a continuation saved by the CPU worker.
                grid=list(x['sample_times']); blob=x['fields'];extra=work/'cpu'/f'b{b:02}-R{r}-extended.npz'
                if any(t not in grid for t in target) and extra.is_file():
                    with np.load(extra) as z:blob=z['fields'];grid=list(z['sample_times'])
                if any(t not in grid for t in target):extensions.append(dict(b=b,R=r,t_eq=teq,missing=[int(t) for t in target if t not in grid]));continue
                chosen=np.take(blob,[grid.index(t) for t in target],axis=3)
                assert chosen.shape==(8,2,2,4,(n+7)//8)
                # Byte 0 bit 0 = smallest C-flat z,y,x site in this center's periodic sphere.
                dest=OUT/'samples'/f'b{b:02}-R{r}.npz';dest.parent.mkdir(exist_ok=True)
                ref=np.load(work/'inputs'/f'b{b:02}.npz')
                np.savez_compressed(dest,beta=beta,R=r,shape_zyx=[20]*3,parent_ids=ref['ids'],centers=ref['centers'],sites_zyx_flat=x['indices'],N_cav=n,start=np.array(['reference','permuted']),sweeps=target,t_eq=teq,overlap_bits=chosen,bitorder='little',counts_vac_A_B=x['counts'])
                ref.close();manifest.append(dict(beta=beta,R=r,file=str(dest.relative_to(OUT)),fields=8*2*2*4,t_eq=teq,sweeps=target.tolist()))
        if len(rs)<5:fits[beta]=dict(status='not estimable',converged_radii=rs,reason='fewer than five converged radii' if b<10 else 'reference not released');continue
        rr=np.array(rs); y=np.array(ys);est=fit(rr,y.mean(axis=1))
        if est is None:fits[beta]=dict(status='not identified: boundary or rank-limited fit',converged_radii=rs);continue
        bs=[fit(rr,v) for v in y[:,boot].mean(axis=2).T]; lengths=np.array([v[1] for v in bs if v is not None]); rec=dict(converged_radii=rs,point=est.tolist(),identifiable_draws=len(lengths),requested_draws=REPS);fits[beta]=rec
        if len(lengths)<.95*REPS:rec.update(status='not identified across parent bootstrap');continue
        rec.update(status='identified',xi=float(est[1]),xi_ci95=np.quantile(lengths,[.025,.975]).tolist(),xi_se=float(lengths.std(ddof=1)),covers_xi_plus_2=all(k in rs for k in range(1,int(np.ceil(est[1]+2))+1)))
    OUT.mkdir(exist_ok=True);csv_out(OUT/'pilot.csv',table);csv_out(OUT/'convergence.csv',diagn);csv_out(OUT/'terminal-means.csv',tails)
    (OUT/'lengths.json').write_text(json.dumps(fits,indent=2)+'\n');(OUT/'samples.json').write_text(json.dumps(manifest,indent=2)+'\n');(work/'extensions.json').write_text(json.dumps(extensions,indent=2)+'\n')
    fig,(ax,at)=plt.subplots(1,2,figsize=(10,4));
    for b,col,shift in [(8,'#0072b2',-.06),(9,'#d55e00',.06)]:
        row=[s for s in table if s['beta']==BETAS[b] and s['t_eq']]; lab=f'β={float(BETAS[b]):.4g}'
        if row:
            y=np.array([s['qhat'] for s in row]);a=np.array([[s['qhat_lo95'],s['qhat_hi95']] for s in row]);ax.errorbar(np.array([s['R'] for s in row])+shift,y,yerr=np.maximum(0,np.stack([y-a[:,0],a[:,1]-y])),fmt='o',color=col,capsize=3,label=lab)
        for start,marker in [('reference','o'),('permuted','v')]:
            ds=[d for d in tails if d['beta']==BETAS[b] and d['start']==start]; at.plot(np.arange(1,8)+shift,[d['core_q'] for d in ds],marker+'-',color=col,ms=4,lw=1,markerfacecolor=(col if start=='reference' else 'white'),label=f'{lab} {start}')
    ax.set(title='Passed two-start convergence only',xlabel='Cavity radius R',ylabel='Normalized core overlap (95% parent bootstrap)',xticks=range(1,8),xlim=(.65,7.35));
    if science:ax.legend(frameon=False)
    else:ax.text(.5,.5,'No converged cells',ha='center',transform=ax.transAxes)
    at.set(title='At cap, including nonconverged cells',xlabel='Cavity radius R',ylabel='Raw core overlap, terminal-half mean',xticks=range(1,8));at.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(OUT/'pilot.png',dpi=180);plt.close(fig)
    print('qualified:',[(s['beta'],s['R'],s['t_eq']) for s in table if s['t_eq']], 'extensions:',extensions,'datasets:',len(manifest))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('work',type=Path);main(a.parse_args().work)
