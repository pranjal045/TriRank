import sys, os; sys.path.insert(0, os.path.expanduser('~/ace/code'))
import numpy as np
from scipy.stats import spearmanr, norm
import eval_corr as E
for ds in ['pacs','officehome']:
    rows=E.load(os.path.expanduser('~/ace/results/metrics'),ds)
    T=sorted(set(r['target'] for r in rows))
    print('==',ds)
    for t in T:
        R=[r for r in rows if r['target']==t]
        id_=np.array([r['id_val_acc'] for r in R]); o=np.array([r['ood_acc'] for r in R])
        x=norm.ppf(np.clip(id_,1e-3,1-1e-3)); y=norm.ppf(np.clip(o,1e-3,1-1e-3))
        a,b=np.polyfit(x,y,1); res=y-(a*x+b)
        print(t, 'rho_id=%.3f'%spearmanr(id_,o)[0], 'R2=%.2f'%(1-res.var()/y.var()), 'slope=%.2f'%a)
        archs=sorted(set(r['arch'] for r in R))
        print('  resid arch:', ' '.join(f"{a_[:9]}:{np.mean([res[i] for i,r in enumerate(R) if r['arch']==a_]):+.2f}" for a_ in archs))
        print('  resid obj :', ' '.join(f"{a_}:{np.mean([res[i] for i,r in enumerate(R) if r['obj']==a_]):+.2f}" for a_ in ['erm','irm','coral','dann']),
              ' reg:', ' '.join(f"{a_}:{np.mean([res[i] for i,r in enumerate(R) if r['reg']==a_]):+.2f}" for a_ in ['none','dropout']))
        ks=['probe_acc','probe_gray','probe_edge','probe_poster','probe_chroma','dsi','cka','inv_t0.9','id_train_acc','worst_val_acc','grad_norm','mmd','ctap']
        print('  rho(resid,.):',' '.join(f"{k}:{spearmanr([r[k] for r in R],res)[0]:+.2f}" for k in ks if k in R[0]))
