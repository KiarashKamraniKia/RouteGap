from experimental.bias_eval18 import arr,fit,read_rows,P
import numpy as np,csv
rows=read_rows(P('runs/bias18/train/raw.csv'))[:128]
assert [r['id'] for r in rows]==[f'train-{i:04d}' for i in range(128)]
def score(a):
    return np.array([a*arr(rows,s,'far','orig')+(1-a)*arr(rows,s,'far','rev') for s in 'ab'])
grid={i/10:score(i/10) for i in range(11)}
def tune(a,mask,cal):
    c,d=grid[a][:,mask]
    t=fit(c,d) if cal else 0
    return (int((c>t).sum()+(d<=t).sum()),a in (0,1),-abs(t),a,t)
def run(weights,cal,cv):
    pred=np.zeros((2,128),bool)
    params=[]
    for f in range(5 if cv else 1):
        hold=np.arange(128)%5==f if cv else np.ones(128,bool)
        train=~hold if cv else hold
        *_,a,t=max(tune(a,train,cal) for a in weights)
        c,d=grid[a][:,hold]
        pred[:,hold]=[c>t,d<=t]
        params.append(f'{a}:{t}')
    return [*pred.sum(axis=1),100*pred.mean(),' '.join(params)]
with open('fusion20.csv','w',newline='') as h:
 w=csv.writer(h); w.writerow(['scope','method','cat_of_128','dog_of_128','BA_percent','alpha:threshold_by_fold'])
 for a in grid:w.writerow(['in_sample','cal_'+str(a),*run([a],True,False)])
 for name,a in [('original',1),('reverse',0),('mean',.5)]:
    w.writerow(['fixed',name,*run([a],False,False)])
    w.writerow(['OOF',name+'_cal',*run([a],True,True)])
 for cv in (False,True):w.writerow(['OOF' if cv else 'in_sample','joint',*run(grid,True,cv)])
