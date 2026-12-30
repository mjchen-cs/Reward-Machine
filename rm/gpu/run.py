"""python run.py test   speed only (a few minutes)
python run.py main   tune the simple control on seed 0, then evaluate on seeds 1-5; safe to restart, finished runs are skipped"""
import sys,json,os,itertools,numpy as np
import jax; from ppo import run
H=os.path.dirname(os.path.abspath(__file__)); F=os.path.join(H,'results-rm.jsonl'); FR=dict(Traffic=float(os.environ.get('F1',25e6)),Kitchen=float(os.environ.get('F2',10e6)))  # frames used in the paper
PAPER=dict(); TUNE=[dict(rin=1,L=L,ent=e,advn=a) for L,e,a in itertools.product((32,64),(.01,.03),(0,1))]
def key(env,mode,c,seeds): return json.dumps([env,mode,c,seeds],sort_keys=True)
def load(): return {d['key']:d for d in map(json.loads,open(F))} if os.path.exists(F) else {}
def do(env,mode,c,seeds):
    k=key(env,mode,c,seeds); R=load()
    if k not in R:
        print(env,mode,c,'seeds',seeds,flush=True); cur,sp=run(dict(env=env,mode=mode,**c),seeds,FR[env])
        with open(F,'a') as f: print(json.dumps(dict(key=k,env=env,mode=mode,c=c,seeds=seeds,final=cur[-10:].mean(0).tolist(),curve=cur[::10].round(3).tolist())),file=f)
        R=load()
    return np.array(R[k]['final'])
if __name__=='__main__':
    print(jax.devices(),flush=True)
    if sys.argv[1]=='test':
        tot=0
        for env in FR:
            n=FR[env]/32768; P=[('rnn',PAPER,5,1),('tdm',PAPER,5,1),('rnn',dict(rin=1,L=32),1,4),('rnn',dict(rin=1,L=64),1,4),('rnn',dict(rin=1,L=64),5,1),('tdm',dict(rin=1,L=64),5,1)]
            for mode,c,ns,times in P:
                _,s=run(dict(env=env,mode=mode,**c),list(range(ns)),FR[env],stop=6); tot+=s*n*times; print(f'{env} {mode} {c} seeds={ns}: {s:.2f} s/update, {s*n/60:.0f} min per run, x{times}',flush=True)
        print(f'ESTIMATED TOTAL {tot/3600:.1f} h'); sys.exit()
    out={}
    for env in FR:
        sc=[do(env,'rnn',c,[0])[0] for c in TUNE]; b=TUNE[int(np.argmax(sc))]; print(env,'control chosen on seed 0:',b,np.round(sc,3)); S=[1,2,3,4,5]
        base=do(env,'rnn',PAPER,S).mean(); ctl=do(env,'rnn',b,S).mean(); tdm=max(do(env,'tdm',PAPER,S).mean(),do(env,'tdm',b,S).mean()); out[env]=(ctl-base)/(tdm-base)
        print(f'{env}: paper RNN {base:.3f}  simple control {ctl:.3f}  TDM (better of two) {tdm:.3f}  fraction closed {out[env]:.2f}')
    print('MEAN FRACTION CLOSED',np.mean(list(out.values())).round(3),'(>= 0.5 counts as holding, only if paper RNN is clearly below TDM)')
