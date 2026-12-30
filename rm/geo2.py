from geo1 import *; import pickle
import jax.nn as jn
WC=float(sys.argv[4]) if len(sys.argv)>4 else 20; TAG=sys.argv[5] if len(sys.argv)>5 else ''; mode=sys.argv[1]; it=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
D_=lambda k,i,o:dict(w=jax.nn.initializers.lecun_normal()(k,(i,o)),b=jnp.zeros(o)); app=lambda p,x:x@p['w']+p['b']
def grui(k,i,h): a,b=R.split(k); s=1/np.sqrt(h); return dict(wi=R.uniform(a,(i,3*h),minval=-s,maxval=s),wh=R.uniform(b,(h,3*h),minval=-s,maxval=s),bi=jnp.zeros(3*h),bh=jnp.zeros(3*h))
def gru(p,x,h):
    a=jnp.split(x@p['wi']+p['bi'],3,-1); b=jnp.split(h@p['wh']+p['bh'],3,-1); r=jn.sigmoid(a[0]+b[0]); z=jn.sigmoid(a[1]+b[1]); return (1-z)*jnp.tanh(a[2]+r*b[2])+z*h
def labinit(k): a,b,c=R.split(k,3); return [D_(a,6,64),D_(b,64,64),D_(c,64,5)]
def lab(p,o): x=o.astype(jnp.float32); return app(p[2],jn.relu(app(p[1],jn.relu(app(p[0],x)))).max((-3,-2)))
def rminit(k,mode):
    k=R.split(k,5); H=64 if mode!='img' else 128
    p=dict(g=grui(k[0],5 if mode!='img' else 128,H),g2=grui(k[1],H,H),h=D_(k[2],H,12))
    if mode=='img': p['e']=[D_(k[3],384,128),D_(k[4],128,128)]
    return p
def step(p,x,h,mode):  # h: (...,2H)
    if mode=='img': x=jn.relu(app(p['e'][1],jn.relu(app(p['e'][0],x.reshape(x.shape[:-3]+(384,)).astype(jnp.float32)))))
    a,b=jnp.split(h,2,-1); a=gru(p['g'],x,a); b=gru(p['g2'],a,b); return app(p['h'],b),jnp.concatenate([a,b],-1)
if __name__=='__main__':
    tr=np.arange(4500); te=np.arange(4500,5000); rng=np.random.default_rng(seed); k=R.key(seed); H=64 if mode!='img' else 128
    lp=labinit(R.key(seed+1)); tx=optax.adam(1e-3)
    if mode!='img':
        @jax.jit
        def lu(p,s,o,y): l,g=jax.value_and_grad(lambda p:optax.sigmoid_binary_cross_entropy(lab(p,o),y).mean())(p); u,s=tx.update(g,s); return optax.apply_updates(p,u),s,l
        s=tx.init(lp); t0=time.time()
        for i in range(1500): a,b=rng.integers(0,4500,512),rng.integers(0,101,512); lp,s,l=lu(lp,s,O[a,b],Y[a,b])
        pr=np.concatenate([np.array(jn.sigmoid(lab(lp,O[i:i+500]))) for i in range(0,5000,500)]); print('label acc on held-out steps (all 5 right)',((pr[te]>.5)==Y[te]).all(-1).mean(),round(time.time()-t0),flush=True)
        X=pr.astype(np.float32)
    else: X=O
    import os; KEEP=float(os.environ.get('KEEP','1')); sq=(rew[0]>0).any(-1); trs=tr[sq[tr]]; trf=tr[~sq[tr]]; trs=trs[np.random.default_rng(100+seed).permutation(len(trs))[:int(round(KEEP*len(trs)))]]; tr=np.sort(np.concatenate([trs,trf])); print('sequence successes kept',len(trs),'of',int(sq[:4500].sum()),flush=True)
    pos=(rew>0).transpose(1,2,0); neg=(rew<0).transpose(1,2,0); T_=(term>0).transpose(1,2,0); tgt=np.concatenate([pos,neg,T_],-1).astype(np.float32)  # N,T,12
    # after termination nothing is predicted
    alive=np.concatenate([np.ones((5000,1,4)),1-T_[:,:-1].astype(float)],1); mask=np.concatenate([alive]*3,-1).astype(np.float32); mask[:,0]=0
    freq=np.maximum((tgt*mask)[tr].sum((0,1)),1)/mask[tr].sum((0,1)); w=np.ones(12,np.float32) if mode=='img' else np.minimum(.1/freq,WC).clip(1).astype(np.float32)
    p=rminit(k,mode); tx=optax.chain(optax.clip_by_global_norm(1.),optax.adam(1e-3)); s=tx.init(p)
    def fw(p,x): _,o=lax.scan(lambda h,x:step(p,x,h,mode)[::-1],jnp.zeros((x.shape[0],2*H)),x.swapaxes(0,1)); return o.swapaxes(0,1)
    @jax.jit
    def up(p,s,x,t,m):
        def f(p): l=optax.sigmoid_binary_cross_entropy(fw(p,x),t); return (l*m*(1+(w-1)*t)).sum()/m.sum()
        l,g=jax.value_and_grad(f)(p); u,s=tx.update(g,s); return optax.apply_updates(p,u),s,l
    fj=jax.jit(fw); t0=time.time()
    for i in range(it):
        a=tr[rng.integers(0,len(tr),64)]; p,s,l=up(p,s,X[a],tgt[a],mask[a])
        if i%(it//8)==it//8-1:
            q=np.array(jn.sigmoid(fj(p,X[te]))); m=mask[te]>0; out=[]
            for c in range(8):
                P_=(q[...,c]>.5)&m[...,c]; G=(tgt[te][...,c]>0)&m[...,c]; out.append(f"{(P_&G).sum()}/{G.sum()} fp{(P_&~G).sum()}")
            print(i,round(float(l),4),'reward>0 hits per task',out[:4],'penalty',out[7],round(time.time()-t0),flush=True)
    pickle.dump(jax.tree.map(np.array,(lp,p)),open(f'rm_{mode}{TAG}_{seed}.pkl','wb'))
