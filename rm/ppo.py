import sys,json,time,functools; sys.path.insert(0,'.')
import numpy as np, jax, jax.numpy as jnp, optax
from jax import random as R, lax
import envs
def dense(k,i,o): w=R.normal(k,(i,o)); return dict(w=w/jnp.sqrt((w**2).sum(0,keepdims=True)),b=jnp.zeros(o))
def app(p,x): return x@p['w']+p['b']
def mlp(k,ds): return [dense(q,a,b) for q,a,b in zip(R.split(k,len(ds)-1),ds[:-1],ds[1:])]
def runm(p,x,act):
    for l in p[:-1]: x=act(app(l,x))
    return app(p[-1],x)
def gru0(k,i,h):
    a,b=R.split(k); s=1/np.sqrt(h); return dict(wi=R.uniform(a,(i,3*h),minval=-s,maxval=s),wh=R.uniform(b,(h,3*h),minval=-s,maxval=s),bi=jnp.zeros(3*h),bh=jnp.zeros(3*h))
def gru(p,x,h):
    a=jnp.split(x@p['wi']+p['bi'],3,-1); b=jnp.split(h@p['wh']+p['bh'],3,-1)
    r=jax.nn.sigmoid(a[0]+b[0]); z=jax.nn.sigmoid(a[1]+b[1]); n=jnp.tanh(a[2]+r*b[2]); return (1-z)*n+z*h
PHI=jnp.array([0.,1.,0.,1.,0.])
def train(c):
    E=getattr(envs,c['env']); nA=E.nA; nU=E.nUf; H=c['hid']; N=64; Tn=512; L=c['L']; mode=c['mode']
    bel=0 if mode=='rnn' else nU; ext=(nA+2) if c['rin'] else 0
    def init(k):
        k=R.split(k,9); p=dict(enc=mlp(k[0],[147,64,64,64]),g=gru0(k[1],64+bel+ext,H),a=mlp(k[2],[H+64+bel+ext,H,H,nA]),v=mlp(k[3],[H+64+bel+ext,H,H,1]))
        q=dict(enc=mlp(k[4],[147,64,64,64]),g=gru0(k[5],64,64),o=dense(k[6],64,nU)); return p,q
    def ac(p,o,m,b,e):
        x=runm(p['enc'],o,jax.nn.relu)
        if bel: x=jnp.concatenate([x,b],-1)
        if ext: x=jnp.concatenate([x,e],-1)
        m=gru(p['g'],x,m); y=jnp.concatenate([m,x],-1)
        return jax.nn.log_softmax(runm(p['a'],y,jax.nn.relu)),runm(p['v'],y,jnp.tanh)[...,0],m
    def det(q,o,m): m=gru(q['g'],runm(q['enc'],o,jax.nn.relu),m); return app(q['o'],m),m
    vr=jax.vmap(E.reset); vs=jax.vmap(E.step); vo=lambda s: jax.vmap(E.obs)(s).reshape(N,147); vu=jax.vmap(E.rm)
    tx=optax.chain(optax.clip_by_global_norm(.5),optax.adam(c['lr'],eps=1e-8)); tq=optax.adam(3e-4,eps=1e-8)
    def carry0(k): 
        s=vr(R.split(k,N)); return dict(s=s,m=jnp.zeros((N,H)),dm=jnp.zeros((N,64)),nd=jnp.ones(N),e=jnp.zeros((N,nA+2)),ret=jnp.zeros(N))
    def roll(p,q,cr,k):
        def f(cr,k):
            k1,k2,k3=R.split(k,3); s=cr['s']; o=vo(s).astype(jnp.float32); u=vu(s); nd=cr['nd'][:,None]; dm=cr['dm']; m=cr['m']
            b=u
            if mode=='tdm': lo,dm2=det(q,o,dm*nd); b=jax.nn.softmax(lo)
            else: dm2=dm
            e=cr['e']; lp,v,m2=ac(p,o,m*nd,b,e); a=R.categorical(k1,lp); l=jnp.take_along_axis(lp,a[:,None],1)[:,0]
            s2,r,d=vs(s,a,R.split(k2,N)); r0=r; r=r+(c['shp']*(c['g']*PHI[s2['u']]*(1.-d)-PHI[s['u']]) if c['shp'] else 0.); s0=vr(R.split(k3,N)); s3=jax.tree.map(lambda x,y:jnp.where(d.reshape((N,)+(1,)*(x.ndim-1)),x,y),s0,s2)
            ret=cr['ret']+r0; e2=jnp.concatenate([jax.nn.one_hot(a,nA),r0[:,None],jnp.ones((N,1))],-1)*(1-d[:,None])
            out=dict(o=o.astype(jnp.uint8),u=u,b=b,m=m,dm=dm,nd=cr['nd'],e=e,a=a,l=l,v=v,r=r,d=d,er=jnp.where(d,ret,0.))
            return dict(s=s3,m=m2,dm=dm2,nd=1.-d,e=e2,ret=jnp.where(d,0.,ret)),out
        return lax.scan(f,cr,R.split(k,Tn))
    def seg(x): return x.reshape((Tn//L,L)+x.shape[1:]).swapaxes(1,2).reshape((Tn//L*N,L)+x.shape[2:]) # segments,L
    B=max(1,2048//L)
    def update(st,k):
        p,q,op,oq,cr=st; k0,k1,k2=R.split(k,3); cr,o=roll(p,q,cr,k0)
        # bootstrap value
        s=cr['s']; ob=vo(s).astype(jnp.float32); b=vu(s)
        if mode=='tdm': b=jax.nn.softmax(det(q,ob,cr['dm']*cr['nd'][:,None])[0])
        _,vl,_=ac(p,ob,cr['m']*cr['nd'][:,None],b,cr['e'])
        def g(c2,x):
            nv,na=c2; r,v,d=x; de=r+c['g']*nv*(1-d)-v; A=de+c['g']*.95*na*(1-d); return (v,A),A
        _,A=lax.scan(g,(vl,jnp.zeros(N)),(o['r'],o['v'],o['d']),reverse=True); o['A']=A; o['G']=A+o['v']
        done=o['d'].sum(); logs=dict(ret=o['er'].sum()/jnp.maximum(done,1),n=done)
        D={k:seg(v) for k,v in o.items() if k not in('er','r','d')}; S=Tn//L*N
        def lossp(p,d):
            def f(m,x):
                lp,v,m=ac(p,x['o'].astype(jnp.float32),m*x['nd'][:,None],x['b'],x['e']); return m,(lp,v)
            x={k:v.swapaxes(0,1) for k,v in d.items()}; _,(lp,v)=lax.scan(f,x['m'][0],x)
            l=jnp.take_along_axis(lp,x['a'][...,None],-1)[...,0]; ra=jnp.exp(l-x['l']); A=x['A']
            if c['advn']: A=(A-A.mean())/(A.std()+1e-8)
            pl=-jnp.minimum(ra*A,jnp.clip(ra,.8,1.2)*A).mean(); vc=x['v']+jnp.clip(v-x['v'],-.2,.2)
            vl=jnp.maximum((v-x['G'])**2,(vc-x['G'])**2).mean(); H_=-(jnp.exp(lp)*lp).sum(-1).mean()
            return pl+.5*vl-c['ent']*H_,H_
        def lossq(q,d):
            x={k:v.swapaxes(0,1) for k,v in d.items()}
            def f(m,x): lo,m=det(q,x['o'].astype(jnp.float32),m*x['nd'][:,None]); return m,lo
            _,lo=lax.scan(f,x['dm'][0],x); return -(x['u']*jax.nn.log_softmax(lo)).sum(-1).mean()
        def mb(st,i):
            p,op=st; d=jax.tree.map(lambda x:x[i],D); (_,h),gr=jax.value_and_grad(lossp,has_aux=True)(p,d); up,op=tx.update(gr,op); return (optax.apply_updates(p,up),op),h
        def mbq(st,i):
            q,oq=st; d=jax.tree.map(lambda x:x[i],D); l,gr=jax.value_and_grad(lossq)(q,d); up,oq=tq.update(gr,oq); return (optax.apply_updates(q,up),oq),l
        idx=lambda k:jax.vmap(lambda k:R.permutation(k,S)[:S//B*B].reshape(-1,B))(R.split(k,8)).reshape(-1,B)
        if mode=='tdm': (q,oq),ql=lax.scan(mbq,(q,oq),idx(k2)); logs['ql']=ql[-1]
        (p,op),h=lax.scan(mb,(p,op),idx(k1)); logs['H']=h[-1]
        return (p,q,op,oq,cr),logs
    def one(k):
        a,b,k=R.split(k,3); p,q=init(a); st=(p,q,tx.init(p),tq.init(q),carry0(b))
        return st,k
    upd=jax.jit(jax.vmap(update)) if c.get('vm',0) else jax.jit(update)
    return one,upd
DEF=dict(shp=0,env='Traffic',mode='rnn',rin=0,L=4,ent=.01,advn=0,lr=3e-4,hid=64,g=None,frames=5e6,seed=0,tag='')
if __name__=='__main__':
    c=dict(DEF)
    for a in sys.argv[1:]:
        k,v=a.split('='); c[k]=v if k in('env','mode','tag','out') else float(v) if k in('ent','lr','g','frames') else int(v)
    if c['g'] is None: c['g']=.97 if c['env']=='Traffic' else .99
    one,upd=train(c); st,k=one(R.key(c['seed'])); t=time.time(); cur=[]
    for i in range(int(c['frames']//32768)):
        k,s=R.split(k); st,lg=upd(st,s); cur.append(round(float(lg['ret']),3))
        if i==4: t5=time.time()
        if i in(9,): print(c,'fps',32768*5/(time.time()-t5),flush=True)
        if i%20==19: print(i,np.mean(cur[-10:]).round(3),{a:round(float(b),3) for a,b in lg.items()},flush=True)
    c.pop('out',None); print(json.dumps(dict(c,final=float(np.mean(cur[-10:])),auc=float(np.mean(cur)),curve=cur[::4],sec=time.time()-t)),file=open('res.jsonl','a'))
