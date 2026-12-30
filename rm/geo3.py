# stage 2: PPO on GeoGrid. rew=learned: reward/termination come from the learned (non-symbolic) predictor and the policy reads its hidden state.
# rew=true: true reward machine state and reward (upper reference). Always scored with the true reward.
import sys,time,json,pickle,numpy as np,jax,jax.numpy as jnp,optax; sys.path.insert(0,'.'); sys.argv,ARGS=[sys.argv[0],'lab','1'],sys.argv[1:]
from jax import random as R,lax
import jax.nn as jn
from geo2 import lab,step,app,D_
c=dict(task=0,rew='learned',pkl='rm_labw20_0',frames=3e6,lr=3e-4,ent=1e-4,g=.97,ep=4,seed=0,N=128,T=125,bon=0.,nm=4,zr=0)
for a in ARGS: k,v=a.split('='); c[k]=type(c[k])(v)
# events: 0 none,1 rc,2 rt,3 gc,4 gt,5 bc,6 bt
def table(task):
    n=9; nx=np.tile(np.arange(n)[:,None],(1,7)); r=np.zeros((n,7)); d=np.zeros((n,7),bool)
    if task<2: nx[0,2]=1; nx[1,4]=2; r[2,6]=1; nx[2,6]=0; d[2,6]=task==0
    elif task==3:
        for e in (2,4,6): r[:,e]=-1; d[:,e]=True
        nx[0,1]=1; nx[1,3]=2; r[2,5]=1; d[2,5]=True
    else:
        for (u,e,v) in ((0,2,1),(0,1,2),(1,1,3),(2,2,3),(3,6,4),(3,5,5),(4,5,6),(5,6,6),(6,4,7),(6,3,8)): nx[u,e]=v
        for u in (0,1,2): d[u,3:]=True
        for u in (3,4,5): d[u,3:5]=True
        r[7,3]=1; d[7,3]=True; r[8,4]=1; d[8,4]=True
    return jnp.array(nx),jnp.array(r,jnp.float32),jnp.array(d)
if __name__=='__main__':
    NX,RW,DN=table(c['task']); lp,rp=jax.tree.map(jnp.array,pickle.load(open(f"{c['pkl']}.pkl",'rb'))); N,T=c['N'],c['T']; tk=c['task']; learned=c['rew']=='learned'; HS=128 if learned else 9
    def reset(k): p=R.permutation(k,64)[:7]; return p
    def obs(p): # p: 6 object cells (rc,rt,gc,gt,bc,bt), agent
        o=jnp.zeros((64,6)); o=o.at[p[6],0].set(1); o=o.at[p[:6],1+jnp.arange(6)//2].set(1); o=o.at[p[:6],4+jnp.arange(6)%2].set(1); return o.reshape(8,8,6)
    def move(p,a):
        x,y=p[6]//8,p[6]%8; x=jnp.clip(x+jnp.array([-1,1,0,0])[a],0,7); y=jnp.clip(y+jnp.array([0,0,-1,1])[a],0,7); q=p.at[6].set(x*8+y); h=q[:6]==q[6]; return q,jnp.where(h.any(),1+h.argmax(),0)
    LB=jnp.array([[0,0,0,0,0],[1,0,0,1,0],[1,0,0,0,1],[0,1,0,1,0],[0,1,0,0,1],[0,0,1,1,0],[0,0,1,0,1]],jnp.float32)
    def mem(e,h):
        out,h=step(rp,LB[e],h,'lab'); q=jn.sigmoid(out)>.5; return h,1.*q[...,tk]-q[...,4+tk],q[...,8+tk]
    def rm0(e): return mem(e,jnp.zeros(e.shape+(128,)))[0]
    cv=lambda k,i,o:dict(w=jax.nn.initializers.normal(1.)(k,(3,3,i,o))/np.sqrt(9*i)*np.sqrt(2),b=jnp.zeros(o))
    ac=lambda p,x:jn.relu(lax.conv_general_dilated(x,p['w'],(1,1),'SAME',dimension_numbers=('NHWC','HWIO','NHWC'))+p['b'])
    ln=lambda x:(x-x.mean(-1,keepdims=True))/(x.std(-1,keepdims=True)+1e-5)
    # first dense layer on the agent-centred image, written as a table lookup because the image is sparse
    emb=lambda k,W:R.normal(k,(6*225+64,W))/np.sqrt(7)
    def init(k): k=R.split(k,8); return [emb(k[0],128),D_(k[1],HS,128),D_(k[2],128,128),D_(k[3],128,4),emb(k[4],128),D_(k[5],HS,128),D_(k[6],128,128),D_(k[7],128,1)]
    def net(p,q,m):
        x,y=q//8,q%8; i=jnp.concatenate([jnp.arange(6)*225+(x[:,:6]-x[:,6:]+7)*15+y[:,:6]-y[:,6:]+7,6*225+q[:,6:]],-1)
        f=lambda E,a,b,c:app(c,jn.relu(app(b,jn.relu(E[i].sum(1)+app(a,m))))); return jn.log_softmax(f(*p[:4])*.1),f(*p[4:])[...,0]
    vo=lambda p:p; vm=jax.vmap(move); mm=lambda h,u:h if learned else jn.one_hot(u,9)
    def envstep(s,a):
        p,h,u,t,ms=s; p,e=vm(p,a); ms=jnp.where(e>0,ms|(1<<jnp.maximum(e-1,0)),ms); tr,td=RW[u,e],DN[u,e]; u=NX[u,e]; h2,lr,ld=mem(e,h) if learned else (h,tr,td); lr,ld=(lr*0.,ld&False) if c['zr'] else (lr,ld); return (p,h2,u,t+1,ms),(lr if learned else tr),(ld if learned else td),tr,td
    def fresh(k): p=jax.vmap(reset)(R.split(k,N)); return p,rm0(jnp.zeros(N,int)),jnp.zeros(N,int),jnp.zeros(N,int),jnp.zeros(N,int)
    def roll(pp,s,k,cnt):
        def f(s,k):
            k1,k2=R.split(k); o=vo(s[0]); m=mm(s[1],s[2]); l,v=net(pp,o,m); a=R.categorical(k1,l); s2,r,d,_,_=envstep(s,a); nw=s2[4]!=s[4]; r=r+c['bon']*nw/jnp.sqrt(1.+cnt[s2[4]]); to=(s2[3]>=100)&~d; v2=net(pp,vo(s2[0]),mm(s2[1],s2[2]))[1]
            fr=fresh(k2); z=d|to; s3=jax.tree.map(lambda x,y:jnp.where(z.reshape((-1,)+(1,)*(x.ndim-1)),x,y),fr,s2)
            return s3,dict(p=s[0],m=m,a=a,l=jnp.take_along_axis(l,a[:,None],1)[:,0],v=v,r=r+c['g']*v2*to,z=z,ms=s2[4],nw=nw)
        return lax.scan(f,s,R.split(k,T))
    nu=int(c['frames']/N/T); tx=optax.chain(optax.clip_by_global_norm(.5),optax.adam(c['lr']))
    @jax.jit
    def upd(st,k):
        pp,op,s0,cnt=st; k0,k1=R.split(k); s,D=roll(pp,s0,k0,cnt); cnt=cnt+jnp.bincount(D.pop('ms').ravel(),D.pop('nw').ravel()*1.,length=64); vl=net(pp,vo(s[0]),mm(s[1],s[2]))[1]
        def g(z,x): nv,na=z; r,v,d=x; de=r+c['g']*nv*(1-d)-v; A=de+c['g']*.95*na*(1-d); return (v,A),A
        _,A=lax.scan(g,(vl,jnp.zeros(N)),(D['r'],D['v'],D['z']),reverse=True); D['G']=A+D['v']; D['A']=(A-A.mean())/(A.std()+1e-8); F=jax.tree.map(lambda x:x.reshape((-1,)+x.shape[2:]),D)
        def loss(p,d):
            lq,v=net(p,vo(d['p']),d['m']); l=jnp.take_along_axis(lq,d['a'][:,None],1)[:,0]; ra=jnp.exp(l-d['l']); return -jnp.minimum(ra*d['A'],jnp.clip(ra,.8,1.2)*d['A']).mean()+.5*((v-d['G'])**2).mean()+c['ent']*(jnp.exp(lq)*lq).sum(-1).mean()
        def mb(z,i): p,o=z; gr=jax.grad(loss)(p,jax.tree.map(lambda x:x[i],F)); u,o=tx.update(gr,o); return (optax.apply_updates(p,u),o),0
        idx=jax.vmap(lambda k:R.permutation(k,N*T).reshape(c['nm'],-1))(R.split(k1,c['ep'])).reshape(-1,N*T//c['nm']); (pp,op),_=lax.scan(mb,(pp,op),idx); return (pp,op,s,cnt),D['r'].mean()
    @jax.jit
    def ev(pp,k):
        k0,k1=R.split(k); s=fresh(k0)
        def f(z,k): s,dn,R_=z; l,_=net(pp,vo(s[0]),mm(s[1],s[2])); s,_,_,tr,td=envstep(s,R.categorical(k,l)); return (s,dn|td,R_+tr*~dn),0
        return lax.scan(f,(s,jnp.zeros(N,bool),jnp.zeros(N)),R.split(k1,100))[0][2].mean()
    k=R.key(c['seed']+100); k,a,b=R.split(k,3); pp=init(a); st=(pp,tx.init(pp),fresh(b),jnp.zeros(64)); t0=time.time(); cur=[]
    for i in range(nu):
        k,a=R.split(k); st,r=upd(st,a)
        if (i+1)%(nu//10)==0: k,a=R.split(k); cur.append(round(float(np.mean([ev(st[0],q) for q in R.split(a,4)])),3)); print(i+1,'true return',cur[-1],round(time.time()-t0),flush=True)
    print(json.dumps(dict(c,curve=cur,final=cur[-1],sec=round(time.time()-t0))),file=open('geo.jsonl','a'))
