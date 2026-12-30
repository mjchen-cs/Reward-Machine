import sys,json,time,os
H_=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(H_,'noise.jsonl')
import numpy as np, jax, jax.numpy as jnp, optax
from jax import random as R, lax
D=np.load(os.path.join(H_,'off.npz'))
def orth(k,i,o): return dict(w=jax.nn.initializers.orthogonal()(k,(i,o)),b=jnp.zeros(o))
def uni(k,i,o): a,b=R.split(k); s=1/np.sqrt(i); return dict(w=R.uniform(a,(i,o),minval=-s,maxval=s),b=R.uniform(b,(o,),minval=-s,maxval=s))
app=lambda p,x:x@p['w']+p['b']
def main(c):
    task=c['task']; NX=jnp.array(D[task+'_nx'][c['map']]); EV=jnp.array(D[task+'_ev'][c['map']]); I0=int(D[task+'_i'][c['map']])
    lab=jnp.array(dict(abcd=[0,1,2,3,4],mail=[5,6,7,4],coffee=[5,7,4])[task]); nl=len(lab); T=c['T'] or (1000 if task=='abcd' else 500)
    SEQ=jnp.array(['abcd'.index(x) for x in c['seq']]); K=len(c['seq']); nU=dict(abcd=K+2,mail=6,coffee=4)[task]; H=c['cell']; N=64; Tn=512; mode=c['mode']; full=c['full']  # full: memory sees position, labels, last reward/action
    def rmstep(u,e):  # u: progress id; last two = accept, reject
        if task=='abcd':
            nxt=jnp.where((u<K)&e[SEQ[jnp.clip(u,0,K-1)]],u+1,u); acc=nxt==K; return jnp.where(e[4],K+1,nxt),acc&~e[4],e[4]
        co=(u&1)|e[5]; ma=((u>>1)&1)|e[6] if task=='mail' else 1; v=co+2*ma if task=='mail' else co
        good=(co&ma&e[7]).astype(bool)&~e[4]
        if task=='mail': return jnp.where(e[4],5,jnp.where(good,4,v)),good,e[4]
        return jnp.where(e[4],3,jnp.where(good,2,v)),good,e[4]
    def EV_any(e,u): return e[jnp.clip(u,0,3)]
    NZ=jnp.array(dict(abcd=[0],mail=[5] if c['nzc'] else [5,6],coffee=[5])[task]); PR=jnp.array([1/108,1/108,1/108,1/108,1/108,2/108,1/108,1/108])[NZ]; q=c['qpost']; cf=q*(1-PR)/(PR+q-2*q*PR) if q>0 else c['conf']  # qpost: the paper's 'sensor confidence' = posterior after a detection
    def sense(k,ev): # sensitivity = specificity = conf, independent each step, only on the noisy sensors
        fl=R.uniform(k,ev.shape[:-1]+(NZ.shape[0],))>cf; return ev.at[...,NZ].set(ev[...,NZ]^fl)
    def post(obs): # P(proposition true | sensor output), Bayes with the paper's priors
        o=obs[...,NZ]; a=jnp.where(o,cf*PR,(1-cf)*PR); return a/(a+jnp.where(o,(1-cf)*(1-PR),cf*(1-PR)))
    TERM=jnp.arange(nU)>=nU-2
    combos=jnp.array([[(i>>j)&1 for j in range(NZ.shape[0])] for i in range(1<<NZ.shape[0])],bool)
    def belief(b,obs): # b: (nU,), obs: (8,) noisy event vector -> next belief, as in the paper's probabilistic RM transitioner
        q=post(obs); P=jnp.prod(jnp.where(combos,q,1-q),-1)
        def one(cb): e=obs.at[NZ].set(cb); un=jax.vmap(lambda u:rmstep(u,e)[0])(jnp.arange(nU)); un=jnp.where(TERM,jnp.arange(nU),un); return jax.nn.one_hot(un,nU)  # (nU,nU)
        M=(jax.vmap(one)(combos)*P[:,None,None]).sum(0); return b@M
    pot=dict(abcd=jnp.array([u+2. for u in range(K+1)]+[0.]),mail=jnp.array([4.,5,5,5,6,0]),coffee=jnp.array([2.,3,4,0]))[task]
    HL=c['hl']; B_=nl+1; NM=B_**HL if mode=='hist' else 1<<nl; dg=B_**jnp.arange(HL); CS=min(108*NM,1<<22)
    def push(ms,ev): # history of the last 4 different labels
        l=ev[...,lab]; j=jnp.where(l.any(-1),l.argmax(-1)+1,0); return jnp.where((j>0)&(j!=ms%B_),(ms%B_**(HL-1))*B_+j,ms)
    ns=108; inm=(108+nl+5) if full else nl
    def init(k):
        k=R.split(k,9); x=108+(nU if mode=='rm' else HL*B_ if mode=='hist' else H); p={}
        if mode=='lstm': p['l']=uni(k[0],inm+H,4*H)
        d=[x,64,64,64,64]; p['f']=[orth(q,a,b) for q,a,b in zip(k[1:5],d[:-1],d[1:])]; p['a']=uni(k[5],64,4); p['v']=uni(k[6],64,1); return p
    def net(p,pos,l,u,e,h):
        x=jax.nn.one_hot(pos,108)
        if mode=='hist': y=jnp.concatenate([x,jax.nn.one_hot(u[...,None]//dg%B_,B_).reshape(u.shape+(HL*B_,))],-1)
        elif mode=='rm': y=jnp.concatenate([x,u],-1)
        else:
            z=jnp.concatenate([x,l,e],-1) if full else l; hh,cc=jnp.split(h,2,-1)
            i,f,g,o=jnp.split(app(p['l'],jnp.concatenate([z,hh],-1)),4,-1); cc=jax.nn.sigmoid(f)*cc+jax.nn.sigmoid(i)*jnp.tanh(g); hh=jax.nn.sigmoid(o)*jnp.tanh(cc); h=jnp.concatenate([hh,cc],-1); y=jnp.concatenate([x,hh],-1)
        for q in p['f']: y=jax.nn.relu(app(q,y))
        return jax.nn.log_softmax(app(p['a'],y)),app(p['v'],y)[...,0],h
    tx=optax.chain(optax.clip_by_global_norm(.5),optax.adam(optax.linear_schedule(c['lr'],0,c['it']*c['ep']*(Tn//c['L']*64//max(1,c['mb']//c['L']))) if c['ann'] else c['lr'])); u0=int(rmstep(0,EV[I0])[0]); m0=int(push(jnp.array(0),EV[I0])) if mode=='hist' else int(sum(int(EV[I0][q])<<j for j,q in enumerate(lab)))
    w=1<<jnp.arange(nl); L0=EV[I0][lab].astype(jnp.float32)
    def roll(p,cr,k,cnt,dv):
        def f(cr,k):
            pos,u,t,h,e,ms,ret,b,lo=cr; k1,k2=R.split(k); inp=ms if mode=='hist' else b if mode=='rm' else u; lp,v,h2=net(p,pos,lo,inp,e,h); a=R.categorical(k1,lp); lpa=jnp.take_along_axis(lp,a[:,None],1)[:,0]
            p2=NX[pos,a]; ev=EV[p2]; u2,good,bad=jax.vmap(rmstep)(u,ev); r=good*1.-bad*1.
            ob=sense(k2,ev); seen=ob
            if c['est']: det,vis=dv; seen=ob.at[:,NZ].set(2*det[p2][:,NZ]>vis[p2][:,None])
            ms2=push(ms,seen) if mode=='hist' else ms|(seen[:,lab]*w).sum(-1); lo2=seen[:,lab].astype(jnp.float32)
            b2=jax.vmap(belief)(b,ob) if mode=='rm' else b
            rs=r+(b2@pot-b@pot if (mode=='rm' and not c['nsh']) else 0.)
            bon=c['bon']/jnp.sqrt(1.+cnt[(p2*NM+ms2)%CS])
            term=good|bad; tr=((t+1>=T)|((jnp.argmax(b2,-1)>=nU-2) if (c['bterm'] and mode=='rm') else False))&~term; d=term|tr; ret2=ret+r
            e2=jnp.concatenate([jax.nn.one_hot(a,4),r[:,None]],-1)*(1-d[:,None])
            out=dict(pos=pos,u=inp,lo=lo,p2=p2,ob=ob,e=e,h=h,a=a,l=lpa,v=v,r=rs+bon,term=term,tr=tr,suc=good,ret=jnp.where(d,ret2,0.),c=(p2*NM+ms2)%CS,nd=t==0)
            s=lambda x,y:jnp.where(d,x,y)
            B0=jax.nn.one_hot(u0,nU)
            return (s(I0,p2),s(u0,u2),s(0,t+1),h2*(1-d[:,None]),e2,s(m0,ms2),s(0.,ret2),jnp.where(d[:,None],B0,b2),jnp.where(d[:,None],L0,lo2)),out
        return lax.scan(f,cr,R.split(k,Tn))
    L=c['L']; S=Tn//L*N; B=max(1,c['mb']//L); seg=lambda x:x.reshape((Tn//L,L)+x.shape[1:]).swapaxes(1,2).reshape((S,L)+x.shape[2:])
    @jax.jit
    def upd(st,k):
        p,op,cr,cnt,dv=st; k0,k1=R.split(k); cr,o=roll(p,cr,k0,cnt,dv); cnt=cnt+jnp.bincount(o['c'].ravel(),length=CS)
        dv=(dv[0]+jax.ops.segment_sum(o.pop('ob').reshape(-1,8)*1.,o['p2'].ravel(),108),dv[1]+jnp.bincount(o.pop('p2').ravel(),length=108)*1.)
        vl=net(p,cr[0],cr[8],cr[5] if mode=='hist' else cr[7] if mode=='rm' else cr[1],cr[4],cr[3])[1]
        def g(z,x): nv,na=z; r,v,te,tr=x; d=te|tr; de=r+c['g']*jnp.where(te,0.,jnp.where(tr,v,nv))-v; A=de+c['g']*.95*na*(1-d); return (v,A),A
        _,A=lax.scan(g,(vl,jnp.zeros(N)),(o['r'],o['v'],o['term'],o['tr']),reverse=True); nd=(o['term']|o['tr']).sum()
        Dt=dict(o,A=(A-A.mean())/jnp.maximum(A.std()+1e-4,c['afl']),G=A+o['v']); suc,ret=o['suc'].sum()/jnp.maximum(nd,1),o['ret'].sum()/jnp.maximum(nd,1); Dt={q:seg(Dt[q]) for q in('pos','u','e','h','a','l','A','G','nd','lo')}
        def loss(p,d):
            d={q:x.swapaxes(0,1) for q,x in d.items()}
            if mode!='lstm': lp,v,_=net(p,d['pos'],None,d['u'],None,None)
            else:
                def f(h,x): lp,v,h=net(p,x['pos'],x['lo'],x['u'],x['e'],h*(1-x['nd'][:,None])); return h,(lp,v)
                _,(lp,v)=lax.scan(f,d['h'][0],d)
            l=jnp.take_along_axis(lp,d['a'][...,None],-1)[...,0]; ra=jnp.exp(l-d['l']); A=d['A']; H_=-(jnp.exp(lp)*lp).sum(-1).mean()
            return -jnp.minimum(ra*A,jnp.clip(ra,.8,1.2)*A).mean()+.5*jnp.clip((v-d['G'])**2,0,10).mean()-c['ent']*H_,H_
        def mb(z,i):
            p,op=z; (_,h),gr=jax.value_and_grad(loss,has_aux=True)(p,{q:x[i] for q,x in Dt.items()}); u,op=tx.update(gr,op); return (optax.apply_updates(p,u),op),h
        idx=jax.vmap(lambda k:R.permutation(k,S)[:S//B*B].reshape(-1,B))(R.split(k1,c['ep'])).reshape(-1,B)
        (p,op),h=lax.scan(mb,(p,op),idx); return (p,op,cr,cnt,dv),(ret,suc,h[-1],nd)
    k=R.key(c['seed']); k,a=R.split(k); p=init(a); z=lambda v:jnp.full(N,v)
    st=(p,tx.init(p),(z(I0),z(u0),z(0),jnp.zeros((N,2*H)),jnp.zeros((N,5)),z(m0),jnp.zeros(N),jnp.tile(jax.nn.one_hot(u0,nU),(N,1)),jnp.tile(L0,(N,1))),jnp.zeros(CS),(jnp.zeros((108,8)),jnp.zeros(108))); cur=[]; t=time.time()
    for i in range(c['it']):
        k,s=R.split(k); st,(ret,suc,h,nd)=upd(st,s); cur.append(round(float(suc),3))
        if i%25==24: print(i,cur[-1],float(ret),float(h),int(nd),round(time.time()-t),flush=True)
    print(json.dumps(dict(c,final=float(np.mean(cur[-10:])),curve=cur[::5],sec=time.time()-t)),file=open(OUT,'a'))
DEF=dict(nsh=0,seq='abcd',hl=4,qpost=0.,conf=1.,est=0,nzc=0,T=0,bterm=0,afl=0.,ann=0,task='mail',map=0,mode='lstm',full=0,cell=16,bon=0.,ent=.1,g=.99,lr=1.53e-4,L=512,mb=8192,ep=13,it=100,seed=0)
if __name__=='__main__':
    c=dict(DEF)
    for a in sys.argv[1:]: k,v=a.split('='); c[k]=type(DEF[k])(v)
    print(c); main(c)
