import numpy as np, jax, jax.numpy as jnp
from jax import random as R
D=np.load('tab.npz'); TR=jnp.array(D['tr']); BASE=jnp.array(D['base']); WH=jnp.array(D['where']); NX=jnp.array(D['nx'])
class Traffic:
    nA=4; nU=5; T=100   # u: 0..3, 4=terminal(all zeros)
    def reset(k): return dict(x=jnp.int32(2),d=jnp.int32(1),l=jnp.where(R.uniform(k)>.7,0,2),u=jnp.int32(0),t=jnp.int32(0))
    def obs(s): return TR[s['x'],s['d'],s['l']]
    def step(s,a,k):
        r=R.uniform(k); l=s['l']
        l=jnp.where(l==0,jnp.where(r>.8,1,0),jnp.where(l==1,2,jnp.where(r>.7,0,2)))
        dx=jnp.where(s['d']==0,1,-1); mv=jnp.where(a==0,dx,jnp.where(a==1,-dx,0)); x=jnp.clip(s['x']+mv,1,11)
        d=jnp.where(a==2,1-s['d'],s['d']); goal=(mv!=0)&(s['x']+mv==1)
        c=x==11; tt=x==1; red=(x==6)&(l==2); u=s['u']
        u2=jnp.select([u==0,u==1,u==2,u==3],[jnp.where(red,2,jnp.where(c,1,0)),jnp.where(red,3,jnp.where(tt,4,1)),jnp.where(c,3,2),jnp.where(tt,4,3)],u)
        rew=jnp.where((u==0)&(u2==1),1.,0)+jnp.where((u==1)&(u2==4),1.,0)+jnp.where((u==2)&(u2==3),1.,0)-jnp.where((u==3)&(u2==4),1.,0)
        t=s['t']+1; done=goal|(u2==4)|(t>=100)
        return dict(x=x,d=d,l=l,u=u2,t=t),rew,done
    def rm(s): return jax.nn.one_hot(s['u'],5)[:4]
    nUf=4
CEL=jnp.array([(x,y) for x in range(5,8) for y in range(1,8)]); COL=jnp.array([1,2,0]); MOVE=jnp.array([(1,0),(0,1),(-1,0),(0,-1)])
class Kitchen:
    nA=3; T=400; nUf=8
    def reset(k):
        a,b,c,d=R.split(k,4); ch=R.choice(a,21,(3,),replace=False); done=R.uniform(b,(3,))<1/3
        i=R.randint(c,(),1,21); return dict(p=jnp.stack([1+i//7,1+i%7]),d=R.randint(d,(),0,4),o=jnp.int32(0),ch=ch,dn=done,u=jnp.int32(0),t=jnp.int32(0))
    def obs(s):
        q=(s['p'][0],s['p'][1],s['d'],s['o']); b=BASE[q]; w=WH[q]
        for i in range(3):
            m=(w==s['ch'][i])[...,None]; b=jnp.where(m,jnp.stack([jnp.uint8(3),jnp.where(s['dn'][i],5,COL[i]).astype(jnp.uint8),jnp.uint8(0)]),b)
        return b
    def step(s,a,k):
        p=s['p']; fw=a==2
        op=fw&(s['d']==0)&(p[0]==3)&((p[1]==2)|(p[1]==4)|(p[1]==6))&(s['o']==0); o=jnp.where(op,1,s['o'])
        q=p+MOVE[s['d']]; isdoor=(q[0]==4)&((q[1]==2)|(q[1]==4)|(q[1]==6))
        free=(q[0]>=1)&(q[0]<=7)&(q[1]>=1)&(q[1]<=7)&((q[0]!=4)|(isdoor&(o==1)))
        p2=jnp.where(fw&free,q,p); d=jnp.where(a==0,(s['d']-1)%4,jnp.where(a==1,(s['d']+1)%4,s['d']))
        goal=fw&(q[0]==1)&(q[1]==1)
        on=(CEL[s['ch']]==p2).all(1); hit=on&fw; dn=s['dn']|hit|on
        pen=.05*op+.05*hit.sum()
        fin=(s['u']==7)&goal; e=dn[0]*1+dn[1]*2+dn[2]*4; u=NX[s['u'],e]; t=s['t']+1; done=goal|(t>=400)
        return dict(p=p2,d=d,o=o,ch=s['ch'],dn=dn,u=u,t=t), jnp.where(fin,1.,0.)-pen, done
    def rm(s): return jax.nn.one_hot(s['u'],8)
def _mkTS(Lr,flag):
    mid=(Lr+1)//2
    class TS:
        nA=4; nU=5; T=100; nUf=4
        def reset(k): return dict(x=jnp.int32(2),d=jnp.int32(1),l=jnp.where(R.uniform(k)>.7,0,2),u=jnp.int32(0),t=jnp.int32(0))
        def obs(s):
            o=jnp.zeros(147); o=o.at[s['x']].set(1.); o=o.at[40+s['d']].set(1.); o=o.at[45+s['l']].set(1.)
            if flag: o=o.at[50].set(((s['u']==2)|(s['u']==3)).astype(jnp.float32))
            return o
        def step(s,a,k):
            r=R.uniform(k); l=s['l']
            l=jnp.where(l==0,jnp.where(r>.8,1,0),jnp.where(l==1,2,jnp.where(r>.7,0,2)))
            dx=jnp.where(s['d']==0,1,-1); mv=jnp.where(a==0,dx,jnp.where(a==1,-dx,0)); x=jnp.clip(s['x']+mv,1,Lr)
            d=jnp.where(a==2,1-s['d'],s['d']); goal=(mv!=0)&(s['x']+mv==1)
            c=x==Lr; tt=x==1; red=(x==mid)&(l==2); u=s['u']
            u2=jnp.select([u==0,u==1,u==2,u==3],[jnp.where(red,2,jnp.where(c,1,0)),jnp.where(red,3,jnp.where(tt,4,1)),jnp.where(c,3,2),jnp.where(tt,4,3)],u)
            rew=jnp.where((u==0)&(u2==1),1.,0)+jnp.where((u==1)&(u2==4),1.,0)+jnp.where((u==2)&(u2==3),1.,0)-jnp.where((u==3)&(u2==4),1.,0)
            t=s['t']+1; done=goal|(u2==4)|(t>=100)
            return dict(x=x,d=d,l=l,u=u2,t=t),rew,done
        def rm(s): return jax.nn.one_hot(s['u'],5)[:4]
    return TS
for _L in (7,11,15,21):
    globals()[f'TS{_L}']=_mkTS(_L,0); globals()[f'TS{_L}f']=_mkTS(_L,1)
