# stage 1: how well can task rewards be predicted from the offline data without the reward machine?
import sys,time,numpy as np,jax,jax.numpy as jnp,optax; sys.path.insert(0,'.')
from jax import random as R,lax
P='../third_party/ground-compose-reinforce/storage/grid-env/offline_rl/'
O=np.load(P+'obss.npz')['arr_0'].astype(np.uint8); Y=np.load(P+'labels.npz')['arr_0'].astype(np.int32)  # r,g,b,c,t
def rm(Y):
    N,T,_=Y.shape; rew=np.zeros((4,N,T),np.float32); term=np.zeros((4,N,T),np.float32)
    ev=Y@np.array([1,2,4,8,16]); r,g,b,c,t=[Y[...,i]==1 for i in range(5)]
    for task in range(4):
        u=np.zeros(N,int); dn=np.zeros(N,bool)
        for i in range(1,T):
            R_,G,B,C,Tt=r[:,i],g[:,i],b[:,i],c[:,i],t[:,i]; w=np.zeros(N); n=u.copy(); d=np.zeros(N,bool)
            if task<2:
                n=np.where((u==0)&R_&Tt,1,np.where((u==1)&G&Tt,2,u)); f=(u==2)&B&Tt; w[f]=1
                if task==1: n[f]=0
                else: d=f
            elif task==3:
                n=np.where((u==0)&R_&~Tt,1,np.where((u==1)&G&~Tt,2,u)); f=(u==2)&B&~Tt; w[f]=1; w[Tt]=-1; d=f|Tt
            else:
                # u encodes: 0 none,1 red tri,2 red circ,3 both red,4 blue tri,5 blue circ,6 both blue,7 green tri,8 green circ
                x=u.copy()
                bad=np.isin(u,(0,1,2))&(B|G)|np.isin(u,(3,4,5))&G
                n=np.select([(u==0)&R_&Tt,(u==0)&R_&C,(u==1)&R_&C,(u==2)&R_&Tt,(u==3)&B&Tt,(u==3)&B&C,(u==4)&B&C,(u==5)&B&Tt,(u==6)&G&Tt,(u==6)&G&C],[1,2,3,3,4,5,6,6,7,8],x)
                f=((u==7)&G&C)|((u==8)&G&Tt); w[f]=1; d=f|bad
            rew[task,:,i]=np.where(dn,0,w); term[task,:,i]=dn|d; u=np.where(dn,u,n); dn|=d
    return rew,term
rew,term=rm(Y); 
if __name__=='__main__':
    print('mean return in D',rew.sum(-1).mean(1),'max',rew.sum(-1).max(1),'n pos',(rew>0).sum((1,2)))
