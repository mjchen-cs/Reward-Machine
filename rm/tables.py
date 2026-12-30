import sys,os; H_=os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(H_,'..','third_party','reward-machines-noisy-environments')); sys.path.insert(0,'src')
import types; sys.modules['envs.zone_envs']=types.ModuleType('z'); m=types.ModuleType('c'); m.ColourEnv=type('ColourEnv',(),{}); sys.modules['envs.zone_envs.colour_env']=m
import numpy as np
from envs.minigrid.kitchen import KitchenEnv; from envs.minigrid.traffic import TrafficEnv
from minigrid.core.world_object import Floor
T=TrafficEnv(); T.reset()
tr=np.zeros((13,2,3,7,7,3),np.uint8)
for x in range(1,12):
    for di,d in enumerate((0,2)):
        for l,c in enumerate(('green','yellow','red')):
            T.agent_pos=(x,1); T.agent_dir=d; T.light.color=c; tr[x,di,l]=T.gen_obs()['image']
K=KitchenEnv(randomize_chores=True); K.reset()
cells=[(x,y) for x in range(5,8) for y in range(1,8)]
ks=[]; base=np.zeros((9,9,4,2,7,7,3),np.uint8); where=np.full((9,9,4,2,7,7),-1,np.int32)
for p in K.chore_poss: K.grid.set(*p,None)
for o in (0,1):
    for d in K.doors: d.is_open=bool(o); d.is_locked=not o
    for x in range(1,8):
        for y in range(1,8):
            if x==4 and not (o and y in (2,4,6)): continue
            for dr in range(4):
                K.agent_pos=(x,y); K.agent_dir=dr; b=K.gen_obs()['image']; base[x,y,dr,o]=b
                for ci,c in enumerate(cells):
                    K.grid.set(*c,Floor('red')); im=K.gen_obs()['image']; K.grid.set(*c,None)
                    w=(im!=b).any(-1); where[x,y,dr,o][w]=ci; assert w.sum()<=1
f=Floor('red').encode(); print('floor',f,[Floor(c).encode() for c in('green','blue','red','grey')], base.max(), (where>=0).sum())
np.savez(os.path.join(H_,'tab.npz'),tr=tr,base=base,where=where)
from reward_machines import RewardMachine
rm=RewardMachine('src/envs/rm_files/k1.txt'); nx=np.zeros((8,8),np.int32)
for u in range(8):
    for e in range(8):
        nx[u,e]=rm.get_next_state(u,''.join(c for i,c in enumerate('abc') if e>>i&1))[0]
print(nx); np.savez(os.path.join(H_,'tab.npz'),tr=tr,base=base,where=where,nx=nx)
