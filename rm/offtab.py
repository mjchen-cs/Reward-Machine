import sys; sys.path.insert(0,'../third_party/gym-subgoal-automata')
import numpy as np
from gym_subgoal_automata.envs.officeworld.officeworld_env import *
out={}
for name,E in(('abcd',OfficeWorldPatrolABCDEnv),('mail',OfficeWorldDeliverCoffeeAndMailEnv),('coffee',OfficeWorldDeliverCoffeeEnv)):
    nx=[];ev=[];ini=[]
    for seed in range(10):
        e=E(params=dict(generation='random',environment_seed=seed,hide_state_variables=True,num_plants=1)); e.reset()
        n=np.zeros((108,4),np.int32); v=np.zeros((108,8),bool)
        for x in range(12):
            for y in range(9):
                i=x*9+y
                for a in range(4):
                    t=[(x,y+1),(x,y-1),(x-1,y),(x+1,y)][a]
                    assert [GridWorldActions.UP,GridWorldActions.DOWN,GridWorldActions.LEFT,GridWorldActions.RIGHT]==[0,1,2,3]
                    n[i,a]=t[0]*9+t[1] if e._is_valid_movement((x,y),t) else i
                l=e.locations.get((x,y)); v[i]=[l=='a',l=='b',l=='c',l=='d',l=='n',(x,y) in e.coffee,(x,y)==e.mail,l=='g']
        nx.append(n);ev.append(v);ini.append(e.init_agent[0]*9+e.init_agent[1])
    out[name+'_nx']=np.array(nx);out[name+'_ev']=np.array(ev);out[name+'_i']=np.array(ini)
    # random policy success + reference rollouts for checking
    rng=np.random.default_rng(0); T=1000 if name=='abcd' else 500; suc=[]
    for seed in range(10):
        e=E(params=dict(generation='random',environment_seed=seed,hide_state_variables=True,num_plants=1)); s=0
        for ep in range(40):
            e.reset()
            for t in range(T):
                _,r,d,_,o=e.step(int(rng.integers(4)))
                if d: break
            s+=r>0
        suc.append(s/40)
    print(name,'random policy success per map',suc)
np.savez('off.npz',**out)
