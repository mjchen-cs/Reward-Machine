import sys; sys.path.insert(0,'../third_party/gym-subgoal-automata'); import numpy as np
from gym_subgoal_automata.envs.officeworld.officeworld_env import *
D=np.load('off.npz'); rng=np.random.default_rng(1); bad=n=g=0
for name,E in(('abcd',OfficeWorldPatrolABCDEnv),('mail',OfficeWorldDeliverCoffeeAndMailEnv)):
    T=1000 if name=='abcd' else 500
    for m in range(10):
        e=E(params=dict(generation='random',environment_seed=m,hide_state_variables=True,num_plants=1)); NX,EV,I0=D[name+'_nx'][m],D[name+'_ev'][m],int(D[name+'_i'][m])
        def rm(u,ev):
            if name=='abcd':
                u2=u+1 if u<4 and ev[u] else u; return u2,(u2==4 and not ev[4]),bool(ev[4])
            c,M=(u&1)|int(ev[5]),((u>>1)&1)|int(ev[6]); return c+2*M,bool(c and M and ev[7] and not ev[4]),bool(ev[4])
        # greedy-ish data: random walk plus repeated actions
        for ep in range(12):
            e.reset(); p=I0; u=rm(0,EV[p])[0]; a=0
            for t in range(T):
                if rng.random()<.5: a=int(rng.integers(4))
                o,r,d,tr,info=e.step(a); p=NX[p,a]; u,good,dead=rm(u,EV[p]); n+=1
                bad+= (tuple(e.agent)!=(p//9,p%9)) or (r>0)!=good or bool(d)!=(good or dead) ; g+=good
                if d or good or dead: break
print('steps',n,'mismatches',bad,'successes seen',g, 'neg reward?',r)
