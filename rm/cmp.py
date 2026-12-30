# compare against the authors' environments: same start, same actions, same light sequence
import sys,os; exec(open('tables.py').read().split("T=TrafficEnv()")[0])
import numpy as np, json, random
import rm_wrappers
out={}
rng=random.Random(5)
for name,E,rm in(('Traffic',TrafficEnv,'f1'),('Kitchen',KitchenEnv,'k1')):
    ep=[]
    for e in range(120 if name=='Traffic' else 150):
        env=rm_wrappers.RewardMachineEnv(E(),[f'src/envs/rm_files/{rm}.txt']); o,_=env.reset(); b=env.env
        if name=='Traffic': init=[['green','yellow','red'].index(b.light_color)]
        else:
            init=[list(map(int,b.agent_pos)),int(b.agent_dir),[list(map(int,p)) for p in b.chore_poss],[c.color=='grey' for c in b.chores]]
        rec=dict(init=init,a=[],r=[],done=[],im=[int(np.dot(o['features']['image'].ravel().astype(np.int64),np.arange(147)**2))],rm=[o['rm-state'].tolist()],l=[])
        while True:
            if name=='Kitchen':  # biased walk that visits chores and doors
                p=tuple(b.agent_pos); fwd=tuple(b.front_pos)
                a=rng.choice([0,1,2,2,2,2]) if fwd!=(1,1) or all(c in b.events for c in 'abc') and rng.random()<.9 or rng.random()<.05 else rng.choice([0,1])
            else: a=rng.choice([0,0,0,1,1,1,2,3]) if rng.random()<.6 else (0 if (b.agent_dir==0)==(b.cake_pos[0]>b.agent_pos[0] and rng.random()<.9) else 2)
            o,r,te,tu,_=env.step(a); rec['a'].append(a); rec['r'].append(float(r)); rec['done'].append(bool(te or tu)); rec['im'].append(int(np.dot(o['features']['image'].ravel().astype(np.int64),np.arange(147)**2))); rec['rm'].append(o['rm-state'].tolist())
            if name=='Traffic': rec['l'].append(['green','yellow','red'].index(b.light_color))
            if te or tu: break
        ep.append(rec)
    out[name]=ep; print(name,len(ep),'mean ret',np.mean([sum(x['r']) for x in ep]),'max',max(sum(x['r']) for x in ep))
json.dump(out,open(os.path.join(H_,'cmp.json'),'w'))
