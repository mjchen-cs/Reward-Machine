import json,sys; sys.path.insert(0,'.')
from envs import *
import envs
out=json.load(open('cmp.json')); W=np.arange(147)**2
h=lambda im:int(np.dot(np.array(im).ravel().astype(np.int64),W))
for name,E in(('Traffic',Traffic),('Kitchen',Kitchen)):
    st=jax.jit(E.step); ob=jax.jit(E.obs); bad=dict(im=0,r=0,done=0,rm=0); n=0; fins=0
    rp=[]
    for ep in out[name][:60]:
        k=jax.random.key(0); s=E.reset(k)
        if name=='Traffic': s['l']=jnp.int32(ep['init'][0])
        else:
            p,d,ch,dn=ep['init']; s['p']=jnp.array(p); s['d']=jnp.int32(d); s['ch']=jnp.array([(x-5)*7+y-1 for x,y in ch]); s['dn']=jnp.array(dn)
        bad['im']+=h(ob(s))!=ep['im'][0]
        for i,a in enumerate(ep['a']):
            if name=='Traffic':
                # choose a key giving the recorded light by overriding afterwards is invalid (event depends on light), so search keys
                for kk in range(200):
                    s2,r,dd=st(s,a,jax.random.key(kk))
                    if int(s2['l'])==ep['l'][i]: break
            else: s2,r,dd=st(s,a,k)
            s=s2; n+=1; bad['im']+=h(ob(s))!=ep['im'][i+1]; bad['r']+=abs(float(r)-ep['r'][i])>1e-5; bad['done']+=bool(dd)!=ep['done'][i]
            if not ep['done'][i]:
                q=np.array(E.rm(s)); g=np.array(ep['rm'][i+1]); rp.append((int(q.argmax()),int(g.argmax())))
        fins+=sum(ep['r'])>.5
    print(name,'steps',n,'mismatch',bad,'success eps',fins,'rm map',sorted(set(rp)))
