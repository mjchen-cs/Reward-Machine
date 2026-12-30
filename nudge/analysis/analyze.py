import glob, os, json, re, sys
import numpy as np
import os
L = os.environ.get('N4_LOGS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'nudge', 'cpu', 'logs')); STEPS = 800000; W = 80000
def final(path, steps=STEPS):
    d = np.loadtxt(path, ndmin=2)
    if len(d) == 0 or d[-1, 0] < steps * 0.98: return None
    m = d[:, 0] > steps - W
    return float(d[m, 1].mean())
def table(prefix_fmt, envs, seeds):
    out = {}
    for e in envs:
        vals = [final(f'{L}/{prefix_fmt.format(e=e, s=s)}.txt') if os.path.exists(f'{L}/{prefix_fmt.format(e=e, s=s)}.txt') else None for s in seeds]
        out[e] = vals
    return out
if __name__ == '__main__':
    envs = ['getout', 'threefish', 'loot']
    print('PPO baseline', json.dumps(table('ppo_{e}_s{s}', envs, [1, 2, 3, 4, 5])))
    # tuning
    for e in envs:
        rows = []
        for f in sorted(glob.glob(f'{L}/ctrl_{e}_*_s0.txt')):
            rows.append((final(f), os.path.basename(f)[:-4]))
        rows = [r for r in rows if r[0] is not None]
        rows.sort(reverse=True)
        print('TUNE', e, rows[:8])
