# Generates nudge_auto.tex (per-seed table) and nudge_macros.tex (rows of the main table) from the released logs.
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze import final
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'nudge'); L = os.path.join(B, 'cpu', 'logs'); S = [1, 2, 3, 4, 5]
EXTRA = os.path.join(B, 'gpu')  # Loot runs on the GPU (logs/, zeroshot.jsonl)
def fin(tag):
    for d in (L, EXTRA + '/logs'):
        p = f'{d}/{tag}.txt'
        if os.path.exists(p):
            v = final(p)
            if v is not None: return v
    return None
zs = {}
for f in [os.path.join(B, 'cpu', 'zeroshot.jsonl'), EXTRA + '/zeroshot.jsonl']:
    if os.path.exists(f):
        for l in open(f):
            d = json.loads(l); zs[d['tag']] = d['mean']
CT = dict(getout='ctrl_getout_sets_lr3e-4_e1', threefish='ctrl_threefish_mlp_lr3e-4_e1', loot='ctrl_loot_mlp_lr3e-4_e0')
rows = []
def mean(v):
    v = [x for x in v if x is not None]; return (sum(v) / len(v), len(v)) if v else (None, 0)
res = {}
for e, name in [('getout', 'GetOut'), ('threefish', '3Fishes'), ('loot', 'Loot')]:
    b = [fin(f'ppo_{e}_s{s}') for s in S]; c = [fin(f'{CT[e]}_s{s}') for s in S]; n = [fin(f'logic_{e}_s{s}') for s in S]
    res[name] = (b, c, n)
for e, name, tr in [('getoutplus', 'GetOut+', 'getout'), ('lootcolor', 'Loot-C', 'loot')]:
    b = [zs.get(f'ppo_{e}_s{s}') for s in S]; c = [zs.get(f'{CT[tr]}_s{s}_{e}') for s in S]; n = [zs.get(f'logic_{e}_s{s}') for s in S]
    res[name] = (b, c, n)
f2 = lambda x: '--' if x is None else ('$%.2f$' % x if x < 0 else '%.2f' % x)
out = []
out.append('\\begin{table}[h]\n\\caption{\\textbf{NUDGE re-examination, per seed} (seeds 1--5). Training environments: mean return of episodes ending in the last 80k of 800k steps. GetOut+ and Loot-C: zero-shot mean over 50 episodes of the agent trained on GetOut or Loot.}\n\\label{tab:app-nudge-seeds}\n\\vskip 0.05in\\begin{center}\\begin{small}\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{llrrrrrr}\n\\toprule\nEnv. & Agent & s1 & s2 & s3 & s4 & s5 & mean\\\\\n\\midrule')
summary = {}
for name, (b, c, n) in res.items():
    for lab, v in [('Neural PPO', b), ('Control', c), ('NUDGE', n)]:
        m, k = mean(v)
        out.append(f'{name} & {lab} & ' + ' & '.join(f2(x) for x in v) + f' & {f2(m)}\\\\')
    out.append('\\midrule')
    summary[name] = tuple(mean(v)[0] for v in (b, c, n))
out[-1] = '\\bottomrule\n\\end{tabular}\\end{small}\\end{center}\\vskip -0.1in\n\\end{table}'
open('nudge_auto.tex', 'w').write(('\n'.join(out) + '\n').replace(' & --', ' & \\PH{TBD}'))
json.dump(summary, open('summary.json', 'w'))
for k, (b, c, n) in summary.items():
    r = None if (n is None or b is None or c is None or n == b) else (c - b) / (n - b)
    print(k, b, c, n, r)

# ---- macros for the main table ----
PAPER = {'GetOut': 22.0, '3Fishes': 0.0, 'Loot': 5.6, 'GetOut+': 3.60, 'Loot-C': 5.63}
rows = []; ratios = []; flagged = False
for i, name in enumerate(['GetOut', '3Fishes', 'Loot', 'GetOut+', 'Loot-C']):
    b, c, n = summary[name]
    fmt = lambda x: ('$%.2f$' % x) if x < 0 else ('%.2f' % x)
    first = ('\\multirow{5}{*}{NUDGE}' if i == 0 else '')
    if n is None:
        flagged = True
        rows.append(f'{first} & {name} & {fmt(b)} & {fmt(c)} & \\PH{{TBD}} & \\PH{{TBD}} \\\\')
        continue
    r = (c - b) / (n - b); ratios.append(r)
    shade = '\\cellcolor{cbest}' if r >= 0.5 else ''
    cell = lambda x: shade + fmt(x)
    rows.append(f'{first} & {shade}{name} & {cell(b)} & {cell(c)} & {cell(n)} & {cell(r)} \\\\')
avg = sum(ratios) / len(ratios); avgc = sum(min(r, 1) for r in ratios) / len(ratios)
mac = '\\newcommand{\\NUDGEROWS}{' + '\n'.join(rows) + '}\n'
if flagged:
    mac += '\\newcommand{\\NUDGEAVG}{NUDGE average \\PH{TBD} (capped at 1: \\PH{TBD}); over the %d finished targets %.2f (%.2f capped). \\PH{TBD}: our NUDGE runs on Loot are still running.}\n' % (len(ratios), avg, avgc)
else:
    mac += '\\newcommand{\\NUDGEAVG}{NUDGE average %.2f (%.2f with values capped at 1).}\n' % (avg, avgc)
open('nudge_macros.tex', 'w').write(mac)
print('ratios', [round(r, 2) for r in ratios], 'avg', round(avg, 2), 'capped', round(avgc, 2))
