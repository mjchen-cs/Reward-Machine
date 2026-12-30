"""Writes the per-seed appendix tables (tables_auto.tex) from the raw run logs."""
import json, os, sys, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rm')
ld = lambda f: [json.loads(l) for l in open(os.path.join(R, f)) if l.strip()]
NO0, RES, GEO0 = ld('noise.jsonl'), ld('res.jsonl'), ld('geo.jsonl')
def _dedupe(rows, key):
    out = {}
    for d in rows: out[key(d)] = d          # keep the last run of each configuration
    return list(out.values())
# evaluation runs only: maps 2-7 (maps 0-1 were for tuning) and seeds >= 1 (seed 0 = tuning/pilot), duplicates removed
NO = _dedupe([d for d in NO0 if d['map'] >= 2 and (d['seed'] >= 1 or not d.get('seq'))],
             lambda d: json.dumps({k: v for k, v in d.items() if k not in ('final', 'curve', 'sec')}, sort_keys=True))
GEO = [d for d in GEO0 if d['seed'] >= 1]
LSTM = [json.loads(l) for l in open(os.path.join(R, 'results-lstm.jsonl'))]
out = []
f2 = lambda x: f'{x:.2f}'.replace('-', '$-$')
def ms(v): v = np.asarray(v); return f'{v.mean():.2f} $\\pm$ {v.std(ddof=1) if len(v) > 1 else 0:.2f}'
# --- Traffic per seed
def ts(env, mode, shp=0): return sorted([d for d in RES if d['env'] == env and d['mode'] == mode and d['frames'] == 25e6 and d['tag'] in ('ts', 'tb') and (d.get('shp') or 0) == shp], key=lambda d: d['seed'])
rows = []
for L in (7, 11, 15, 21):
    for lab, env, mode, shp in [('RM agent', f'TS{L}', 'rm', 0), ('control, hidden', f'TS{L}', 'rnn', 0), ('control, visible', f'TS{L}f', 'rnn', 0), ('control, hidden + shaping', f'TS{L}', 'rnn', 1)]:
        d = ts(env, mode, shp)
        if not d: continue
        v = [x['final'] for x in d]
        rows.append(f"{L} & {lab} & {len(v)} & {' '.join(f'{x:.2f}' for x in v)} & {ms(v)} & {sum(x >= 1.8 for x in v)}/{len(v)} \\\\")
out.append(r"""\begin{table}[h]
\caption{\textbf{Simplified Traffic, every seed.} Final return (mean of the last 10 evaluations) after 25M steps. ``Escapes'' counts seeds with return $\geq 1.8$.}
\label{tab:app-traffic}
\begin{center}\begin{small}
\begin{tabular}{rlrp{6.2cm}cc}
\toprule
Length & Agent & $n$ & Final return per seed & Mean $\pm$ s.d. & Escapes \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# --- OfficeWorld sequence tasks per map
K = {2: 'ab', 3: 'abc', 4: 'abcd', 5: 'abcda', 6: 'abcdab', 8: 'abcdabcd'}
def seq(s, mode, nsh=0, hl=None):
    return [d for d in NO if d.get('seq') == s and d['mode'] == mode and ((mode == 'rm' and (d.get('nsh') or 0) == nsh) or (mode == 'hist' and d.get('hl') == hl and d.get('bon') == .03))]
rows = []
for k, s in K.items():
    for j, (lab, mode, nsh, hl) in enumerate([('RM + shaping', 'rm', 0, None), ('RM, no shaping', 'rm', 1, None), ('control, 4-label window', 'hist', 0, 4), (f'control, {k}-label window', 'hist', 0, k)]):
        if j == 3 and k == 4: continue
        d = seq(s, mode, nsh, hl)
        if not d: continue
        pm = [np.mean([x['final'] for x in d if x['map'] == m]) if any(x['map'] == m for x in d) else np.nan for m in range(2, 8)]
        seeds = sorted(set(x['seed'] for x in d))
        rows.append(f"{k} & {lab} & {len(seeds)} & " + ' & '.join('--' if np.isnan(p) else f'{p:.2f}' for p in pm) + f" & {np.mean([x['final'] for x in d]):.2f} \\\\")
    rows.append(r'\midrule')
out.append(r"""\begin{table}[h]
\caption{\textbf{OfficeWorld ordered-visit tasks, every evaluation map.} Success rate averaged over seeds for each map; the last column averages over all runs.}
\label{tab:app-office}
\begin{center}\begin{small}
\begin{tabular}{rlrccccccc}
\toprule
$k$ & Agent & seeds & map 2 & map 3 & map 4 & map 5 & map 6 & map 7 & mean \\
\midrule
""" + '\n'.join(rows[:-1]) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# --- Prob-IRM noise
rows = []
for task, tn in (('mail', 'CoffeeMail'), ('abcd', 'VisitABCD')):
    for conf in (1.0, .9, .8):
        for mode, lab in (('rm', 'RM (paper method)'), ('hist', 'simple control')):
            d = [x for x in NO if x['task'] == task and x['mode'] == mode and x.get('conf') == conf and not x.get('seq') and (x.get('bon') in (0., .03)) and x.get('est', 0) == 0 and not x.get('qpost')]
            if not d: continue
            v = [x['final'] for x in d]
            rows.append(f"{tn} & {conf} & {lab} & {len(v)} & {ms(v)} & {sum(x >= .9 for x in v)}/{len(v)} \\\\")
out.append(r"""\begin{table}[h]
\caption{\textbf{OfficeWorld under the stronger noise of our first runs.} Here the ``confidence'' is applied as per-step detector accuracy, which is about 100 times noisier than the paper's setting (\cref{app:noise}). Runs are maps $\times$ seeds.}
\label{tab:app-noise}
\begin{center}\begin{small}
\begin{tabular}{lcl rcc}
\toprule
Task & Accuracy & Agent & runs & Success (mean $\pm$ s.d.) & runs $\geq 0.9$ \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# --- LSTM premise
rows = []
for task, tn in (('mail', 'CoffeeMail'), ('abcd', 'VisitABCD')):
    d = sorted([x for x in LSTM if x['task'] == task], key=lambda x: x['map'])
    rows.append(f"{tn} & " + ' & '.join(f"{x['final']:.3f}" for x in d) + f" & {np.mean([x['final'] for x in d]):.3f} \\\\")
out.append(r"""\begin{table}[h]
\caption{\textbf{Prob-IRM premise check.} The paper's LSTM baseline after 500 updates on each evaluation map (one seed, RTX 5090).}
\label{tab:app-lstm}
\begin{center}\begin{small}
\begin{tabular}{lccccccc}
\toprule
Task & map 2 & map 3 & map 4 & map 5 & map 6 & map 7 & mean \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# --- GeoGrid coverage and J_E
kept = [('k0', 0), ('k0p01', 2), ('k0p05', 9), ('k0p25', 45), ('k1', 179)]
rows = []
for t, n in kept:
    for bon in (.3, 0.):
        d = sorted([x for x in GEO if x['task'] == 0 and x['pkl'].startswith('rm_lab' + t + '_') and x['bon'] == bon], key=lambda x: x['seed'])
        if not d: continue
        rows.append(f"{n} & {'on' if bon else 'off'} & {' '.join(f2(x['final']) for x in d)} & {ms([x['final'] for x in d])} \\\\")
out.append(r"""\begin{table}[h]
\caption{\textbf{GeoGrid Sequence coverage sweep, every seed.} Successful trajectories kept for training the reward model (of 179), with the count bonus on or off.}
\label{tab:app-cov}
\begin{center}\begin{small}
\begin{tabular}{rclc}
\toprule
Successes kept & Count bonus & Final success per seed & Mean $\pm$ s.d. \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
rows = []
for t, tn in enumerate(['Sequence', 'Loop', 'Logic', 'Safety']):
    for zr, lab in ((1, r'$J_E$ (reward zeroed)'), (0, 'control')):
        d = sorted([x for x in GEO if x['task'] == t and x['pkl'].startswith('rm_labw20_') and x['bon'] == .3 and (x.get('zr') or 0) == zr and x['rew'] == 'learned'], key=lambda x: x['seed'])
        if not d: continue
        rows.append(f"{tn} & {lab} & {' '.join(f2(x['final']) for x in d)} & {ms([x['final'] for x in d])} \\\\")
out.append(r"""\begin{table}[h]
\caption{\textbf{GeoGrid exploration bias $J_E$ and control, every seed.} Seed 0 was used for tuning and appears only where it was part of a pre-registered evaluation.}
\label{tab:app-je}
\begin{center}\begin{small}
\begin{tabular}{llp{6.5cm}c}
\toprule
Task & Agent & Final return per seed & Mean $\pm$ s.d. \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
open('tables_auto.tex', 'w').write('\n\n'.join(out) + '\n')
print('ok')

# ===== additional appendix tables =====
RMR = [json.loads(l) for l in open(os.path.join(R, 'results-rm.jsonl'))]
out2 = []
rows = []
for d in RMR:
    if d['seeds'] != [0]: continue
    c = d['c']; rows.append(f"{d['env']} & {c['L']} & {c['ent']} & {'on' if c['advn'] else 'off'} & {d['final'][0]:.3f} \\\\")
out2.append(r"""\begin{table}[h]
\caption{\textbf{Noisy-RM control: tuning grid on seed 0.} Segment length, entropy coefficient and advantage normalisation; final return after training. The selected configurations (Traffic: 32, 0.03, on; Kitchen: 32, 0.03, off) were then frozen.}
\label{tab:app-tune-nrm}
\begin{center}\begin{small}
\begin{tabular}{lcccc}
\toprule
Environment & Segment length & Entropy & Adv.\ norm. & Final return (seed 0) \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
rows = []
for d in RMR:
    if d['seeds'] == [0]: continue
    lab = {'rnn': 'paper baseline' if not d['c'] else 'simple control', 'tdm': 'TDM (paper method)' if not d['c'] else 'TDM with control hyperparameters'}[d['mode']]
    rows.append(f"{d['env']} & {lab} & {' '.join(f'{x:.3f}' for x in d['final'])} & {ms(d['final'])} \\\\")
out2.append(r"""\begin{table}[h]
\caption{\textbf{Noisy-RM re-examination, every seed} (seeds 1--5). The last row of each block applies the control's hyperparameters to TDM, which does not improve it.}
\label{tab:app-nrm}
\begin{center}\begin{small}
\begin{tabular}{llcc}
\toprule
Environment & Agent & Final return per seed & Mean $\pm$ s.d. \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# OfficeWorld re-examination per map
rows = []
for task, tn in (('mail', 'CoffeeMail'), ('abcd', 'VisitABCD')):
    for lab, get in [('LSTM (paper baseline)', lambda m: [x['final'] for x in LSTM if x['task'] == task and x['map'] == m]),
                     ('simple control', lambda m: [x['final'] for x in NO if x['task'] == task and x['mode'] == 'hist' and x.get('conf') == 1.0 and not x.get('seq') and x['map'] == m and x.get('est', 0) == 0]),
                     ('RM (paper method)', lambda m: [x['final'] for x in NO if x['task'] == task and x['mode'] == 'rm' and x.get('conf') == 1.0 and not x.get('seq') and x['map'] == m and x.get('est', 0) == 0])]:
        v = [np.mean(get(m)) if get(m) else np.nan for m in range(2, 8)]
        rows.append(f"{tn} & {lab} & " + ' & '.join('--' if np.isnan(x) else f'{x:.3f}' for x in v) + f" & {np.nanmean(v):.3f} \\\\")
out2.append(r"""\begin{table}[h]
\caption{\textbf{Prob-IRM re-examination, every evaluation map} (noise-free labels).}
\label{tab:app-office-recheck}
\begin{center}\begin{small}
\begin{tabular}{llccccccc}
\toprule
Task & Agent & map 2 & map 3 & map 4 & map 5 & map 6 & map 7 & mean \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# OfficeWorld tuning history
T3 = [json.loads(l) for l in open(os.path.join(R, 'off_tune3.jsonl'))]
rows = []
for i, d in enumerate(T3):
    if d['mode'] != 'hist': continue
    rows.append(f"{i+1} & {d['task'].replace('mail','CoffeeMail').replace('abcd','VisitABCD')} & {d['map']} & {d['lr']:g} & {d['L']} & {d['mb']} & {d['ep']} & {d['bon']} & {d.get('ann') or 0} & {d.get('afl') if d.get('afl') is not None else '--'} & {d['it']} & {d['final']:.2f} \\\\")
out2.append(r"""\begin{table}[h]
\caption{\textbf{OfficeWorld control: complete tuning history on maps 0 and 1}, in the order the runs were made. ``ann'': linear learning-rate decay; ``floor'': advantage standard-deviation floor. The final configuration (learning rate $10^{-3}$, segment length 1, minibatch 2048, 4 epochs, bonus 0.03, decay on, floor 0.1, 200 updates) was frozen before any evaluation map was used.}
\label{tab:app-tune-office}
\begin{center}\begin{small}
\begin{tabular}{rlrrrrrrrrrr}
\toprule
\# & Task & map & lr & seg.\ len. & minibatch & epochs & bonus & ann & floor & updates & final \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
# GeoGrid tuning on seed 0
rows = []
for d in GEO0:
    if d['seed'] != 0: continue
    rows.append(f"{['Sequence','Loop','Logic','Safety'][d['task']]} & {d['rew']} & {d['pkl'].replace('rm_lab','').replace('_0','')} & {d['bon']} & {d['lr']:g} & {d['ent']} & {d.get('nm','--')} & {d['T']} & {f2(d['final'])} \\\\")
out2.append(r"""\begin{table}[h]
\caption{\textbf{GCR control: runs on the tuning seed 0.} ``reward'': true RM reward or learned reward model; ``model'': reward-model variant (w20: positive weight cap 20; k$x$: fraction $x$ of successes kept). These runs selected the count bonus 0.3 and are excluded from all reported results.}
\label{tab:app-tune-geo}
\begin{center}\begin{small}
\begin{tabular}{llllllllr}
\toprule
Task & reward & model & bonus & lr & entropy & minibatches & seg.\ len. & final \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}\end{small}\end{center}
\end{table}""")
open('tables_auto2.tex', 'w').write('\n\n'.join(out2) + '\n')
print('ok2')
