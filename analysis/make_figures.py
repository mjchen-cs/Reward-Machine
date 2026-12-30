"""Builds every figure of the paper from the raw run logs (*.jsonl)."""
import json, sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rm'); O = sys.argv[2] if len(sys.argv) > 2 else 'figs'
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'legend.frameon': False, 'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .5})
C = dict(rm='#1f5fbf', rmns='#d1495b', ctrl='#4d4d4d', vis='#2e9e5b', shp='#e08e0b', base='#9467bd', je='#8c8c8c')
ld = lambda f: [json.loads(l) for l in open(os.path.join(R, f)) if l.strip()]
NO0, RES, GEO0, OFF = ld('noise.jsonl'), ld('res.jsonl'), ld('geo.jsonl'), ld('off.jsonl')
def _dedupe(rows, key):
    out = {}
    for d in rows: out[key(d)] = d          # keep the last run of each configuration
    return list(out.values())
# evaluation runs only: maps 2-7 (maps 0-1 were for tuning) and seeds >= 1 (seed 0 = tuning/pilot), duplicates removed
NO = _dedupe([d for d in NO0 if d['map'] >= 2 and (d['seed'] >= 1 or not d.get('seq'))],
             lambda d: json.dumps({k: v for k, v in d.items() if k not in ('final', 'curve', 'sec')}, sort_keys=True))
GEO = [d for d in GEO0 if d['seed'] >= 1]
LSTM = [json.loads(l) for l in open(os.environ.get('LSTMF', os.path.join(R, 'results-lstm.jsonl')))]
rng = np.random.default_rng(0)
def ci(a, B=2000):
    a = np.asarray(a, float)
    if a.ndim == 1: a = a[:, None]
    m = a.mean(0)
    if len(a) < 2: return m, m, m
    bs = a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    return m, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
def rs(r, n=60):
    r = np.asarray(r, float); return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r)
def band(ax, x, rows, col, lab, ls='-', mk=None):
    x = np.linspace(x[0], x[-1], 60); rows = [rs(r) for r in rows]
    m, lo, hi = ci(rows); ax.plot(x, m, ls, color=col, label=lab, lw=1.2, marker=mk, ms=3)
    ax.fill_between(x, lo, hi, color=col, alpha=.18, lw=0)
def save(f, n): f.savefig(os.path.join(O, n), bbox_inches='tight', pad_inches=.02); plt.close(f)
def seqrows(seq, mode, nsh=None, hl=None):
    out = []
    for d in NO:
        if d.get('seq') != seq or d['mode'] != mode: continue
        if mode == 'rm' and (d.get('nsh') or 0) != (nsh or 0): continue
        if mode == 'hist' and (d.get('hl') != hl or d.get('bon') != .03): continue
        out.append(d)
    return out
def ts(env, mode, shp=None, tag=('ts', 'tb')):
    return [d for d in RES if d['env'] == env and d['mode'] == mode and d['frames'] == 25e6 and d['tag'] in tag and (d.get('shp') or 0) == (shp or 0)]
K = {2: 'ab', 3: 'abc', 4: 'abcd', 5: 'abcda', 6: 'abcdab', 8: 'abcdabcd'}

# ---------- Fig: re-examination gap closed ----------
envs = ['Kitchen', 'Traffic', 'CoffeeMail', 'VisitABCD', 'Sequence', 'Loop', 'Safety', 'Logic']
gap = [.88, -.01, 1., 1., 1., .56, .67, 0.]; grp = [0, 0, 1, 1, 2, 2, 2, 2]
gc = ['#7a9cc6', '#e0a458', '#7fb685']
f, ax = plt.subplots(figsize=(3.3, 1.8))
ax.bar(range(8), [g if abs(g) > .02 else .015 for g in gap], color=[gc[g] for g in grp], width=.7, edgecolor='k', lw=.4)
for i, g in enumerate(gap): ax.text(i, max(g, 0) + .03, f'{g:.2f}', ha='center', fontsize=5.8)
ax.axhline(.5, color='k', ls='--', lw=.7); ax.text(1, .53, 'threshold', ha='center', fontsize=5.5)
for xx in (1.5, 3.5): ax.axvline(xx, color='k', lw=.4, alpha=.5)
ax.set_xticks(range(8)); ax.set_xticklabels(envs, rotation=30, ha='right'); ax.set_ylabel('fraction of gap closed')
for i, (n, a) in enumerate(zip(['Noisy RM\navg 0.43', 'Prob-IRM\navg 1.00', 'GCR\navg 0.56'], [.5, 2.5, 5.5])):
    ax.text(a, 1.12, n, ha='center', fontsize=6, color='k', linespacing=.95)
ax.set_ylim(-.1, 1.3); ax.set_yticks([0, .25, .5, .75, 1])
ax.grid(axis='x', visible=False); save(f, 'recheck_gap.pdf')

# ---------- Fig: OfficeWorld re-examination curves ----------
f, axs = plt.subplots(1, 2, figsize=(3.3, 1.45), sharey=True)
for ax, task, ttl in zip(axs, ['mail', 'abcd'], ['CoffeeMail', 'VisitABCD']):
    for mode, col, lab in [('rm', C['rm'], 'RM (paper method)'), ('hist', C['ctrl'], 'simple control'), ('lstm', C['base'], 'LSTM (paper baseline)')]:
        if mode == 'lstm': rows = [d['curve'] for d in LSTM if d['task'] == task]
        else: rows = [d['curve'] for d in NO if d['task'] == task and d['mode'] == mode and d.get('conf') == 1.0 and not d.get('seq') and d.get('est', 0) == 0]
        if not rows: continue
        band(ax, [0, 1], rows, col, lab)
    ax.set_title(ttl, fontsize=7.5); ax.set_xlabel('training progress')
axs[0].set_ylabel('success rate'); axs[1].legend(fontsize=5.8, loc='center right', handlelength=1.2)
save(f, 'recheck_office_curves.pdf')

# ---------- Fig: channel 1 (reward information) ----------
f, axs = plt.subplots(1, 2, figsize=(6.75, 1.7), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax = axs[0]
kept = {'k0': 0, 'k0p01': 2, 'k0p05': 9, 'k0p25': 45, 'k1': 179}
xs, mb, mn = [], [], []
for t, n in kept.items():
    b = [d['final'] for d in GEO if d['task'] == 0 and d['pkl'].startswith('rm_lab' + t + '_') and d['bon'] == .3]
    xs.append(n); mb.append(b)
xp = [max(x, .7) for x in xs]
m = [np.mean(b) for b in mb]; ax.plot(xp, m, 'o-', color=C['ctrl'], lw=1.2, ms=3.5, label='control, count bonus on')
for x, b in zip(xp, mb): ax.scatter([x] * len(b), b, s=6, color=C['ctrl'], alpha=.35, lw=0)
nb = {n: [d['final'] for d in GEO if d['task'] == 0 and d['pkl'].startswith('rm_lab' + t + '_') and d['bon'] == 0] for t, n in kept.items()}
xx = [max(n, .7) for n in nb if nb[n]]; ax.plot(xx, [np.mean(nb[n]) for n in nb if nb[n]], 's--', color=C['rmns'], ms=3.5, lw=1.2, label='control, count bonus off')
ax.axhline(.72, color=C['je'], ls=':', lw=1); ax.text(180, .75, r'$J_E$', ha='right', fontsize=7, color=C['je'])
ax.set_xscale('log'); ax.set_xticks(xp); ax.set_xticklabels(['0', '2', '9', '45', '179']); ax.minorticks_off()
ax.set_xlabel('successful offline trajectories kept ($n_s$)'); ax.set_ylabel('success (Sequence)'); ax.set_ylim(-.05, 1.08); ax.legend(fontsize=6, loc='lower right', bbox_to_anchor=(1, .12))
ax.set_title('(a) Coverage sweep', fontsize=7.5, loc='left')
ax = axs[1]
tasks = ['Sequence', 'Loop', 'Logic', 'Safety']; je = [.72, .94, .01, -.97]; ctl = [1., 3.01, .08, .63]; sym = [1., 5.36, .94, 1.]
# normalise by symbolic return so tasks share an axis
x = np.arange(4); w = .26
ax.bar(x - w, np.array(je) / np.array(sym), w, color=C['je'], label=r'$J_E$ (bias only)', edgecolor='k', lw=.4)
ax.bar(x, np.array(ctl) / np.array(sym), w, color=C['ctrl'], label='control (offline reward + bias)', edgecolor='k', lw=.4)
ax.bar(x + w, np.ones(4), w, color=C['rm'], label='symbolic method', edgecolor='k', lw=.4)
ax.axhline(0, color='k', lw=.6); ax.set_xticks(x); ax.set_xticklabels(tasks); ax.set_ylabel('return / symbolic return')
ax.legend(fontsize=5.8, ncol=1, loc='lower left'); ax.grid(axis='x', visible=False); ax.set_ylim(-1.1, 1.15)
ax.set_title('(b) Exploration bias vs. offline reward', fontsize=7.5, loc='left')
save(f, 'channel_reward.pdf')

# ---------- Fig: channel 3 (progress signal) ----------
f, axs = plt.subplots(1, 3, figsize=(6.75, 1.65), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axs[0]
for nsh, col, lab, mk in [(0, C['rm'], 'RM + shaping', 'o'), (1, C['rmns'], 'RM, no shaping', 's')]:
    ks, rows = [], []
    for k, s in K.items():
        r = [d['final'] for d in seqrows(s, 'rm', nsh)]
        if r: ks.append(k); rows.append(r)
    m = [np.mean(r) for r in rows]; lo = [ci(r)[1][0] for r in rows]; hi = [ci(r)[2][0] for r in rows]
    ax.plot(ks, m, '-', marker=mk, color=col, ms=3.5, lw=1.2, label=lab); ax.fill_between(ks, lo, hi, color=col, alpha=.18, lw=0)
ks, rows = [], []
for k in (4, 6, 8):
    r = [d['final'] for d in seqrows(K[k], 'hist', hl=4)]; ks.append(k); rows.append(r)
ax.plot(ks, [np.mean(r) for r in rows], '^--', color=C['ctrl'], ms=3.5, lw=1.2, label='control (4-label window)')
ax.set_xlabel('number of subgoals $k$'); ax.set_ylabel('success rate'); ax.set_xticks([2, 3, 4, 5, 6, 8]); ax.set_ylim(-.05, 1.08)
ax.set_title('(a) Final success vs. task length', fontsize=7.5, loc='left')
for ax, k in zip(axs[1:], (4, 8)):
    for rows, col, lab in [(seqrows(K[k], 'rm', 0), C['rm'], 'RM + shaping'), (seqrows(K[k], 'rm', 1), C['rmns'], 'RM, no shaping'), (seqrows(K[k], 'hist', hl=4), C['ctrl'], 'control')]:
        c = [d['curve'] for d in rows]; L = min(map(len, c)); band(ax, np.linspace(0, 1, L), c, col, lab)
    ax.set_title(f'({"b" if k == 4 else "c"}) Learning curves, $k={k}$', fontsize=7.5, loc='left'); ax.set_xlabel('training progress'); ax.set_ylim(-.05, 1.08)
axs[1].set_ylabel('success rate')
h, l = axs[0].get_legend_handles_labels(); axs[1].legend(h, l, fontsize=5.8, loc='center right', bbox_to_anchor=(1.02, .55))
save(f, 'channel_progress.pdf')

# ---------- Fig: channel 2 (state information) ----------
f, axs = plt.subplots(1, 2, figsize=(6.75, 1.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]; Ls = [7, 11, 15, 21]
for env, mode, col, lab, mk, dx in [('TS', 'rm', C['rm'], 'RM agent', 'o', -.35), ('TS', 'rnn', C['ctrl'], 'control, event hidden', 's', 0), ('TSf', 'rnn', C['vis'], 'control, event visible', '^', .35)]:
    xs, ms = [], []
    for L in Ls:
        e = f'TS{L}' + ('f' if env == 'TSf' else '')
        v = [d['final'] for d in ts(e, mode)] + ([d['final'] for d in ts(e, mode, tag=('sd',))] if False else [])
        if not v: continue
        xs.append(L); ms.append(np.mean(v)); ax.scatter(np.full(len(v), L + dx) + rng.normal(0, .08, len(v)), v, s=7, color=col, alpha=.45, lw=0)
    ax.plot(np.array(xs) + dx, ms, '-', marker=mk, color=col, ms=3.5, lw=1.2, label=lab)
ax.set_xticks(Ls); ax.set_xlabel('road length'); ax.set_ylabel('final return'); ax.set_ylim(.7, 2.12); ax.legend(fontsize=6, loc='lower left')
ax.set_title('(a) Final return vs. road length', fontsize=7.5, loc='left')
ax = axs[1]
for rows, col, lab in [(ts('TS21', 'rm'), C['rm'], 'RM agent'), (ts('TS21f', 'rnn'), C['vis'], 'control, event visible'), (ts('TS21', 'rnn', 1), C['shp'], 'control, hidden + shaping'), (ts('TS21', 'rnn'), C['ctrl'], 'control, event hidden')]:
    c = [d['curve'] for d in rows]; L = min(map(len, c)); band(ax, np.linspace(0, 25, L), c, col, lab + f' ($n={len(c)}$)')
ax.set_xlabel('environment steps (M)'); ax.set_ylabel('return'); ax.legend(fontsize=5.8, loc='upper left', bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(-.05, 2.12)
ax.set_title('(b) Learning curves, road length 21', fontsize=7.5, loc='left')
save(f, 'channel_state.pdf')

# ---------- Appendix figures ----------
# Traffic curves at every length
f, axs = plt.subplots(1, 4, figsize=(6.75, 1.5), sharey=True)
for ax, L in zip(axs, Ls):
    for rows, col, lab in [(ts(f'TS{L}', 'rm'), C['rm'], 'RM agent'), (ts(f'TS{L}f', 'rnn'), C['vis'], 'visible'), (ts(f'TS{L}', 'rnn'), C['ctrl'], 'hidden')]:
        c = [d['curve'] for d in rows]
        if not c: continue
        n = min(map(len, c)); band(ax, np.linspace(0, 25, n), c, col, lab)
    ax.set_title(f'road length {L}', fontsize=7.5); ax.set_xlabel('steps (M)')
axs[0].set_ylabel('return'); axs[0].legend(fontsize=6, loc='lower right'); save(f, 'app_traffic_all.pdf')
# Per-seed curves L21 hidden+shaping
f, ax = plt.subplots(figsize=(3.3, 1.6))
for d in ts('TS21', 'rnn', 1): c = d['curve']; ax.plot(np.linspace(0, 25, len(c)), c, color=C['shp'], lw=.7, alpha=.7)
for d in ts('TS21', 'rnn'): c = d['curve']; ax.plot(np.linspace(0, 25, len(c)), c, color=C['ctrl'], lw=.7, alpha=.7, ls='--')
ax.set_xlabel('environment steps (M)'); ax.set_ylabel('return'); ax.plot([], [], color=C['shp'], label='hidden + shaping (12 seeds)'); ax.plot([], [], color=C['ctrl'], ls='--', label='hidden (8 seeds)'); ax.legend(fontsize=6)
save(f, 'app_traffic_seeds.pdf')
# OfficeWorld sequence curves for all k
f, axs = plt.subplots(1, 6, figsize=(6.75, 1.35), sharey=True)
for ax, (k, s) in zip(axs, K.items()):
    for rows, col, lab in [(seqrows(s, 'rm', 0), C['rm'], 'RM + shaping'), (seqrows(s, 'rm', 1), C['rmns'], 'RM, no shaping'), (seqrows(s, 'hist', hl=4), C['ctrl'], 'control')]:
        c = [d['curve'] for d in rows]
        if not c: continue
        n = min(map(len, c)); band(ax, np.linspace(0, 1, n), c, col, lab)
    ax.set_title(f'$k={k}$', fontsize=7.5); ax.set_xticks([0, 1])
axs[0].set_ylabel('success'); axs[0].legend(fontsize=5.5, loc='center left'); save(f, 'app_office_seq_all.pdf')
# Prob-IRM noise curves
f, axs = plt.subplots(1, 2, figsize=(6.75, 1.5), sharey=True)
for ax, task, ttl in zip(axs, ['mail', 'abcd'], ['CoffeeMail', 'VisitABCD']):
    for conf, ls in [(1.0, '-'), (.9, '--'), (.8, ':')]:
        for mode, col in [('rm', C['rm']), ('hist', C['ctrl'])]:
            rows = [d['curve'] for d in NO if d['task'] == task and d['mode'] == mode and d.get('conf') == conf and not d.get('seq') and d.get('bon') in (0., .03) and d.get('est', 'post') in ('post', None, 'posterior', 1, 0)]
            if not rows: continue
            m = np.mean([rs(r) for r in rows], 0); n = 60
            ax.plot(np.linspace(0, 1, n), m, ls, color=col, lw=1, label=f'{"RM" if mode == "rm" else "control"}, conf {conf}')
    ax.set_title(ttl, fontsize=7.5); ax.set_xlabel('training progress')
axs[0].set_ylabel('success'); axs[1].legend(fontsize=5.5, ncol=3, loc='lower right'); save(f, 'app_noise.pdf')
# GeoGrid control curves (J_E vs learned reward)
f, axs = plt.subplots(1, 4, figsize=(6.75, 1.4))
for ax, t, ttl in zip(axs, range(4), tasks):
    for zr, col, lab in [(0, C['ctrl'], 'control'), (1, C['je'], r'$J_E$ (reward zeroed)')]:
        rows = [d['curve'] for d in GEO if d['task'] == t and d['pkl'].startswith('rm_labw20_') and d['bon'] == .3 and (d.get('zr') or 0) == zr and d['rew'] == 'learned']
        if not rows: continue
        n = min(map(len, rows)); band(ax, np.linspace(0, 1, n), rows, col, lab + f' ($n={len(rows)}$)')
    ax.set_title(ttl, fontsize=7.5); ax.set_xlabel('training progress')
axs[0].set_ylabel('return'); axs[0].legend(fontsize=5.5); save(f, 'app_geo.pdf')
# Theory illustration
f, axs = plt.subplots(1, 2, figsize=(6.75, 1.6))
k = np.arange(1, 11)
for b, ls in [(.3, '-'), (.5, '--'), (.7, ':')]:
    axs[0].semilogy(k, b ** (-k.astype(float)), ls, color=C['rmns'], label=fr'no shaping, $\beta={b}$'); axs[0].semilogy(k, k / b, ls, color=C['rm'], label=fr'shaping, $\beta={b}$')
axs[0].set_xlabel('$k$'); axs[0].set_ylabel('episodes to first reward'); axs[0].legend(fontsize=5.5, ncol=2)
p = np.linspace(0, 1, 101)
for q, ls in [(1, '-'), (.5, '--'), (.1, ':')]:
    axs[1].plot(p, q * (1 - 2 * p), ls, color=C['ctrl'], label=fr'hidden, $q_\Delta={q}$'); axs[1].plot(p, q * np.ones_like(p), ls, color=C['vis'], label=fr'visible, $q_\Delta={q}$')
axs[1].axhline(0, color='k', lw=.5); axs[1].set_xlabel('$p$ (probability of the hidden event)'); axs[1].set_ylabel('value of returning'); axs[1].legend(fontsize=5.5, ncol=2)
save(f, 'app_theory.pdf')
print('ok')
# Noisy-RM re-examination curves (Traffic Light, Kitchen)
RMR = [json.loads(l) for l in open(os.environ.get('RMF', os.path.join(R, 'results-rm.jsonl')))]
f, axs = plt.subplots(1, 2, figsize=(6.75, 1.6))
for ax, env in zip(axs, ['Traffic', 'Kitchen']):
    for d in RMR:
        if d['env'] != env or d['seeds'] == [0]: continue
        if d['mode'] == 'tdm' and d['c']: continue
        col, lab = {('rnn', False): (C['base'], 'paper baseline'), ('rnn', True): (C['ctrl'], 'simple control'), ('tdm', False): (C['rm'], 'TDM (paper method)')}[(d['mode'], bool(d['c']))]
        cur = np.array(d['curve'], float)  # (points, seeds)
        band(ax, [0, 1], cur.T, col, lab)
    ax.set_title(env + ' Light' if env == 'Traffic' else env, fontsize=7.5); ax.set_xlabel('training progress')
axs[0].set_ylabel('return'); axs[1].legend(fontsize=6, loc='upper left'); save(f, 'app_nrm.pdf')
print('ok3')
# OfficeWorld re-examination, every map
f, axs = plt.subplots(2, 6, figsize=(6.75, 2.6), sharex=True, sharey=True)
for r_, (task, tn) in enumerate((('mail', 'CoffeeMail'), ('abcd', 'VisitABCD'))):
    for c_, m in enumerate(range(2, 8)):
        ax = axs[r_, c_]
        for mode, col, lab in [('rm', C['rm'], 'RM'), ('hist', C['ctrl'], 'control'), ('lstm', C['base'], 'LSTM')]:
            rows = [d['curve'] for d in LSTM if d['task'] == task and d['map'] == m] if mode == 'lstm' else [d['curve'] for d in NO if d['task'] == task and d['mode'] == mode and d.get('conf') == 1.0 and not d.get('seq') and d['map'] == m and d.get('est', 0) == 0]
            for rr in rows: ax.plot(np.linspace(0, 1, len(rr)), rr, color=col, lw=.9, label=lab)
        if r_ == 0: ax.set_title(f'map {m}', fontsize=7)
        if c_ == 0: ax.set_ylabel(tn + '\nsuccess', fontsize=7)
h, l = axs[0, 0].get_legend_handles_labels(); d_ = dict(zip(l, h)); axs[0, 0].legend(d_.values(), d_.keys(), fontsize=5.5, loc='center right')
for ax in axs[1]: ax.set_xlabel('progress', fontsize=7)
save(f, 'app_office_recheck_maps.pdf')
# coverage sweep curves
f, ax = plt.subplots(figsize=(3.3, 1.7))
cm = plt.get_cmap('viridis')
for i, (t, n) in enumerate(kept.items()):
    rows = [d['curve'] for d in GEO if d['task'] == 0 and d['pkl'].startswith('rm_lab' + t + '_') and d['bon'] == .3]
    if rows: band(ax, [0, 2.5], rows, cm(i / 4), f'$n_s={n}$')
ax.set_xlabel('environment steps (M)'); ax.set_ylabel('success (Sequence)'); ax.legend(fontsize=5.8, ncol=2)
save(f, 'app_cov_curves.pdf')
print('ok4')
# column-width theory illustration for the main text
f, axs = plt.subplots(1, 2, figsize=(3.3, 2.0))
k = np.arange(1, 11)
for b, ls in [(.3, '-'), (.6, '--')]:
    axs[0].semilogy(k, b ** (-k.astype(float)), ls, color=C['rmns'], lw=1, label=fr'no shaping, $\beta={b}$')
    axs[0].semilogy(k, k / b, ls, color=C['rm'], lw=1, label=fr'shaping, $\beta={b}$')
axs[0].set_xlabel('subgoals $k$'); axs[0].set_ylabel('episodes to 1st reward'); axs[0].legend(loc='upper center', bbox_to_anchor=(0.45, -0.42), ncol=2, frameon=False, handlelength=1.4, columnspacing=0.6, fontsize=4.6)
p = np.linspace(0, 1, 101)
for q, ls in [(1, '-'), (.3, '--')]:
    axs[1].plot(p, q * (1 - 2 * p), ls, color=C['ctrl'], lw=1, label=fr'hidden, $q_\Delta={q}$')
    axs[1].plot(p, q * np.ones_like(p), ls, color=C['vis'], lw=1, label=fr'visible, $q_\Delta={q}$')
axs[1].axhline(0, color='k', lw=.5); axs[1].set_xlabel('$p$ (hidden event)'); axs[1].set_ylabel('advantage of returning'); axs[1].legend(loc='upper center', bbox_to_anchor=(0.45, -0.42), ncol=2, frameon=False, handlelength=1.4, columnspacing=0.6, fontsize=4.6)
axs[0].set_title('(a) Progress channel', fontsize=7, loc='left'); axs[1].set_title('(b) State channel', fontsize=7, loc='left')
f.tight_layout(w_pad=.6); save(f, 'theory_col.pdf')
print('ok5')
