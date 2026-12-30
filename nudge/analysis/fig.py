import numpy as np, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'nudge'); L = os.path.join(B, 'cpu', 'logs'); X = os.path.join(B, 'gpu', 'logs')
CT = dict(getout='ctrl_getout_sets_lr3e-4_e1', threefish='ctrl_threefish_mlp_lr3e-4_e1', loot='ctrl_loot_mlp_lr3e-4_e0')
def curve(path, grid):
    d = np.loadtxt(path, ndmin=2)
    if len(d) < 5 or d[-1, 0] < 0.98 * 8e5: return None
    out = []
    for g in grid:
        m = (d[:, 0] > g - 4e4) & (d[:, 0] <= g)
        out.append(d[m, 1].mean() if m.any() else np.nan)
    return np.array(out)
grid = np.linspace(4e4, 8e5, 39)
plt.rcParams.update({'font.size': 7, 'font.family': 'serif'})
f, axs = plt.subplots(1, 3, figsize=(6.75, 1.8))
for ax, (e, title) in zip(axs, [('getout', 'GetOut'), ('threefish', '3Fishes'), ('loot', 'Loot')]):
    for tag, lab, col in [('ppo_' + e, 'Neural PPO (paper baseline)', '#7f7f7f'), (CT[e], 'Simple control (ours)', '#d62728'), ('logic_' + e, 'NUDGE (paper method)', '#1f77b4')]:
        cs = []
        for s in range(1, 6):
            for d in (L, X):
                p = f'{d}/{tag}_s{s}.txt'
                if os.path.exists(p):
                    c = curve(p, grid)
                    if c is not None: cs.append(c); break
        if not cs: continue
        cs = np.array(cs); m = np.nanmean(cs, 0)
        rng = np.random.default_rng(0); bs = np.array([np.nanmean(cs[rng.integers(0, len(cs), len(cs))], 0) for _ in range(1000)])
        lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
        ax.plot(grid / 1e3, m, color=col, lw=1.1, label=f'{lab} ({len(cs)})'); ax.fill_between(grid / 1e3, lo, hi, color=col, alpha=.2, lw=0)
    ax.set_title(title); ax.set_xlabel('environment steps (k)'); ax.grid(alpha=.3, lw=.4)
axs[0].set_ylabel('episode return'); h, l = axs[2].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.08))
f.tight_layout(w_pad=.8); f.savefig('app_nudge_curves.pdf', bbox_inches='tight'); print('ok')
