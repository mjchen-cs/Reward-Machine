import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze import final
L = os.environ.get('N4_LOGS', 'out/logs'); out = []; chosen = {}
for e in ['getout', 'threefish', 'loot']:
    rows = [(final(f), os.path.basename(f)[:-4]) for f in glob.glob(f'{L}/ctrl_{e}_*_s0.txt')]
    rows = [r for r in rows if r[0] is not None]
    assert len(rows) == 8, (e, len(rows))
    best = max(rows)[1]  # ctrl_{e}_{net}_lr{lr}_e{eps}_s0
    _, _, net, lr, ep, _ = best.split('_'); lr = lr[2:]; ep = ep[1:]
    chosen[e] = (net, lr, ep, max(rows)[0])
    for s in range(1, 6): out.append(f'scripts/runc.sh {e} {e} {net} {lr} {ep} {s}')
open('scripts/queue2.txt', 'w').write('\n'.join(out) + '\n')
open('chosen.txt', 'w').write(repr(chosen) + '\n')
print(chosen)
