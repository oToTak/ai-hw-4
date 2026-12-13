import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw4.common import load_jsonl
names = [p.stem[4:] for p in sorted(Path('runs').glob('val_*.jsonl')) if not p.stem.startswith('val_check')]
R = {k: {x['id']: x for x in load_jsonl(f'runs/val_{k}.jsonl')} for k in names}
ids = list(R['ft_m_fit']); gold = {i: R['ft_m_fit'][i]['gold'] for i in ids}
P = {k: {i: R[k][i]['pred'] for i in ids} for k in names}
acc = lambda p: sum(p[i] == gold[i] for i in ids) / len(ids)
for k in names:
    print(f'{k:16s} {acc(P[k]):.4f}')
def vote(ks):
    out = {}
    for i in ids:
        v = [P[k][i] for k in ks if P[k][i] is not None]
        c = collections.Counter(v)
        out[i] = next((a for a in v if c[a] == max(c.values())), None)  # нічия -> перший у списку
    return out
combos = [['ft_m_fit', 'm_pot', 'g_pot'], ['ft_m_fit', 'm_pot2', 'g_pot2'], ['ft_m_fit', 'm_pot', 'm_fewshot'],
          ['ft_m_fit', 'm_pot2', 'm_fewshot'], ['ft_m_fit', 'm_pot2', 'g_pot2', 'm_fewshot', 'g_fewshot'],
          ['ft_m_fit', 'ft_m_fit_pot2', 'm_pot2']]
print('--- vote')
for ks in combos:
    if all(k in P for k in ks):
        p = vote(ks)
        print(f'{acc(p):.4f} errors={sum(p[i] != gold[i] for i in ids):2d}', ks)
