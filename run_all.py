#!/usr/bin/env python3
"""Reproduce the figures and tables of the paper.

    python run_all.py                      # quick mode (default): Figs. 1-11 and Tables 1-4 from data/
    python run_all.py --mode full          # also recompute the explicit noisy record (results/bands_ex.json)
    python run_all.py --mode full --compare   # ... and compare all regenerated numbers with results_reference/

quick : ~30 s.  Figures 1, 2, 3, 10 and Table 2 are recomputed from the model; the other figures are
        drawn from the stored results in data/.
full  : ~2-3 min, < 1 GB RAM.  Additionally runs src/make_bands.py (2^20-point DFT grids), which
        regenerates the reconstructions, certified bands and balancing indices of Figs. 5-6 and Table 3.
--compare : checks results/*.json and results/tables.txt against results_reference/ (relative tolerance
        --rtol, default 1e-9) and exits with status 1 on any mismatch.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
RES = ROOT / 'results'
REF = ROOT / 'results_reference'


def run(args):
    print('>>', ' '.join(args), flush=True)
    t = time.time()
    subprocess.run([sys.executable] + args, check=True, cwd=ROOT)
    print('   (%.0f s)' % (time.time()-t), flush=True)


def flat(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, p+'/'+str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, '%s[%d]' % (p, i))
    elif isinstance(x, bool) or x is None or isinstance(x, str):
        yield p, x
    else:
        yield p, float(x)


def compare(rtol):
    ok = True
    for ref in sorted(REF.glob('*.json')):
        new = RES / ref.name
        if not new.exists():
            print('  [skip] %s (not regenerated in this mode)' % ref.name)
            continue
        a, b = dict(flat(json.load(open(new)))), dict(flat(json.load(open(ref))))
        if a.keys() != b.keys():
            print('  [FAIL] %s: different structure' % ref.name)
            ok = False
            continue
        worst = 0.0
        for k in b:
            if isinstance(b[k], float):
                d = abs(a[k]-b[k])
                worst = max(worst, d/max(abs(b[k]), 1e-12))
            elif a[k] != b[k]:
                worst = float('inf')
        flag = worst <= rtol
        ok &= flag
        print('  [%s] %-24s %6d values, max relative difference %.2e' % ('ok' if flag else 'FAIL', ref.name, len(b), worst))
    tn, tr = RES / 'tables.txt', REF / 'tables_reference.txt'
    if tn.exists() and tr.exists():
        A = [l.split('(')[0] + l.split(')')[-1] if l.startswith('Table') else l for l in tn.read_text().splitlines()]
        B = [l.split('(')[0] + l.split(')')[-1] if l.startswith('Table') else l for l in tr.read_text().splitlines()]
        flag = A == B
        ok &= flag
        print('  [%s] tables.txt identical to tables_reference.txt' % ('ok' if flag else 'FAIL'))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=('quick', 'full'), default='quick')
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--rtol', type=float, default=1e-9)
    a = ap.parse_args()
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    if a.mode == 'full':
        run([str(SRC / 'make_bands.py')])
        bands = 'results'
    else:
        bands = 'data'
    run([str(SRC / 'make_figs.py'), '--bands', bands])
    run([str(SRC / 'make_tables.py'), '--bands', bands])
    print('figures -> figures/ (PDF, PNG 600 dpi, EPS); tables -> results/tables.txt')
    ok = True
    if a.compare:
        print('comparison with results_reference/:')
        ok = compare(a.rtol)
    print('total %.0f s' % (time.time()-t0))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
