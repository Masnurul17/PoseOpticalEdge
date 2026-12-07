"""
tools/verify_le2i.py
====================
Cetak semua angka Le2i yang dilaporkan di README langsung dari file yang dirilis
(results/, deploy/, results/jetson_bench/), supaya pembaca bisa mencocokkan tanpa melatih ulang.

  1. AUROC frame dan akurasi video (results/hybrid_le2i_fall_*.json, mean ± std 3 seed)
  2. Kolaborasi node–gateway (results/collab_le2i_*.json)
  3. Threshold conformal bundle deploy (deploy/le2i_n640kd2/calib.npz, cfg.json)
  4. Biaya scorer di Jetson Orin Nano (results/jetson_bench/bench_*.json)
  5. SHA-256 checkpoint dibandingkan dengan SHA256SUMS.txt

Usage (dari root repo):
  python tools/verify_le2i.py
"""
import os
import sys
import glob
import json
import hashlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def p(*a):
    return os.path.join(ROOT, *a)


def show_hybrid():
    fs = sorted(glob.glob(p('results', 'hybrid_le2i_fall*.json')))
    if not fs:
        print('  [skip] results/hybrid_le2i_fall*.json tidak ada'); return
    for f in fs:
        d = json.load(open(f))
        r = d['results']
        print(f'\n== {os.path.relpath(f, ROOT)}')
        a = d.get('args', {})
        print('   args:', {k: a[k] for k in ('work_root', 'dataset', 'loss', 'alpha_off', 'alpha_fa', 'alpha_g', 'crossfit', 'seeds') if k in a})
        print(f"   {'scorer':<10} {'AUROC (%)':>16} {'video acc @tau_lo':>18}")
        for name in ('ours', 'knn', 'latent', 'hyb_knn', 'hyb_lat', 'hyb_all'):
            if name not in r:
                continue
            au = r[name].get('auroc', [float('nan'), float('nan')])
            va = r[name].get('vid_acc@lo', [float('nan')])
            va = va[0] if isinstance(va, (list, tuple)) else va
            print(f"   {name:<10} {au[0]:>9.2f} ± {au[1]:<5.2f} {va:>18.2f}")


def show_collab():
    for f in sorted(glob.glob(p('results', 'collab_le2i*.json'))):
        d = json.load(open(f))
        print(f'\n== {os.path.relpath(f, ROOT)}  (seeds {d.get("seeds")})')
        for row in d.get('rows', []):
            if isinstance(row, dict):
                print('   ' + '  '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))
            else:
                print('  ', row)


def show_bundle():
    b = p('deploy', 'le2i_n640kd2')
    if not os.path.isdir(b):
        print('  [skip] deploy/le2i_n640kd2 tidak ada'); return
    cfg = json.load(open(os.path.join(b, 'cfg.json')))
    c = np.load(os.path.join(b, 'calib.npz'))
    print('\n== deploy/le2i_n640kd2 (seed 0, dipakai pada replay di Jetson)')
    print('   cfg:', {k: cfg[k] for k in ('loss', 'alpha_off', 'alpha_fa', 'alpha_g', 'crossfit', 'L', 'T_b', 'Delta') if k in cfg})
    print('   thresholds:', {k: round(float(c[k]), 4) for k in ('tau_lo', 'tau_hi', 'tau_g') if k in c})


def show_bench():
    fs = sorted(glob.glob(p('results', 'jetson_bench', 'bench_*.json')))
    if not fs:
        print('\n  [skip] results/jetson_bench/ kosong (salin results_bench_vad/ dari Jetson)'); return
    print('\n== Jetson Orin Nano, scorer saja, satu orang, per frame')
    print(f"   {'method':<8} {'dev':<5} {'params':>10} {'MFLOPs':>9} {'ms':>9} {'W run':>6} {'mJ net':>9}")
    for f in fs:
        r = json.load(open(f))
        print(f"   {r['method']:<8} {r['device'][:4]:<5} {r['params']:>10,} {r['gflops_per_window'] * 1000:>9.2f} "
              f"{r['latency_ms_mean']:>9.2f} {r['power_run_W']:>6.2f} {r['energy_net_J_per_window'] * 1000:>9.2f}")


def check_hashes():
    f = p('SHA256SUMS.txt')
    if not os.path.exists(f):
        print('\n  [skip] SHA256SUMS.txt tidak ada'); return
    bad = 0
    for line in open(f):
        h, name = line.split(maxsplit=1)
        name = name.strip().lstrip('*')
        q = p(name)
        if not os.path.exists(q):
            continue
        if hashlib.sha256(open(q, 'rb').read()).hexdigest() != h:
            print('   MISMATCH', name); bad += 1
    print(f'\n== SHA256SUMS.txt: {"semua cocok" if bad == 0 else f"{bad} file tidak cocok"}')


if __name__ == '__main__':
    show_hybrid()
    show_collab()
    show_bundle()
    show_bench()
    check_hashes()
    sys.exit(0)
