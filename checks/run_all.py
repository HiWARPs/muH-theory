"""Rerun every calc/ script and every check of this repository from scratch, in dependency order, and compare the
results with the snapshot taken before the run.

Usage (from anywhere):  python3 checks/run_all.py [tag]
Logs: results/rerun_<tag>/<script>.log, SUMMARY.txt, DIFF.txt.  Exit code 1 if any script exits non-zero.

A script starts as soon as the scripts whose results it reads (AFTER) have finished; the rest run in parallel, NWORK at a time.
An entry that is a list is a chain, run sequentially (scripts that regenerate the same FORM file must not overlap).
"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from threading import Semaphore

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
TAG = sys.argv[1] if len(sys.argv) > 1 else time.strftime('%Y-%m-%d')
OUT = os.path.join(ROOT, 'results', 'rerun_' + TAG)

NWORK = int(os.environ.get('NWORK', 9))        # some scripts use up to 8 processes themselves
SCRIPTS = [      # an entry stands after the ones it depends on; long ones first
    'calc/muH_evp.py', 'calc/muH_recoil5.py', 'calc/muH_recoil.py', 'calc/muH_evp_cross.py', 'calc/muH_evp_recoil5.py', 'calc/formfactor_retardation.py', 'calc/muH_P_levels.py', 'calc/offforward_tpe.py', 'calc/muH_evp_higher.py', 'calc/muH_lbl.py', 'calc/muH_polarizability_chpt.py', 'checks/check_polarizability_chpt.py', 'checks/check_piDelta_gauge_invariance.py', 'checks/check_piDelta_static_limit.py', 'checks/check_polarizability_dispersive.py', 'calc/muH_structure.py', 'calc/muH_lamb_shift.py',
    'calc/nS_hfs_onephoton.py', 'calc/nS_hfs_twophoton.py', 'calc/nS_hfs_selfenergy.py', 'calc/nS_hfs_finite_size.py', 'calc/nS_hfs_D21.py', 'calc/hfs_polarizability_chpt.py', 'calc/nS_hfs.py',
    'calc/H_hfs_boxes.py', 'calc/H_hfs.py', 'checks/check_radiative_factors.py', 'calc/three_photon.py', 'checks/check_hfs_heavy_baryon.py', 'checks/check_dirac_pauli.py', 'calc/nS_hfs_D21_table.py', 'calc/nS_hfs_recoil.py', 'calc/nS_hfs_recoil_blind.py', 'calc/hfs_scaling.py', 'checks/check_published_predictions.py', 'checks/check_constrained_by_hydrogen.py', 'checks/check_zemach_radius_slope.py', 'checks/check_2S_hfs_extraction.py', 'calc/make_numbers.py', 'calc/make_notes.py',
]
AFTER = {        # results/*.json read by the script
    'calc/muH_evp_cross.py': ['calc/muH_evp.py', 'calc/muH_recoil.py'],
    'calc/formfactor_retardation.py': ['calc/muH_evp_cross.py'],
    'calc/muH_P_levels.py': ['calc/muH_evp_cross.py', 'calc/muH_recoil5.py', 'calc/muH_evp_recoil5.py'],
    'calc/muH_evp_higher.py': ['calc/muH_recoil.py', 'calc/muH_evp_cross.py'],
    'checks/check_polarizability_chpt.py': ['calc/muH_polarizability_chpt.py'],
    'checks/check_polarizability_dispersive.py': ['calc/muH_polarizability_chpt.py'],
    'calc/muH_structure.py': ['calc/muH_polarizability_chpt.py'],
    'calc/muH_lamb_shift.py': ['calc/offforward_tpe.py', 'calc/muH_P_levels.py', 'calc/muH_recoil.py', 'calc/muH_evp_recoil5.py', 'calc/muH_evp_higher.py', 'calc/muH_lbl.py', 'calc/muH_structure.py'],
    'calc/nS_hfs.py': ['calc/hfs_polarizability_chpt.py', 'calc/nS_hfs_onephoton.py', 'calc/nS_hfs_twophoton.py', 'calc/nS_hfs_selfenergy.py', 'calc/nS_hfs_finite_size.py', 'calc/nS_hfs_D21.py'],
    'calc/H_hfs.py': ['calc/nS_hfs.py', 'calc/nS_hfs_onephoton.py', 'calc/H_hfs_boxes.py', 'calc/hfs_polarizability_chpt.py'],
    'checks/check_radiative_factors.py': ['calc/H_hfs.py', 'calc/nS_hfs_onephoton.py'],
    'checks/check_published_predictions.py': ['calc/hfs_scaling.py'],
    'checks/check_constrained_by_hydrogen.py': ['calc/hfs_scaling.py'],
    'checks/check_zemach_radius_slope.py': ['calc/hfs_scaling.py'],
    'calc/make_numbers.py': ['checks/check_radiative_factors.py', 'checks/check_2S_hfs_extraction.py', 'checks/check_published_predictions.py', 'checks/check_constrained_by_hydrogen.py', 'calc/hfs_scaling.py', 'calc/muH_lamb_shift.py', 'checks/check_hfs_heavy_baryon.py', 'checks/check_dirac_pauli.py', 'calc/nS_hfs_D21_table.py'],
    'calc/nS_hfs_D21_table.py': ['calc/nS_hfs_D21.py'],
    'checks/check_2S_hfs_extraction.py': ['calc/offforward_tpe.py', 'calc/muH_P_levels.py', 'calc/hfs_scaling.py'],
    'calc/make_notes.py': ['checks/check_2S_hfs_extraction.py', 'checks/check_piDelta_static_limit.py', 'checks/check_polarizability_dispersive.py', 'calc/make_numbers.py'],
    'calc/three_photon.py': ['calc/hfs_polarizability_chpt.py', 'calc/muH_polarizability_chpt.py'],
    'calc/hfs_scaling.py': ['calc/H_hfs.py', 'calc/hfs_polarizability_chpt.py', 'calc/offforward_tpe.py', 'calc/three_photon.py', 'calc/nS_hfs_recoil.py'],
}
VOLATILE = ('runtime_s', 'runtime', 'time_s', 'elapsed_s', 'seconds')  # timing fields, not results


def run_one(script):
    if isinstance(script, list):
        return [r for s in script for r in run_one(s)]
    if not os.path.exists(os.path.join(ROOT, script)):
        return [(script, None, 0.0)]
    t0 = time.time()
    log = os.path.join(OUT, os.path.splitext(os.path.basename(script))[0] + '.log')
    cmd = [sys.executable, script]
    if script.endswith('.wl'):
        # The macOS launcher may be installed without a configured kernel.
        kernel = os.environ.get('WolframKernel') or shutil.which('WolframKernel')
        app_kernel = '/Applications/Wolfram.app/Contents/MacOS/WolframKernel'
        if not kernel and os.access(app_kernel, os.X_OK):
            kernel = app_kernel
        cmd = [kernel, '-noinit', '-script', script] if kernel else ['wolframscript', '-file', script]
    with open(log, 'w') as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return [(script, p.returncode, time.time() - t0)]


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in VOLATILE}
    if isinstance(d, list):
        return [strip(v) for v in d]
    return d


def diff(a, b, path=''):
    """Paths at which two JSON trees differ."""
    if type(a) != type(b):
        return [path or '/']
    if isinstance(a, dict):
        return [p for k in sorted(set(a) | set(b))
                for p in ([f'{path}/{k}'] if (k not in a or k not in b) else diff(a[k], b[k], f'{path}/{k}'))]
    if isinstance(a, list):
        if len(a) != len(b):
            return [path + '[len]']
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in diff(x, y, f'{path}[{i}]')]
    return [] if a == b else [path or '/']


if __name__ == '__main__':
    before = os.path.join(OUT, 'before')
    os.makedirs(before, exist_ok=True)
    tracked = [os.path.join('results', f) for f in sorted(os.listdir(os.path.join(ROOT, 'results'))) if f.endswith('.json')]
    tracked += [f for f in ['paper/numbers.tex'] if os.path.exists(os.path.join(ROOT, f))]
    for f in tracked:
        shutil.copy2(os.path.join(ROOT, f), os.path.join(before, os.path.basename(f)))
    rows, failed = [], []
    fut, slots = {}, Semaphore(NWORK)

    def start(item, deps):         # one thread per entry: waiting for the dependencies takes no slot
        for d in deps:
            fut[d].result()
        with slots:
            return run_one(item)

    with ThreadPoolExecutor(max_workers=len(SCRIPTS)) as ex:
        subs = []
        for item in SCRIPTS:
            names = item if isinstance(item, list) else [item]
            after = AFTER.get(names[-1], [])
            deps = [n for n in fut if n not in AFTER or AFTER[n] != 'all'] if after == 'all' else after
            f = ex.submit(start, item, deps)
            subs.append(f); fut.update(dict.fromkeys(names, f))
        for f in subs:
            for script, code, dt in f.result():
                if code is None:
                    rows.append(f'{script:42s} MISSING')
                    failed.append(script)
                    continue
                rows.append(f'{script:42s} exit {code:3d} {dt:8.1f} s')
                if code != 0:
                    failed.append(script)
                print(rows[-1], flush=True)
    rows.append('FAILED: ' + (', '.join(failed) if failed else 'none'))
    open(os.path.join(OUT, 'SUMMARY.txt'), 'w').write('\n'.join(rows) + '\n')
    lines = []
    for f in tracked:
        new, old = os.path.join(ROOT, f), os.path.join(before, os.path.basename(f))
        if f.endswith('.json'):
            d = diff(strip(json.load(open(old))), strip(json.load(open(new))))
            lines.append(f'{f}: ' + ('identical' if not d else f'{len(d)} differing entries: ' + ', '.join(d[:12])))
        else:
            lines.append(f'{f}: ' + ('identical' if open(old).read() == open(new).read() else 'DIFFERS'))
    open(os.path.join(OUT, 'DIFF.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(rows[-1:] + lines))
    sys.exit(1 if failed else 0)
