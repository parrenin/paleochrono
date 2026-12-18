#!/usr/bin/env python3
"""Non-regression test of Paleochrono: compare the current code to a git revision.

Usage (from the paleochrono directory):
    python tests/regression.py [experiments ...] [--ref REV] [--jacobian] [--no-uncertainties]

Each experiment (by default Hulu_MSL, AICC2023-tuning, AICC2023 and
AICC2023-Hulu) is run twice on copies in a temporary directory, with the same
data: once with the code of the working directory and once with the code of
the git revision REV (default HEAD, i.e. the last commit). The experiment
directories of the repository are never modified.

The outputs (output.txt of each site) are then compared:
- ages (ice, air, delta and simple-archive ages): maximum difference relative
  to max(|age|, --age-floor), compared to --tol-age (default 1e-3);
- other columns, e.g. sigmas, deposition rate, thinning, LID: maximum
  difference relative to max(|value|, 1e-3 max|column|), compared to
  --tol-other (default 5e-2). airlayerthick and its sigma are reported but
  not tested, as the air layer thickness is ill-defined when the air age is
  not monotonic.
The final cost, the run time and the peak memory of both runs are also
reported. Outputs are often bit-identical after a pure refactoring; small
differences are expected when the floating-point operations change, because
the optimizer amplifies them (the model is not smooth at small scale).

With --jacobian, tests/jacobian_check.py is also run on each experiment, with
the code of the working directory, without and with --correlated.

With --no-uncertainties, each experiment is also run with the code of the working
directory and calc_uncertainties set to False: the run must succeed (figures
included), the posterior sigmas must be NaN, and all the other outputs and the
final cost must be bit-identical to those of the normal run.

The exit status is 1 if a test fails, 0 otherwise.
"""

import os
import sys
import time
import glob
import shutil
import argparse
import tempfile
import subprocess
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXPERIMENTS = ['Hulu_MSL', 'AICC2023-tuning', 'AICC2023', 'AICC2023-Hulu']
CODE_FILES = ['paleochrono.py', 'pccfg.py', 'pcmath.py', 'pcsite.py', 'pcsitepair.py']
NOT_TESTED = ('airlayerthick', 'sigma_airlayerthick')


def run(code_dir, exp_dir, log_file):
    """Run paleochrono with the code of code_dir on exp_dir.

    Returns the exit status, the wall time (s) and the peak memory (MB)."""
    env = dict(os.environ, MPLBACKEND='Agg')
    start = time.perf_counter()
    with open(log_file, 'w') as log:
        proc = subprocess.Popen([sys.executable, '-u', 'paleochrono.py', exp_dir],
                                cwd=code_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        if hasattr(os, 'wait4'):
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            # ru_maxrss is in kB on Linux and in bytes on macOS.
            memory = usage.ru_maxrss / (1024.**2 if sys.platform == 'darwin' else 1024.)
        else:
            proc.wait()
            memory = float('nan')
    return proc.returncode, time.perf_counter()-start, memory


def final_cost(exp_dir):
    """Optimized cost function read in the main output.txt of a run."""
    try:
        for line in open(os.path.join(exp_dir, 'output.txt')):
            if line.startswith('Optimized cost function:'):
                return float(line.split(':')[1])
    except OSError:
        pass
    return float('nan')


def is_age(name):
    """Whether an output column is an age (and not its sigma or its prior)."""
    return name.endswith('age') and not name.startswith('sigma') and 'model' not in name


def compare(ref_dir, new_dir, age_floor):
    """Compare the site outputs of two runs.

    Returns (identical, max relative age difference, max age difference,
    max relative difference of the other columns, column of this maximum,
    max relative difference of the untested columns)."""
    identical = True
    age_rel, age_abs, other_rel, other_name, untested = 0., 0., 0., '', 0.
    for ref_file in sorted(glob.glob(os.path.join(ref_dir, '*', 'output.txt'))):
        site = os.path.basename(os.path.dirname(ref_file))
        new_file = os.path.join(new_dir, site, 'output.txt')
        header = open(ref_file).readline().strip('#\n').split('\t')
        if not os.path.exists(new_file) or open(new_file).readline().strip('#\n').split('\t') \
                != header:
            raise ValueError(f'outputs of site {site} do not have the same columns')
        ref = np.loadtxt(ref_file, ndmin=2)
        new = np.loadtxt(new_file, ndmin=2)
        if ref.shape != new.shape:
            raise ValueError(f'outputs of site {site} do not have the same shape')
        identical = identical and np.array_equal(ref, new, equal_nan=True)
        for k, name in enumerate(header):
            mask = np.isfinite(ref[:, k]) & np.isfinite(new[:, k])
            if not mask.any():
                continue
            a, b = ref[mask, k], new[mask, k]
            if is_age(name):
                age_abs = max(age_abs, np.max(np.abs(a-b)))
                age_rel = max(age_rel, np.max(np.abs(a-b)/np.maximum(np.abs(a), age_floor)))
            else:
                scale = np.maximum(np.abs(a), 1e-3*np.max(np.abs(a)))
                scale[scale == 0] = 1.
                diff = np.max(np.abs(a-b)/scale)
                if name in NOT_TESTED:
                    untested = max(untested, diff)
                elif diff > other_rel:
                    other_rel, other_name = diff, site+':'+name
    return identical, age_rel, age_abs, other_rel, other_name, untested


def check_no_uncertainties(normal_dir, exp_dir):
    """Compare a run with calc_uncertainties: False to the normal run of the same code.

    Returns a list of problems (empty if the check passed)."""
    problems = []
    if final_cost(exp_dir) != final_cost(normal_dir):
        problems.append(f'cost {final_cost(normal_dir)} -> {final_cost(exp_dir)}')
    for normal_file in sorted(glob.glob(os.path.join(normal_dir, '*', 'output.txt'))):
        site = os.path.basename(os.path.dirname(normal_file))
        new_file = os.path.join(exp_dir, site, 'output.txt')
        if not os.path.exists(new_file):
            problems.append(f'{site}: no output.txt')
            continue
        header = open(normal_file).readline().strip('#\n').split('\t')
        normal = np.loadtxt(normal_file, ndmin=2)
        new = np.loadtxt(new_file, ndmin=2)
        for k, name in enumerate(header):
            if name.startswith('sigma_') and not name.endswith('_model'):
                if not np.all(np.isnan(new[:, k])):
                    problems.append(f'{site}:{name} is not NaN')
            elif not np.array_equal(normal[:, k], new[:, k], equal_nan=True):
                problems.append(f'{site}:{name} differs')
    nb_figures = [len(glob.glob(os.path.join(d, '**', '*.pdf'), recursive=True))
                  for d in (normal_dir, exp_dir)]
    if nb_figures[0] != nb_figures[1]:
        problems.append(f'{nb_figures[1]} figures instead of {nb_figures[0]}')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('experiments', nargs='*', default=DEFAULT_EXPERIMENTS,
                        help='experiment directories (default: ' +
                        ' '.join(DEFAULT_EXPERIMENTS) + ')')
    parser.add_argument('--ref', default='HEAD',
                        help='git revision of the reference code (default HEAD)')
    parser.add_argument('--tol-age', type=float, default=1e-3,
                        help='maximum relative difference on ages (default 1e-3)')
    parser.add_argument('--age-floor', type=float, default=100.,
                        help='ages below this value are compared in absolute terms, '
                        'relative to it (default 100, in age units)')
    parser.add_argument('--tol-other', type=float, default=5e-2,
                        help='maximum relative difference on other outputs (default 5e-2)')
    parser.add_argument('--jacobian', action='store_true',
                        help='also check the analytical Jacobian against finite differences')
    parser.add_argument('--no-uncertainties', action='store_true',
                        help='also check the runs with calc_uncertainties: False')
    parser.add_argument('--keep', action='store_true',
                        help='keep the temporary directory with the runs and their logs')
    args = parser.parse_args()

    work = tempfile.mkdtemp(prefix='paleochrono-regression-')
    ref_code = os.path.join(work, 'ref_code')
    os.makedirs(ref_code)
    archive = subprocess.run(['git', 'archive', args.ref] + CODE_FILES, cwd=REPO,
                             capture_output=True, check=False)
    if archive.returncode != 0:
        print(archive.stderr.decode())
        sys.exit(1)
    subprocess.run(['tar', '-x', '-C', ref_code], input=archive.stdout, check=True)
    print(f'Reference code: {args.ref}. Runs in {work}')

    failed = False
    lines = []
    for exp in args.experiments:
        exp_name = os.path.basename(os.path.normpath(exp))
        source = os.path.join(REPO, exp) if not os.path.isabs(exp) else exp
        results = {}
        for side, code in [('ref', ref_code), ('new', REPO)]:
            exp_dir = os.path.join(work, side, exp_name)
            shutil.copytree(source, exp_dir, ignore=shutil.ignore_patterns(
                'output.txt', 'restart.bin', '*.pdf', '*.svg', '*.png'))
            print(f'Running {exp_name} with the {side} code...', flush=True)
            status, wall, memory = run(code, exp_dir, exp_dir+'.log')
            results[side] = (exp_dir, status, wall, memory, final_cost(exp_dir))
        (ref_dir, ref_status, ref_time, ref_mem, ref_cost) = results['ref']
        (new_dir, new_status, new_time, new_mem, new_cost) = results['new']
        if ref_status != 0 or new_status != 0:
            failed = failed or new_status != 0
            lines.append(f'{exp_name}: run failed (exit status ref {ref_status}, '
                         f'new {new_status}), see the logs in {work}')
            continue
        try:
            identical, age_rel, age_abs, other_rel, other_name, untested = \
                compare(ref_dir, new_dir, args.age_floor)
        except ValueError as error:
            failed = True
            lines.append(f'{exp_name}: FAILED, {error}')
            continue
        ok = age_rel <= args.tol_age and other_rel <= args.tol_other
        failed = failed or not ok
        verdict = 'bit-identical' if identical else ('passed' if ok else 'FAILED')
        lines.append(
            f'{exp_name}: {verdict}\n'
            f'  cost {ref_cost:.6f} -> {new_cost:.6f}, time {ref_time:.0f} s -> {new_time:.0f} s,'
            f' memory {ref_mem:.0f} MB -> {new_mem:.0f} MB\n'
            f'  ages: max relative difference {age_rel:.1e} (tolerance {args.tol_age:.0e}),'
            f' max difference {age_abs:.2g}\n'
            f'  other outputs: max relative difference {other_rel:.1e}'
            f' (tolerance {args.tol_other:.0e}){" in "+other_name if other_name else ""}\n'
            f'  airlayerthick (not tested): max relative difference {untested:.1e}')

    if args.no_uncertainties:
        for exp in args.experiments:
            exp_name = os.path.basename(os.path.normpath(exp))
            normal_dir = os.path.join(work, 'new', exp_name)
            exp_dir = os.path.join(work, 'no_uncertainties', exp_name)
            if not os.path.exists(os.path.join(normal_dir, 'output.txt')):
                continue
            shutil.copytree(os.path.join(REPO, exp) if not os.path.isabs(exp) else exp, exp_dir,
                            ignore=shutil.ignore_patterns('output.txt', 'restart.bin', '*.pdf',
                                                          '*.svg', '*.png'))
            with open(os.path.join(exp_dir, 'parameters.yml'), 'a') as file:
                file.write('\ncalc_uncertainties: False\n')
            print(f'Running {exp_name} with calc_uncertainties: False...', flush=True)
            status = run(REPO, exp_dir, exp_dir+'.log')[0]
            problems = [f'run failed (exit status {status})'] if status != 0 else \
                check_no_uncertainties(normal_dir, exp_dir)
            failed = failed or bool(problems)
            lines.append(f'{exp_name} with calc_uncertainties: False: ' +
                         ('passed' if not problems else 'FAILED, ' + '; '.join(problems[:5])))

    if args.jacobian:
        for exp in args.experiments:
            source = os.path.join(REPO, exp) if not os.path.isabs(exp) else exp
            print(f'Checking the Jacobian of {exp}...', flush=True)
            for options in [[], ['--correlated']]:
                check = subprocess.run([sys.executable, os.path.join(REPO, 'tests', 'jacobian_check.py'),
                                        source]+options, cwd=REPO, capture_output=True, text=True,
                                       env=dict(os.environ, MPLBACKEND='Agg'))
                failed = failed or check.returncode != 0
                start = check.stdout.find('Whitening check') if options else -1
                if start < 0:
                    start = check.stdout.find('Jacobian check of')
                report = check.stdout[start:] if start >= 0 else ''
                lines.append(report.strip() if report else
                             check.stdout[-2000:]+check.stderr[-2000:])

    print('\n' + '\n'.join(lines))
    print('\nNon-regression test: ' + ('FAILED' if failed else 'passed'))
    if args.keep or failed:
        print(f'Runs and logs kept in {work}')
    else:
        shutil.rmtree(work)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
