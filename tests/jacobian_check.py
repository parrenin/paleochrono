#!/usr/bin/env python3
"""Check the analytical Jacobian of Paleochrono against finite differences.

Usage (from the paleochrono directory):
    python tests/jacobian_check.py exp_directory/ [--points N] [--tol TOL] [--correlated]

For each site and each site pair, the product of the analytical Jacobian of
the observation residuals with random directions is compared to centred
finite differences, at the prior and at N-1 random points around it.
The relative error |J.v - FD| / |FD| is reported for each residual group.
Errors of ~1e-8 are expected; errors above TOL (default 1e-6) reveal a wrong
derivative. As the model contains linear interpolations, a finite difference
can occasionally straddle a kink: the smallest error over two step sizes is
kept to make the check robust to this.
The experiment directory is only read, nothing is written in it.

With --correlated, the check is made on a temporary copy of the experiment
where all the observation files (except C14 ages) get correlated errors:
groups sharing a systematic error (columns group and sigma_sys) and a
correlation matrix of the independent errors (<file>_correlation.txt). The
whitening of the residuals is also checked: for random residuals r, the
squared norm of the whitened residuals must equal r^T C^-1 r, with C the
covariance built here independently from the definitions of these files.
"""

import os
import sys
import glob
import shutil
import tempfile
import argparse
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

PARSER = argparse.ArgumentParser(description=__doc__.split('\n')[1])
PARSER.add_argument('exp_dir')
PARSER.add_argument('--points', type=int, default=2,
                    help='number of points where the Jacobian is checked (default 2)')
PARSER.add_argument('--tol', type=float, default=1e-6,
                    help='maximum relative error accepted (default 1e-6)')
PARSER.add_argument('--correlated', action='store_true',
                    help='add correlated errors to all the observations of a temporary copy')
ARGS = PARSER.parse_args()

# Correlated errors added with --correlated, as a function of the index i of
# the observation in its file.
GROUPS = ['A', 'B', '']
SYS_FRACTION = 0.7
CORR_LENGTH = 3.


def add_correlations(exp_dir):
    """Add correlated errors to the observation files of exp_dir (a copy)."""
    import pandas as pd
    files = {'age_unc': ['ice_age_horizons.txt', 'age_horizons.txt', 'air_age_horizons.txt',
                         '*synchro_horizons.txt'],
             'dur_unc': ['ice_age_intervals.txt', 'age_intervals.txt', 'air_age_intervals.txt'],
             'Ddepth_unc': ['delta_depths.txt']}
    for unc, patterns in files.items():
        for pattern in patterns:
            for filename in glob.glob(os.path.join(exp_dir, '*', pattern)):
                df = pd.read_csv(filename, sep=None, comment='#', engine='python')
                df = df.drop(columns=[c for c in df.columns if c == 'comment'])
                size = len(df)
                index = np.arange(size)
                df['group'] = [GROUPS[i % 3] for i in index]
                df['sigma_sys'] = np.where(df['group'] != '', SYS_FRACTION*df[unc], 0.)
                df.to_csv(filename, sep='\t', index=False)
                if size == 0:
                    continue
                np.savetxt(os.path.splitext(filename)[0]+'_correlation.txt',
                           np.exp(-abs(index[:, None]-index[None, :])/CORR_LENGTH))


if ARGS.correlated:
    TMP_DIR = tempfile.mkdtemp(prefix='paleochrono-jaccheck-')
    EXP_DIR = os.path.join(TMP_DIR, os.path.basename(os.path.normpath(ARGS.exp_dir)))
    shutil.copytree(ARGS.exp_dir, EXP_DIR, ignore=shutil.ignore_patterns(
        'output.txt', 'restart.bin', '*.pdf', '*.png'))
    add_correlations(EXP_DIR)
    EXP_DIR = EXP_DIR+'/'
else:
    EXP_DIR = ARGS.exp_dir
sys.argv = [sys.argv[0], EXP_DIR]

import pccfg
pccfg.read_parameters()
from pcsite import Site
from pcsitepair import SitePair

LABELS = pccfg.list_sites
D = {}
DC = {}
for lab in LABELS:
    D[lab] = Site(lab)
    D[lab].model(D[lab].variables)
for i, lab in enumerate(LABELS):
    for j, lab2 in enumerate(LABELS):
        if j < i:
            DC[lab2+'-'+lab] = SitePair(D[lab2], D[lab])


def obs_residuals(var):
    """Observation residuals of each site and site pair, for the variables var."""
    for lab in LABELS:
        D[lab].variables = var[lab]
        D[lab].model(var[lab])
    out = {lab: D[lab].residuals() for lab in LABELS}
    out.update({key: pair.residuals() for key, pair in DC.items()})
    return out


def jacobian_product(var, direction):
    """Analytical J.direction for each site and site pair, at the variables var."""
    obs_residuals(var)
    for lab in LABELS:
        D[lab].corrected_jacobian(at_obs=True)
    out = {lab: np.transpose(D[lab].residuals_jacobian()) @ direction[lab] for lab in LABELS}
    for key, pair in DC.items():
        lab1, lab2 = key.split('-')
        out[key] = np.transpose(pair.residuals_jacobian1()) @ direction[lab1] + \
            np.transpose(pair.residuals_jacobian2()) @ direction[lab2]
    for lab in LABELS:
        D[lab].corrected_jacobian_free()
    return out


RNG = np.random.default_rng(0)
PRIOR = {lab: D[lab].variables.copy() for lab in LABELS}
WORST = {}
for point in range(ARGS.points):
    if point == 0:
        var0 = PRIOR
    else:
        var0 = {lab: PRIOR[lab] + 0.5*RNG.standard_normal(len(PRIOR[lab])) for lab in LABELS}
    direction = {lab: RNG.standard_normal(len(PRIOR[lab])) for lab in LABELS}
    jv = jacobian_product(var0, direction)
    errors = {key: np.inf for key in jv}
    for eps in [1e-4, 1e-6]:
        plus = obs_residuals({lab: var0[lab]+eps*direction[lab] for lab in LABELS})
        minus = obs_residuals({lab: var0[lab]-eps*direction[lab] for lab in LABELS})
        for key in jv:
            fdiff = (plus[key]-minus[key])/(2*eps)
            mask = np.isfinite(fdiff) & np.isfinite(jv[key])
            norm = np.linalg.norm(fdiff[mask])
            if np.size(fdiff) == 0:
                errors[key] = 0.
            elif norm == 0:
                errors[key] = min(errors[key], np.linalg.norm(jv[key][mask]))
            else:
                errors[key] = min(errors[key], np.linalg.norm(fdiff[mask]-jv[key][mask])/norm)
    for key, err in errors.items():
        WORST[key] = max(WORST.get(key, 0.), err)

WHITENING = {}
if ARGS.correlated:
    from pcmath import whiten
    TYPES = ['icehorizons', 'iceintervals', 'airhorizons', 'airintervals', 'delta_depth',
             'iceicehorizons', 'airairhorizons', 'iceairhorizons', 'airicehorizons']
    for key, obj in list(D.items())+list(DC.items()):
        for name in TYPES:
            if not hasattr(obj, name+'_chol') or len(getattr(obj, name+'_sigma')) == 0:
                continue
            total = getattr(obj, name+'_sigma')
            group = getattr(obj, name+'_group')
            sigma_sys = getattr(obj, name+'_sigma_sys')
            size = len(total)
            # The calibrated C14 ages, appended after the dated horizons of the
            # file, keep independent errors.
            nb_file = np.sum(obj.icehorizons_type == '') if name == 'icehorizons' else size
            index = np.arange(nb_file)
            if list(group) != [GROUPS[i % 3] for i in index]+['']*(size-nb_file):
                WHITENING[key+' '+name] = np.inf  # the groups were not read
                continue
            sigma = np.sqrt(total**2-sigma_sys**2)
            correlation = np.eye(size)
            correlation[:nb_file, :nb_file] = \
                np.exp(-abs(index[:, None]-index[None, :])/CORR_LENGTH)
            covariance = correlation * np.outer(sigma, sigma)
            same = (group[:, None] == group[None, :]) & (group[:, None] != '')
            covariance = covariance + np.where(same, np.outer(sigma_sys, sigma_sys), 0.)
            resi = RNG.standard_normal(size)*total
            chi2 = resi @ np.linalg.solve(covariance, resi)
            chi2_code = np.sum(whiten(getattr(obj, name+'_chol'), resi/total)**2)
            WHITENING[key+' '+name] = abs(chi2_code-chi2)/chi2
    print(f"\nWhitening check (relative error on r^T C^-1 r):")
    for key, err in WHITENING.items():
        print(f"  {key:30s} {err:9.1e}  {'ok' if err <= 1e-8 else 'FAILED'}")

print(f"\nJacobian check of {ARGS.exp_dir}{' with correlated errors' if ARGS.correlated else ''}"
      f" ({ARGS.points} points), relative error |J.v - FD| / |FD|:")
FAILED = any(err > 1e-8 for err in WHITENING.values())
if ARGS.correlated and not WHITENING:
    print('No observations: the whitening was not checked.')
for key, err in WORST.items():
    status = 'ok' if err <= ARGS.tol else 'FAILED'
    FAILED = FAILED or err > ARGS.tol
    print(f"  {key:30s} {err:9.1e}  {status}")
print('Jacobian check: ' + ('FAILED' if FAILED else 'passed'))
if ARGS.correlated:
    shutil.rmtree(TMP_DIR)
sys.exit(1 if FAILED else 0)
