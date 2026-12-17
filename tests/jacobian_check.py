#!/usr/bin/env python3
"""Check the analytical Jacobian of Paleochrono against finite differences.

Usage (from the paleochrono directory):
    python tests/jacobian_check.py exp_directory/ [--points N] [--tol TOL]

For each site and each site pair, the product of the analytical Jacobian of
the observation residuals with random directions is compared to centred
finite differences, at the prior and at N-1 random points around it.
The relative error |J.v - FD| / |FD| is reported for each residual group.
Errors of ~1e-8 are expected; errors above TOL (default 1e-6) reveal a wrong
derivative. As the model contains linear interpolations, a finite difference
can occasionally straddle a kink: the smallest error over two step sizes is
kept to make the check robust to this.
The experiment directory is only read, nothing is written in it.
"""

import os
import sys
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
ARGS = PARSER.parse_args()
sys.argv = [sys.argv[0], ARGS.exp_dir]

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

print(f"\nJacobian check of {ARGS.exp_dir} ({ARGS.points} points), "
      f"relative error |J.v - FD| / |FD|:")
FAILED = False
for key, err in WORST.items():
    status = 'ok' if err <= ARGS.tol else 'FAILED'
    FAILED = FAILED or err > ARGS.tol
    print(f"  {key:30s} {err:9.1e}  {status}")
print('Jacobian check: ' + ('FAILED' if FAILED else 'passed'))
sys.exit(1 if FAILED else 0)
