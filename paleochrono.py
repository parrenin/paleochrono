"""
TODO: what about symbolic links in github?
TODO: extend the chronology down to the bedrock by extrapolating the accumulation
TODO: optinally use a restart file to have a bootstrap method
TODO: is there an elegant way to unpack the variables vector in the model function?
TODO: allow to save the correction vector to be able to restart while changing the resolution
TODO: include some checks for when ddelta_depth/dz>1
TODO: Delta-depth observations should be lognormal?
TODO: we should superpose two charts for ice and air ages, one for the age and
    one for the uncertainty, since the min age is not always near 0.
TODO: also compute the prior uncertainties and show them in the figures.
TODO: is there really a computation gain with the change of variable for the
    correction functions? Avoiding this change of variables would make the code
    easier to understand. I think there is no gain since solving A^-1 b when we
    have the LU factorisation of A does not cost more than computing A^-1 * b
    when we have computed A^-1.
TODO: make log plot for sedimentation rate, thinning and LID.
TODO: Divide cost fct by 2 for consistency with least_squares.
"""


import sys
import time
import multiprocessing
import math as m
import numpy as np
import matplotlib.pyplot as mpl
from scipy.optimize import least_squares
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator
from scipy import stats
import pccfg
from pcsite import Site
from pcsitepair import SitePair
from functools import partial
import gc
import os
if os.name != 'nt':
    import resource
# else:
#     import psutil

# Registration of start time
START_TIME = time.perf_counter()

# Read parameter file
pccfg.read_parameters()

if pccfg.is_jax:
    from jax.numpy import dot
    from jax.scipy.linalg import solve_triangular
    from jax.numpy.linalg import cholesky
else:
    from numpy import dot
    from scipy.linalg import solve_triangular
    from scipy.linalg.blas import dtrsm
    from numpy.linalg import cholesky

# Opening of output.txt file
OUTPUT_FILE = open(pccfg.datadir+'output.txt', 'w')

# Global
VARIABLES = np.array([])
D = {}
DC = {}


def pcprint(message):
    print(message)
    OUTPUT_FILE.write(message+'\n')
    return


def residuals(var):
    """Calculate the residuals as a function of the variables vector."""
    index = 0
    for i, dlab in enumerate(pccfg.list_sites):
        D[dlab].variables = var[index:index+np.size(D[dlab].variables)]
        index = index+np.size(D[dlab].variables)
        D[dlab].model(D[dlab].variables)
#    pccfg.nb_runs = pccfg.nb_runs + 1
    gc.collect()
    return resid()


def resid():
    """Calculate the residuals without recalculating the model."""
    resi = np.array([])
    for i, dlab in enumerate(pccfg.list_sites):
        resi = np.concatenate((resi, D[dlab].variables))
        resi = np.concatenate((resi, D[dlab].residuals()))
        for j, dlab2 in enumerate(pccfg.list_sites):
            # Note that if I put a new i loop here, to separate the D and DC
            # terms, the model runs slower
            if j < i:
                resi = np.concatenate((resi, DC[dlab2+'-'+dlab].residuals()))
    return resi

def obs_resid():
    """Calculate the observation residuals without recalculating the model."""
    resi = np.array([])
    for i, dlab in enumerate(pccfg.list_sites):
        resi = np.concatenate((resi, D[dlab].residuals()))
        for j, dlab2 in enumerate(pccfg.list_sites):
            # Note that if I put a new i loop here, to separate the D and DC
            # terms, the model runs slower
            if j < i:
                resi = np.concatenate((resi, DC[dlab2+'-'+dlab].residuals()))
    return resi

def prior_resid():
    """Calculate the residuals without recalculating the model."""
    resi = np.array([])
    for i, dlab in enumerate(pccfg.list_sites):
        resi = np.concatenate((resi, D[dlab].variables))
    return resi

def residuals_plot():
    """Plot the histogram of the residuals."""
    
    if pccfg.show_prior_residuals:
        fig, ax1 = mpl.subplots()
        mpl.title('Global residuals')
        mpl.xlabel('Residuals (no unit)')
        mpl.ylabel('Probability density')
        resi = resid()
        rms = m.sqrt(np.sum(resi**2)/len(resi))
        mini = np.min(resi, initial=0)
        maxi = np.max(resi, initial=0)
        student = stats.t.fit(resi)
        mpl.hist(resi, bins=40, range=(-4., 4.), density=True, 
                 label=f"RMS: {rms:.3}, min: {mini:.3}, max: {maxi:.3},\n"
                 f"loc: {student[1]:.3}, scale: {student[2]:.3}, df: {student[0]:.3e}")
        x_low, x_up, y_low, y_up = mpl.axis()
        mpl.axis((-4., 4., y_low, y_up))
        mpl.legend()
        mpl.savefig(pccfg.datadir+'/residuals.'+pccfg.fig_format,
                    format=pccfg.fig_format, bbox_inches='tight')
        if not pccfg.show_figures:
            mpl.close()

    if pccfg.show_prior_residuals:
        fig, ax1 = mpl.subplots()
        mpl.title('Prior residuals')
        mpl.xlabel('Residuals (no unit)')
        mpl.ylabel('Probability density')
        resi = prior_resid()
        rms = m.sqrt(np.sum(resi**2)/len(resi))
        mini = np.min(resi, initial=0)
        maxi = np.max(resi, initial=0)
        student = stats.t.fit(resi)
        mpl.hist(resi, bins=40, range=(-4., 4.), density=True, 
                 label=f"RMS: {rms:.3}, min: {mini:.3}, max: {maxi:.3},\n"
                 f"loc: {student[1]:.3}, scale: {student[2]:.3}, df: {student[0]:.3e}")
        x_low, x_up, y_low, y_up = mpl.axis()
        mpl.axis((-4., 4., y_low, y_up))
        mpl.legend()
        mpl.savefig(pccfg.datadir+'/prior_residuals.'+pccfg.fig_format,
                    format=pccfg.fig_format, bbox_inches='tight')
        if not pccfg.show_figures:
            mpl.close()

    fig, ax1 = mpl.subplots()
    mpl.title('Observation residuals')
    mpl.xlabel('Residuals (no unit)')
    mpl.ylabel('Probability density')
    resi = obs_resid()
    rms = m.sqrt(np.sum(resi**2)/len(resi))
    mini = np.min(resi, initial=0)
    maxi = np.max(resi, initial=0)
    student = stats.t.fit(resi)
    mpl.hist(resi, bins=40, range=(-4., 4.), density=True, 
             label=f"RMS: {rms:.3}, min: {mini:.3}, max: {maxi:.3},\n"
             f"loc: {student[1]:.3}, scale: {student[2]:.3}, df: {student[0]:.3e}")
    x_low, x_up, y_low, y_up = mpl.axis()
    mpl.axis((-4., 4., y_low, y_up))
    mpl.legend()
    mpl.savefig(pccfg.datadir+'/obs_residuals.'+pccfg.fig_format,
                format=pccfg.fig_format, bbox_inches='tight')
    if not pccfg.show_figures:
        mpl.close()
        
def cost_function(var):
    """Calculate the cost function terms related to a pair of sites."""
    res = residuals(var)
    cost = dot(res, np.transpose(res)) / 2.
    return cost


def jacob_column(resizero, dlabj, k):
    delta = m.sqrt(np.finfo(float).eps)  # Stolen from the leastsq code
    D[dlabj].variables[k] += delta
    D[dlabj].model(D[dlabj].variables)
    deriv = [np.array([])]
    index = 0
    for i, dlab in enumerate(pccfg.list_sites):
        index = index+len(D[dlab].variables)
        if dlabj == dlab:
            der = np.zeros(len(D[dlab].variables))
            der[k] = 1.
            deriv.append(der)
            der = (D[dlab].residuals() -
                   resizero[index:index+RESI_SIZE[i, i]]) / delta
            deriv.append(der)
        else:
            deriv.append(np.zeros(len(D[dlab].variables)))
            deriv.append(np.zeros(RESI_SIZE[i, i]))
        index = index+RESI_SIZE[i, i]
        for j, dlab2 in enumerate(pccfg.list_sites):
            if j < i:
                if dlabj == dlab or dlabj == dlab2:
                    der = (DC[dlab2 + '-' + dlab].residuals() -
                           resizero[index:index+RESI_SIZE[j, i]])/delta
                    deriv.append(der)
                else:
                    deriv.append(np.zeros(RESI_SIZE[j, i]))
                index = index+RESI_SIZE[j, i]
    D[dlabj].variables[k] -= delta
    return np.concatenate(deriv)


def jacobian_analytical(var):
    """Calculate the Jacobian of each residual term
    with analytical formulas."""
    jac_list = []
    for k, dlabj in enumerate(pccfg.list_sites):
        D[dlabj].corrected_jacobian(at_obs=True)
        deriv = []
        for i, dlab in enumerate(pccfg.list_sites):
            if dlabj == dlab:
                deriv.append(np.diag(np.ones(len(D[dlab].variables))))
                deriv.append(D[dlab].residuals_jacobian())
            else:
                deriv.append(np.zeros((len(D[dlabj].variables),
                                       len(D[dlab].variables))))
                deriv.append(np.zeros((len(D[dlabj].variables),
                                       RESI_SIZE[i, i])))
            for j, dlab2 in enumerate(pccfg.list_sites):
                if j < i:
                    if dlabj == dlab:
                        deriv.append(DC[dlab2+'-'+dlab].residuals_jacobian2())
                    elif dlabj == dlab2:
                        deriv.append(DC[dlab2+'-'+dlab].residuals_jacobian1())
                    else:
                        deriv.append(np.zeros((len(D[dlabj].variables),
                                               RESI_SIZE[j, i])))
        jac_list.append(np.concatenate(deriv, axis=1))
        D[dlabj].corrected_jacobian_free()
    jacob = np.concatenate(jac_list)
#    print(np.shape(jacob), np.shape(resid()), len(VARIABLES))
    return np.transpose(jacob)


def jacobian_blocks():
    """Blocks of the Jacobian of the observation residuals.

    jac[i, i] is the derivative of the residuals of site i wrt the variables of
    site i. For i != j, jac[i, j] is the derivative of the residuals of the
    site pair made of sites i and j wrt the variables of site j. Each block
    has shape (nb_variables, nb_residuals).
    The blocks are computed one site at a time, freeing the Jacobian of the
    corrected model of a site before computing the next one, to limit memory.
    """
    nb_sites = len(pccfg.list_sites)
    jac = np.array([[None for _ in range(nb_sites)] for _ in range(nb_sites)])
    for k, dlabk in enumerate(pccfg.list_sites):
        D[dlabk].corrected_jacobian(at_obs=True)
        jac[k, k] = D[dlabk].residuals_jacobian()
        for l, dlabl in enumerate(pccfg.list_sites):
            if l < k:
                # Pair l-k: site k is the second site of the pair.
                jac[l, k] = DC[dlabl+'-'+dlabk].residuals_jacobian2()
            elif l > k:
                # Pair k-l: site k is the first site of the pair.
                jac[l, k] = DC[dlabk+'-'+dlabl].residuals_jacobian1()
        D[dlabk].corrected_jacobian_free()
    return jac


def jacobian_obs():
    """Jacobian of the observation residuals only, as a dense (m x n) matrix,
    where m is the number of observation residuals and n the number of
    variables. The prior part of the Jacobian (the identity) is left out."""
    var_index = np.concatenate(([0], np.cumsum([np.size(D[dlab].variables)
                                                for dlab in pccfg.list_sites])))
    # First row of the residuals of each site (k, k) and site pair (j, k), j < k
    first_row = {}
    row = 0
    for i in range(len(pccfg.list_sites)):
        first_row[i, i] = row
        row = row+RESI_SIZE[i, i]
        for j in range(i):
            first_row[j, i] = row
            row = row+RESI_SIZE[j, i]
    obsjac = np.zeros((RESI_SIZE_TOT-VAR_SIZE, VAR_SIZE))

    def fill(key, block, k):
        """Put block (nb_variables of site k x nb_residuals of key) in obsjac."""
        obsjac[first_row[key]:first_row[key]+RESI_SIZE[key],
               var_index[k]:var_index[k+1]] = np.transpose(block)

    # One site at a time, filling obsjac directly, to limit memory.
    for k, dlabk in enumerate(pccfg.list_sites):
        D[dlabk].corrected_jacobian(at_obs=True)
        fill((k, k), D[dlabk].residuals_jacobian(), k)
        for l, dlabl in enumerate(pccfg.list_sites):
            if l < k:
                fill((l, k), DC[dlabl+'-'+dlabk].residuals_jacobian2(), k)
            elif l > k:
                fill((k, l), DC[dlabk+'-'+dlabl].residuals_jacobian1(), k)
        D[dlabk].corrected_jacobian_free()
    return obsjac


def optimize_tr_woodbury(var, max_iter=500):
    """Trust-region Gauss-Newton optimization with exact steps (Woodbury identity).

    The residuals are r = [var; r_obs(var)], so the Jacobian is J = [I; A],
    with A (m x n) the Jacobian of the observation residuals, m << n.
    The trust-region subproblem min |r + J step| subject to |step| <= radius
    is solved exactly: step(lam) = -((1+lam) I_n + A^T A)^-1 g, with
    g = J^T r = var + A^T r_obs and lam >= 0 the smallest value such that
    |step| <= radius. With K = A A^T (m x m, computed once per Jacobian),
    b = A g, s = 1+lam and y = (s I_m + K)^-1 b (one Cholesky factorization):
        step(lam) = -(g - A^T y) / s
        |step|^2 s^2 = h(s) = |g|^2 - 2 b.y + y.K y
        h'(s) = 2 y.y - 2 (K y).(s I_m + K)^-1 y
    lam is found by Newton iterations on 1/|step(lam)| - 1/radius (Moré and
    Sorensen), which is concave in lam so that, started from a lam below the
    solution, the iterations increase monotonically towards it. They stop
    when |step| is within 1% of the radius.
    Radius update and termination as in scipy's least_squares (trf), with
    ftol = xtol = gtol = pccfg.tol.
    """
    tol = pccfg.tol
    resi = residuals(var)
    cost = dot(resi, resi)/2
    nfev = 1
    radius = np.linalg.norm(var)
    if radius == 0:
        radius = 1.
    termination = 'The maximum number of iterations is exceeded.'
    print(f"{'Iteration':>10s} {'nfev':>6s} {'Cost':>14s} {'Cost reduction':>15s}"
          f" {'Step norm':>11s} {'Optimality':>11s} {'Radius':>10s} {'ratio':>7s}")
    jac_current = False
    for iteration in range(max_iter):
        if not jac_current:
            obsjac = None  # free the previous Jacobian before computing the new one
            obsjac = jacobian_obs()
            grad = var + dot(np.transpose(obsjac), resi[OBS_ROWS])
            optimality = np.max(np.abs(grad))
            if optimality < tol:
                termination = '`gtol` termination condition is satisfied.'
                break
            kmat = dot(obsjac, np.transpose(obsjac))
            b_vec = dot(obsjac, grad)
            grad2 = dot(grad, grad)
            jac_current = True
            lam = 0.
        # After a rejected step the radius is smaller than the last step norm,
        # so the last lam is still below the solution: start from it.

        def solve(lam):
            mmat = kmat.copy()
            mmat.flat[::len(mmat)+1] += 1.+lam
            factor = cho_factor(mmat, overwrite_a=True, check_finite=False)
            y_vec = cho_solve(factor, b_vec, check_finite=False)
            k_y = dot(kmat, y_vec)
            h_val = max(grad2 - 2.*dot(b_vec, y_vec) + dot(y_vec, k_y), 1e-300)
            return factor, y_vec, k_y, h_val

        factor, y_vec, k_y, h_val = solve(lam)
        for _ in range(20):
            s_val = 1.+lam
            norm2 = h_val/s_val**2
            if norm2 <= radius**2*1.0201 and (lam == 0. or norm2 >= radius**2*0.9801):
                break
            dh_val = 2.*dot(y_vec, y_vec) \
                - 2.*dot(k_y, cho_solve(factor, y_vec, check_finite=False))
            dnorm2 = dh_val/s_val**2 - 2.*h_val/s_val**3
            phi = 1./np.sqrt(norm2) - 1./radius
            dphi = -0.5*norm2**-1.5*dnorm2
            lam = max(lam - phi/dphi, 0.)
            factor, y_vec, k_y, h_val = solve(lam)
        step = -(grad - dot(np.transpose(obsjac), y_vec)) / (1.+lam)
        step_norm = np.linalg.norm(step)
        a_step = dot(obsjac, step)
        predicted = -(dot(grad, step) + (dot(step, step) + dot(a_step, a_step))/2)
        var_new = var + step
        resi_new = residuals(var_new)
        nfev = nfev + 1
        cost_new = dot(resi_new, resi_new)/2
        cost_reduction = cost - cost_new
        ratio = cost_reduction/predicted if predicted > 0 else 0.
        if ratio < 0.25:
            radius = 0.25 * step_norm
        elif ratio > 0.75 and lam > 0.:
            radius = 2. * radius
        print(f"{iteration+1:10d} {nfev:6d} {min(cost, cost_new):14.6e} {cost_reduction:15.6e}"
              f" {step_norm:11.4e} {optimality:11.4e} {radius:10.3e} {ratio:7.3f}")
        if cost_reduction > 0:
            x_norm = np.linalg.norm(var)
            var, resi, cost = var_new, resi_new, cost_new
            jac_current = False
            if cost_reduction < tol * cost and ratio > 0.25:
                termination = '`ftol` termination condition is satisfied.'
                break
            if step_norm < tol * (tol + x_norm):
                termination = '`xtol` termination condition is satisfied.'
                break
        elif step_norm < tol * (tol + np.linalg.norm(var)):
            termination = '`xtol` termination condition is satisfied.'
            break
    print(termination)
    print(f'Function evaluations {nfev}, final cost {cost:.4e}, '
          f'first-order optimality {optimality:.2e}.')
    # Leave the model in the state of the returned variables.
    residuals(var)
    return var


def jacobian_semi_adjoint(var):

    jac = jacobian_blocks()

    def mv(v):

        index = 0
        resi = np.array([])
        for i, dlab in enumerate(pccfg.list_sites):
            # Why do we need to sometimes flatten here? Strange.
            D[dlab].var_delta = v[index:index+np.size(D[dlab].variables)]\
                .ravel()
            index = index+np.size(D[dlab].variables)
        for i, dlab in enumerate(pccfg.list_sites):
            # Why do we need to sometimes flatten here? Strange.
            resi = np.concatenate((resi, D[dlab].var_delta))
            resi = np.concatenate((resi, dot(np.transpose(jac[i, i]),
                                                D[dlab].var_delta)))
            for j, dlab2 in enumerate(pccfg.list_sites):
                # Note that if I put a new i loop here,
                # to separate the D and DC terms, the model runs slower
                if j < i:
                    resi = np.concatenate((resi,
                                           dot(np.transpose(jac[j, i]),
                                                  D[dlab].var_delta) +
                                           dot(np.transpose(jac[i, j]),
                                                  D[dlab2].var_delta)))

        return resi

    def rmv(v):

        vari = []
        for k, dlabj in enumerate(pccfg.list_sites):
            vari = vari + [np.zeros(np.size(D[dlabj].variables))]

        index = 0
        for i, dlab in enumerate(pccfg.list_sites):
            vari[i] = v[index:index+np.size(D[dlab].variables)].ravel()
            index = index+np.size(D[dlab].variables)
            vari[i] = vari[i] +\
                dot(jac[i, i], v[index:index+RESI_SIZE[i, i]])
            # vari[i] = vari[i] +
            # D[dlab].residuals_adj( v[index:index+RESI_SIZE[i,i]])
            index = index+RESI_SIZE[i, i]
            for j, dlab2 in enumerate(pccfg.list_sites):
                if j < i:
                    vari[i] = vari[i] + dot(jac[j, i],
                                               v[index:index+RESI_SIZE[j, i]])
                    vari[j] = vari[j]+dot(jac[i, j],
                                             v[index:index+RESI_SIZE[j, i]])
                    index = index + RESI_SIZE[j, i]

        vari = np.concatenate(vari)

        return vari
#        return dot(np.transpose(jac), v)

    return LinearOperator((RESI_SIZE_TOT, VAR_SIZE), matvec=mv, rmatvec=rmv)


def jacobian_adjoint(var):
    """Full adjoint method. Not ready yet."""
    # FIXME: Adjoint give slightly more iterations than semi_adjoint
    # on the med exp.
    # Check what is the issue.
    print('Full adjoint is not ready yet. Exiting.')
    sys.exit()

    jac = np.array([[None for _ in range(len(pccfg.list_sites))]
                    for _ in range(len(pccfg.list_sites))])
    for i, dlab in enumerate(pccfg.list_sites):
        D[dlab].corrected_jacobian(at_obs=True)
        for j, dlab2 in enumerate(pccfg.list_sites):
            if j == i:
                jac[i, i] = D[dlab].residuals_jacobian()
            if j < i:
                jac[j, i] = DC[dlab2+'-'+dlab].residuals_jacobian2()
                jac[i, j] = DC[dlab2+'-'+dlab].residuals_jacobian1()

    def mv(v):

        index = 0
        resi = np.array([])
        for i, dlab in enumerate(pccfg.list_sites):
            # Why do we need to sometimes flatten here? Strange.
            D[dlab].var_delta = v[index:index+np.size(D[dlab].variables)]\
                .ravel()
            index = index+np.size(D[dlab].variables)
            resi = np.concatenate((resi, D[dlab].var_delta))
            D[dlab].model_delta(D[dlab].var_delta)
            resi = np.concatenate((resi, D[dlab].residuals_delta()))
            for j, dlab2 in enumerate(pccfg.list_sites):
                # Note that if I put a new i loop here,
                # to separate the D and DC terms, the model runs slower
                if j < i:
                    resi = np.concatenate((resi,
                                           DC[dlab2 + '-' +
                                              dlab].residuals_delta()))
        return resi

    def rmv(v):

        vari =[]
        for k, dlabj in enumerate(pccfg.list_sites):
            vari = vari + [np.zeros(np.size(D[dlabj].variables))]

        index = 0
        for i, dlab in enumerate(pccfg.list_sites):
            vari[i] = v[index:index+np.size(D[dlab].variables)].ravel()
            index = index+np.size(D[dlab].variables)
            vari[i] = vari[i] + dot(jac[i,i], v[index:index+RESI_SIZE[i,i]])
#            vari[i] = vari[i] + D[dlab].residuals_adj( v[index:index+RESI_SIZE[i,i]])
            index = index+RESI_SIZE[i,i]
            for j, dlab2 in enumerate(pccfg.list_sites):
                if j < i:
                    vari[i] = vari[i]+dot(jac[j,i],
                        v[index:index+RESI_SIZE[j,i]])
                    vari[j] = vari[j]+dot(jac[i,j],
                        v[index:index+RESI_SIZE[j,i]])
                    index = index + RESI_SIZE[j,i]
        
        vari = np.concatenate(vari)

        return vari        
#        return dot(np.transpose(jac), v)
    
    return LinearOperator((RESI_SIZE_TOT, VAR_SIZE), matvec=mv, rmatvec=rmv)

def jacobian_semi_analytical(var):
    """Calculate the Jacobian with a finite difference scheme for each block."""
    resizero = residuals(var)
    jac_list = []
    for k, dlabj in enumerate(pccfg.list_sites):
        if pccfg.is_parallel:
            list_args = list(range(len(D[dlabj].variables)))
            if __name__ == "__main__":
                with multiprocessing.Pool(pccfg.nb_nodes) as pool:
                    results = pool.map(partial(jacob_column, resizero, dlabj),
                                               list_args)
                jac_list.append(results)
        else:
            for l in range(len(D[dlabj].variables)):
#                jacob = np.vstack((jacob, jacob_column(resizero, dlabj, l)))
                jac_list.append(np.array([jacob_column(resizero, dlabj, l)]))
        D[dlabj].model(D[dlabj].variables)
    jacob = np.concatenate(jac_list)
    return np.transpose(jacob)

def jacobian_numerical(var):
    """Calculate the Jacobian with a finite difference scheme."""
    zeropred = residuals(var)
    derivparams = []
    results = []
    delta = m.sqrt(np.finfo(float).eps) #Stolen from the leastsq code
    #fixme: This loop is probably sub-optimal. Have a look at what does leastsq to improve this.
#        results.append(residuals(derivparams))
    if pccfg.is_parallel:
        for i in range(len(var)):
            copy = np.array(var)
            copy[i] += delta
            derivparams.append(copy)
        if __name__ == "__main__":
            pool = multiprocessing.Pool(pccfg.nb_nodes)
        results = pool.map(residuals, derivparams)
        derivs = [(r - zeropred)/delta for r in results]
    else:
        list_derivs = []
        for i in range(len(var)):
            copy = np.array(var)
            copy[i] += delta
            list_derivs.append(np.array([(residuals(copy)-zeropred)/delta]))
        derivs = np.concatenate(list_derivs)
    return np.transpose(derivs)

##MAIN

##Initialisation
RESI_SIZE = np.empty((np.size(pccfg.list_sites), np.size(pccfg.list_sites)), dtype=int)

for di, dlabel in enumerate(pccfg.list_sites):

    print('Initialization of site '+dlabel)

    D[dlabel] = Site(dlabel)
    D[dlabel].model(D[dlabel].variables)
#    D[dlabel].a_init=D[dlabel].a
#    D[dlabel].lid_init=D[dlabel].lid
    D[dlabel].write_init()
#    D[dlabel].display_init()
    VARIABLES = np.concatenate((VARIABLES, D[dlabel].variables))
    RESI_SIZE[di, di] = np.size(D[dlabel].residuals())

for di, dlabel in enumerate(pccfg.list_sites):
    for dj, dlabel2 in enumerate(pccfg.list_sites):
        if dj < di:
            print('Initialization of site pair '+dlabel2+'-'+dlabel)
            DC[dlabel2+'-'+dlabel] = SitePair(D[dlabel2], D[dlabel])
#            DC[dlabel2+'-'+dlabel].display_init()
            RESI_SIZE[dj, di] = np.size(DC[dlabel2+'-'+dlabel].residuals())

VAR_SIZE = len(VARIABLES)
RESI_SIZE_TOT = len(resid())
# Mask of the observation residuals in the full residuals vector
# (the other residuals are the variables themselves, i.e. the prior).
OBS_ROWS = np.ones(RESI_SIZE_TOT, dtype=bool)
INDEX = 0
for di, dlabel in enumerate(pccfg.list_sites):
    OBS_ROWS[INDEX:INDEX+np.size(D[dlabel].variables)] = False
    INDEX = INDEX+np.size(D[dlabel].variables)+np.sum(RESI_SIZE[:di+1, di])
pcprint('Size of VARIABLES vector: '+ str(VAR_SIZE))
pcprint('Size of RESIDUALS vector: '+ str(RESI_SIZE_TOT))

##Optimization
START_TIME_OPT = time.perf_counter()
pcprint('Initial cost function: '+ str(cost_function(VARIABLES)))
#print(jacobian_semi_analytical(VARIABLES))
#print(jacobian_analytical(VARIABLES))
if pccfg.opt_method == 'leastsq':
    pccfg.opt_method = 'trf'
    pccfg.is_parallel = False
elif pccfg.opt_method == 'leastsq-parallel':
    pccfg.opt_method = 'trf'
    pccfg.is_parallel = True
if pccfg.opt_method == "trf" or pccfg.opt_method == 'lm':
    print('Optimization by:', pccfg.opt_method)
    if pccfg.opt_method == 'trf':
        print('tr_solver:', pccfg.tr_solver)
    print('Jabobian:', pccfg.jacobian)
    if pccfg.jacobian == 'automatic':
        jac = '2-point'
    else:
        jac = eval('jacobian_'+pccfg.jacobian)
    OptimizeResult = least_squares(residuals, VARIABLES, method=pccfg.opt_method,
                                   jac=jac,
                                   tr_solver=pccfg.tr_solver, tr_options=pccfg.tr_options,
                                   xtol=pccfg.tol, ftol=pccfg.tol, gtol=pccfg.tol, verbose=2)
    VARIABLES = OptimizeResult.x
    pcprint('Optimized cost function: ' + str(cost_function(VARIABLES)))
    pcprint('Optimization execution time: ' + str(time.perf_counter() - START_TIME_OPT) + ' seconds')
    if pccfg.jacobian == 'adjoint' or pccfg.jacobian == 'semi_adjoint':
        print('Calculating observation Jacobian matrix.')
        OBSJAC = jacobian_obs()
    else:
        OBSJAC = np.asarray(OptimizeResult.jac)[OBS_ROWS, :]
    OptimizeResult = None
elif pccfg.opt_method == 'tr_woodbury':
    print('Optimization by: trust region with exact Woodbury steps')
    VARIABLES = optimize_tr_woodbury(VARIABLES)
    pcprint('Optimized cost function: ' + str(cost_function(VARIABLES)))
    pcprint('Optimization execution time: ' + str(time.perf_counter() - START_TIME_OPT) + ' seconds')
    print('Calculating observation Jacobian matrix.')
    OBSJAC = jacobian_obs()
elif pccfg.opt_method == 'none':
    print('No optimization')
    VARIABLES = np.zeros(np.size(VARIABLES))
    OBSJAC = np.zeros((0, np.size(VARIABLES)))
else:
    print(pccfg.opt_method, ': Optimization method not recognized.')
    sys.exit()
#print 'solution: ',VARIABLES

# Posterior covariance of the (whitened) variables, with A = OBSJAC (m x n):
#     C = (I_n + A^T A)^-1 = I_n - A^T (I_m + A A^T)^-1 A = I_n - W^T W,
# with W = L^-1 A and L L^T = I_m + A A^T (Woodbury identity).
# Only m x m and m x n matrices are formed, m being the number of observation
# residuals, which does not depend on the resolution of the correction grids.
print('Woodbury factorisation of the posterior covariance matrix')
if np.shape(OBSJAC)[0] > 0:
    K_CHOL = cholesky(dot(OBSJAC, np.transpose(OBSJAC)) +
                      np.eye(np.shape(OBSJAC)[0]))
    if pccfg.is_jax:
        COV_W = solve_triangular(K_CHOL, OBSJAC, lower=True)
    else:
        # In place, to avoid a second m x n matrix: W^T = A^T L^-T is solved
        # on A^T, which is Fortran-contiguous.
        COV_W = np.transpose(dtrsm(1., np.asfortranarray(K_CHOL), np.transpose(OBSJAC),
                                   side=1, lower=1, trans_a=1, overwrite_b=1))
    K_CHOL = None
else:
    COV_W = OBSJAC
OBSJAC = None

INDEXSITE = 0
for dlabel in pccfg.list_sites:
    SIZESITE = np.size(D[dlabel].variables)
    D[dlabel].variables = VARIABLES[INDEXSITE:INDEXSITE+SIZESITE]
    D[dlabel].cov_w = COV_W[:, INDEXSITE:INDEXSITE+SIZESITE]
    INDEXSITE = INDEXSITE+SIZESITE
for dlabel in pccfg.list_sites:
    print('Confidence intervals for '+dlabel)
    if pccfg.calc_errors:
        D[dlabel].sigma()
    D[dlabel].cov_w = None
COV_W = None

# Final display and output
print('Figures, outliers detection and saving')
for di, dlabel in enumerate(pccfg.list_sites):
    print('Figures, outliers detection and saving of', dlabel)
    D[dlabel].save()
    D[dlabel].figures()
for di, dlabel in enumerate(pccfg.list_sites):
    for dj, dlabel2 in enumerate(pccfg.list_sites):
        if dj < di:
            print('Display of '+dlabel2+'-'+dlabel+' site pair')
            DC[dlabel2+'-'+dlabel].figures()

# Plotting histogram of residuals
residuals_plot()

print('Checking for air age inversion')
for di, dlabel in enumerate(pccfg.list_sites):
    if D[dlabel].check_airage_inversion():
        print("WARNING: air age inversion for", dlabel)

# Program execution time
pcprint('Program execution time: '+str(time.perf_counter()-START_TIME)+' seconds')
if os.name != 'nt':
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pcprint('Max memory usage: '+str(mem)+' kbytes')
# else:
#     process = psutil.Process(os.getpid())
#     mem = int(process.memory_info().rss / 1024)

if pccfg.show_figures:
    mpl.show()

# Closing output file
OUTPUT_FILE.close()
