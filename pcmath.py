"""
Created on Thu Feb  7 10:00:12 2019
Some mathematical functions for paleochrono.
@author: parrenif
"""
import numpy as np
import math as m
from numpy.linalg import cholesky
from scipy.linalg import cholesky_banded
import scipy.sparse
#from numba import jit

# @jit
# def interp(x, xp, fp, left=None, right=None):
#     if left==None:
#         left=fp[0]
#     if right==None:
#         right=fp[-1]
#     return np.interp(x, xp, fp, left, right)

def interp_lin_aver(x_out, x_in, y_in):
    """Return a linear interpolation of a (x_in,y_in) series at x_out abscissas with averaging."""
    y_out = np.nan*np.zeros(np.size(x_out)-1)
    if x_out[0] < min(x_in):
        x_mod = np.concatenate((np.array([x_out[0]]), x_in))
        y_mod = np.concatenate((np.array([y_in[0]]), y_in))
    else:
        x_mod = x_in+0
        y_mod = y_in+0
    if x_out[-1] > max(x_in):
        x_mod = np.concatenate((x_mod, np.array([x_out[-1]])))
        y_mod = np.concatenate((y_mod, np.array([y_in[-1]])))
    for i in range(np.size(x_out)-1):
        x_loc = x_mod[np.where(np.logical_and(x_mod > x_out[i], x_mod < x_out[i+1]))]
        x_loc = np.concatenate((np.array([x_out[i]]), x_loc, np.array([x_out[i+1]])))
        y_loc = np.interp(x_loc, x_mod, y_mod)
        y_out[i] = np.sum((y_loc[1:]+y_loc[:-1])/2*(x_loc[1:]-x_loc[:-1]))/(x_out[i+1]-x_out[i])
    return y_out

def interp_stair_aver(x_out, x_in, y_in):
    """Return a staircase interpolation of a (x_in,y_in) series at x_out abscissas with averaging.
    """
    x_mod = x_in+0
    y_mod = y_in+0
    if x_out[0] < x_in[0]:
        x_mod = np.concatenate((np.array([x_out[0]]), x_mod))
        y_mod = np.concatenate((np.array([y_in[0]]), y_mod))
    if x_out[-1] > x_in[-1]:
        x_mod = np.concatenate((x_mod, np.array([x_out[-1]])))
        y_mod = np.concatenate((y_mod, np.array([y_in[-1]])))
    y_int = np.cumsum(np.concatenate((np.array([0]), y_mod[:-1]*(x_mod[1:]-x_mod[:-1]))))
#Maybe this is suboptimal since we compute twice g(xp[i]):
    y_out = (np.interp(x_out[1:], x_mod, y_int)-np.interp(x_out[:-1], x_mod, y_int))/\
            (x_out[1:]-x_out[:-1])
    return y_out

def interp_stair(x, xp, yp): # FIXME: use the same notation for the other function in pcmath
    indices = np.searchsorted(xp, x, side='right')
    y = np.concatenate(([0], yp)) # FIXME: use this formulation in other concatenate.
    return y[indices]

def interp_lin_slope(x, xp, yp):
    indices = np.searchsorted(xp, x, side='right')
    y = np.concatenate(([0], (yp[1:]-yp[:-1])/(xp[1:]-xp[:-1]), [0])) # FIXME: use this formulation in other concatenate.
    return y[indices]

def gaussian(x_in):
    """Return the value of the gaussian function (no multiplicative constant)
    at a given x_in abscissa."""
    return np.exp(-x_in**2/2)

def grid(para):
    start = para['start']
    end = para['end']
    try:
        nb_steps = para['nb_steps']
    except KeyError:
        resolution = para['resolution']
        nb_steps = m.floor((end-start)/resolution)
        end = start + resolution * nb_steps
    if para['type'] == 'regular':
        eps = (end-start)/nb_steps/2
        grid = np.arange(start, end+eps, (end-start)/nb_steps)
    elif para['type'] == 'linear':
        ratio = para['ratio']
        if ratio == None:
            ratio = 2/(nb_steps+1)
        eps = (1.-ratio)/nb_steps
        grid = np.arange(ratio, 2.-ratio+eps, (2.-2*ratio)/(nb_steps-1))
        grid = grid * (end-start)/nb_steps
        grid = np.cumsum(np.concatenate((np.array([start]), grid)))
    else:
        print('Type of grid not recognized.')
    try:
        inverted = para['inverted']
    except KeyError:
        inverted = False
    if inverted:
        grid = grid[::-1]
        grid = grid[:-1]-grid[1:]
        grid = np.cumsum(np.concatenate((np.array([start]), grid)))
    return grid

def truncation(grid, inf, sup):
    if inf == None:
        inf = grid[0]
    if sup == None:
        sup = grid[-1]
    grid = grid[np.logical_and(grid>=inf, grid<=sup)]
    return grid

def stretch(grid, start, end):
    grid = start + (grid-grid[0])/(grid[-1]-grid[0])*(end-start)
    return grid

def mean_distri(distri):
    return float(np.sum(distri[:,0]*distri[:,1])/np.sum(distri[:,1]))

def stdev_distri(distri):
    return m.sqrt(np.sum(distri[:,0]**2*distri[:,1])/np.sum(distri[:,1]) -mean_distri(distri)**2)


def correlation_cholesky(x, correlation, max_range, storage='auto'):
    """Lower Cholesky factor of the correlation matrix C[i, j] = correlation(x[i], x[j]).

    x is an increasing grid, correlation a vectorized function of two arrays and
    max_range the distance beyond which the correlation is zero (np.inf if it
    never vanishes).
    storage is 'dense', 'banded' or 'auto'. With 'auto', the banded storage is
    used if the correlation vanishes beyond a band narrower than a quarter of the
    grid, the dense storage otherwise.
    The factor is a numpy array if dense, a scipy.sparse CSC matrix if banded.
    """
    if storage not in ('auto', 'dense', 'banded'):
        raise ValueError("chol_storage must be 'auto', 'dense' or 'banded'.")
    size = len(x)
    band = None
    if storage != 'dense' and max_range < np.inf:
        # Half-width of the band: sub-diagonal k, and the following ones, are zero
        # as soon as the shortest distance between grid points on it reaches max_range.
        max_band = size-1 if storage == 'banded' else size//4
        band = 0
        while band < max_band and np.min(x[band+1:]-x[:size-band-1]) < max_range:
            band += 1
        if storage == 'auto' and band >= size//4:
            band = None
    if storage == 'banded' and band is None:
        raise ValueError("chol_storage 'banded' requires a correlation which vanishes "
                         "beyond a finite distance.")
    if band is None:
        return cholesky(correlation(x[:, None], x[None, :]))
    # Lower banded storage of scipy: diag_storage[k, j] = C[j+k, j].
    diag_storage = np.zeros((band+1, size))
    for k in range(band+1):
        diag_storage[k, :size-k] = correlation(x[k:], x[:size-k])
    chol = cholesky_banded(diag_storage, lower=True)
    return scipy.sparse.diags([chol[k, :size-k] for k in range(band+1)],
                              [-k for k in range(band+1)], format='csc')


def chol_dot(chol, vec):
    """Product of a (dense or sparse) Cholesky factor with a vector."""
    if scipy.sparse.issparse(chol):
        return chol @ vec
    return np.dot(chol, vec)


def chol_columns(chol, start, stop):
    """Columns start:stop of a (dense or sparse) Cholesky factor, as a dense or
    sparse matrix like the factor."""
    return chol[:, start:stop]


def interp_matrix(x_out, x_in):
    """Linear interpolation as a sparse matrix.

    Returns W, a sparse CSR matrix of shape (len(x_out), len(x_in)), such that
    W @ y equals np.interp(x_out, x_in, y) up to rounding (x_in increasing,
    values beyond the ends of x_in are the end values), and the boolean mask
    of the rows where x_out is NaN (the interpolation is then NaN).
    """
    x_in = np.asarray(x_in, dtype=float)
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    undefined = np.isnan(x_out)
    x_out = np.where(undefined, x_in[0], x_out)
    rows = np.arange(len(x_out))
    if len(x_in) == 1:
        return scipy.sparse.csr_matrix((np.ones(len(x_out)), (rows, np.zeros_like(rows))),
                                       shape=(len(x_out), 1)), undefined
    left = np.clip(np.searchsorted(x_in, x_out, side='right')-1, 0, len(x_in)-2)
    width = x_in[left+1]-x_in[left]
    weight = np.where(width > 0,
                      np.clip((x_out-x_in[left])/np.where(width > 0, width, 1.), 0., 1.),
                      (x_out >= x_in[left+1]).astype(float))
    data = np.concatenate((1.-weight, weight))
    keep = data != 0.
    matrix = scipy.sparse.csr_matrix(
        (data[keep], (np.concatenate((rows, rows))[keep], np.concatenate((left, left+1))[keep])),
        shape=(len(x_out), len(x_in)))
    return matrix, undefined


def chol_column(chol, i):
    """Column i of a (dense or sparse CSC) Cholesky factor, as a dense vector."""
    if scipy.sparse.issparse(chol):
        column = np.zeros(chol.shape[0])
        start, end = chol.indptr[i], chol.indptr[i+1]
        column[chol.indices[start:end]] = chol.data[start:end]
        return column
    return chol[:, i]
