paleochrono
===========

A statistical and physical model to optimize chronologies of paleoclimatic sites.


What this manual is and is not?
-------------------------------

This manual is a documentation on how to use the paleochrono software.  
It is _not_ a description of the paleochrono principles. Please read to the scientific articles
describing paleochrono for that purpose:\
Parrenin, F., Bouchet, M., Buizert, C., Capron, E., Corrick, E., Drysdale, R., Kawamura, K., Landais, A., Mulvaney, R., Oyabu, I., and Rasmussen, S. O.: 
The Paleochrono-1.1 probabilistic model to derive a common age model for several paleoclimatic sites using absolute and relative dating constraints, 
_Geoscientific Model Development_, 17, 8735–8750, https://doi.org/10.5194/gmd-17-8735-2024, 2024.
It is _not_ an operating system or python documentation.
Please use your operating system or python documentation instead.


Where can I get help on paleochrono?
------------------------------------

A mailing list has been set up on Google Groups:  
https://groups.google.com/forum/?hl=en#!forum/icechrono  
You just need a google account to access this mailing list.
You can also directly email to Frédéric Parrenin: frederic.parrenin@univ-grenoble-alpes.fr

How to download paleochrono?
----------------------------

Go here:  
https://github.com/parrenin/paleochrono/  
and click on the donwload button.  
In the downloaded folder, you will find the following files:
- `README.md`		: is the current documentation of paleochrono.
- `LICENCE`		: is the paleochrono licence file.
- `paleochrono.py`		: is the main paleochrono program that you will run.
- `pccfg.py`, pcmath.py, pcsite.py and pcsitepair.py	: are python modules used by paleochrono.py
- `Clean.py`		: is a python script to clean a dating experiment directory
- `convert_exp_header_in_txt.py` : is a python script to convert an old experiment to the new format with name columns for .txt files
- `AICC2023-Hulu`		: is an example experiment directory: it contains all the necessary
numerical settings, prior information and observations for the different ice cores in the AICC2023
dating experiment and for the MSD and MSL Hulu speleothem. It takes about 15 seconds to run on a
recent computer.
- `AICC2023` : is the experiment directory used to create the AICC2023 ice core chronology.
It uses the resolution of the published chronology and takes about 25 seconds and 0.8 GB of memory
to run on a recent laptop.
- `Hulu_MSL` : is an experiment directory used in the Paleochrono-1.1 article for only the Hulu/MSL speleothem.
It is a simple example that you can follow when you date only one record from a simple archive.
- `EN18208` and `EN18218` : are two one-site experiments with C14 ages.
- `tests` : contains scripts to check that a modification of the code does not change the results
(see the section on non-regression tests below).
- `environment.yml` : describes the conda environment needed to run paleochrono (see below).

What do I need to run paleochrono?
----------------------------------

Paleochrono is a scientific python3 software (python 3.11 or later). It uses the modules numpy,
scipy, matplotlib, pandas, pyyaml and, optionally for the calibration of C14 ages, iosacal (version
0.7 or later).

We recommend to install them in a dedicated conda environment, with the conda-forge channel.
If you do not have conda yet, install Miniforge, a minimal conda distribution which uses conda-forge
by default:
https://conda-forge.org/download/

Then, in a terminal (or the Miniforge prompt on Windows), create the `paleochrono` environment from
the `environment.yml` file provided in the paleochrono directory, and activate it:
```
conda env create -f environment.yml
conda activate paleochrono
```
To update it later: `conda env update -f environment.yml --prune`.
Paleochrono limits the linear algebra library (BLAS) to at most 6 threads, which is faster than
using all the cores of a large machine. To choose another value, set the environment variable
`OPENBLAS_NUM_THREADS` (or `MKL_NUM_THREADS` with MKL) before running paleochrono.
Avoid mixing packages of Anaconda's `defaults` channel and of conda-forge in the same environment:
the solver may then be unable to update some packages.


How to run paleochrono?
---------------------

In a terminal, with the `paleochrono` environment activated:

```
cd path-to-paleochrono
python paleochrono.py exp_directory/
```
You can also run it from ipython (or the spyder IDE) with `run paleochrono.py exp_directory/`.

where `path-to-paleochrono` is the directory containing paleochrono and `exp_directory` is the name of
your experiment directory. 
A few experiment directories are provided for you convenience.
You can for example try the `Hulu_MSL` experiment, it takes a few seconds to run.

What are the outputs of a run:
------------------------------

If the run went correctly, it has created output files.

In the main directory, you have the following output file:
- `output.txt`: contains the size of the residuals and variables vectors, the initial and final
values of the cost function, the program execution times and the memory usage.
- `obs_residuals.pdf` : is a distribution diagram for the observations

The figures and output files of the sites and site pairs are produced in parallel, in one process per
site or site pair (at most one per processor core). They are produced sequentially when
`show_figures` is set to `True` in the general `parameters.yml` file, and on Windows.

In each site directory, you have the following output files:
- `output.txt`: is the main output file. It gives you the posterior estimates and
uncertainties of the three input variables (accumulation, LID and thinning) and of the output
 variables (ice age, air age, Δdepth, etc.). The header in the file tells you which column is which
 variable.
- `restart.bin`: is a restart file, which can be used to start an optimization experiment from the
result of a previous optimization experiment, for a faster convergence.
- `deposition.pdf`: is the deposition rate figure
- `deposition_log.pdf`: is the deposition rate figure with a log scale
- `age.pdf`: is the age for a non-ice-core archive
- `ice_age.pdf` and `air_age.pdf`: are the ice and air age figures for an ice core
- `delta_depth.pdf`: is the Δdepth figure for an ice core
- `ice_layer_thickness` and `air_layer_thickness.pdf`: are the ice and air layer thickness figures
for an ice core
- `lock_in_depth.pdf`: is the Lock-In Depth figure for an ice core
- `thinning.pdf`		: is the thinning figure for an ice core
- `obs_residuals.pdf` : is a distribution diagram for the observations related to this site

In each site-pair directory, you have the following output files:
- `synchro.pdf`: is the stratigraphic links figure for a pair of non-ice-cores archives
- `ice_synchro.pdf`: is the ice stratigraphic links figure when there is one ice core in the pair
- `air_synchro.pdf`: is the air stratigraphic links figure when there is one ice core in the pair
- `air_air_synchro.pdf`		: is the air-air stratigraphic links figure for a pair of ice cores
- `air_ice_synchro.pdf`		: is the air-ice stratigraphic links figure for a pair of ice cores
- `ice_air_synchro.pdf`		: is the ice-air stratigraphic links figure for a pair of ice cores
- `ice_ice_synchro.pdf`		: is the ice-ice stratigraphic links figure for a pair of ice cores
- `residuals.pdf` : is a distribution diagram for the observations of this site pair


How to clean an experiment directory after a run?
-------------------------------------------------

If your run was successful, it has produced output files and figure files.
To clean it from the results files, you can run the following command in ipython:

```
run Clean.py exp_directory/
```


What is the structure of an experiment directory?
-------------------------------------------------

You can have a look at the provided `Hulu_MSL` or `AICC2023-Hulu` directories.
`Hulu_MSL` is a simple experiment with one single site of a simple archive.
`AICC2023-Hulu` is a more complex experiment with several sites (simples and ice cores) combined together.
You need to specify your prior scenarios for deposition rate (in all cases) and LID and thinning
(for an ice core) and your age observations.

You have two general files:
- `parameters.yml`: contains general parameters for the
experiment
- `parameters_all_sites.yml`: defines site parameters that are the same
for all sites (there are overidded by site specific parameters).

Then you have one directory per site, which contains:
- `parameters.yml`: all the site specific parameters
- `deposition.txt`: depth / deporate (/ opt., rel_unc)
- `age_horizons.txt`: depth / age / age_unc for dated horizons for a simple archive
- `age_horizons_C14.txt`: depth / age / age_unc for C14-dated horizons for a simple archive
- `age_intervals.txt`: depth_top / depth_bot / duration / dur_unc for intervals for a simple archive
- `ice_age_horizons.txt`: depth / age / age_unc for ice dated horizons for an ice core
- `air_age_horizons.txt`: depth / age / age_unc for air dated horizons for an ice core
- `ice_age_intervals.txt`: depth_top / depth_bot / duration / dur_unc for ice intervals for an
ice core
- `air_age_intervals.txt`: depth_top / depth_bot / duration / dur_unc for air intervals for an
ice core
- `density.txt`: depth / rel_dens for an ice core
- `compaction_factor.txt`: depth / factor for a simple archive (optional file, factor=1 if absent)
- `lock_in_depth.txt`: depth / LID (/ opt., rel_unc) for an ice core
- `thinning.txt`: depth / thinning (/ opt., rel_unc) for an ice core
If the `rel_unc` column of `thinning.txt` is absent, the prior relative uncertainty of the
thinning is calculated with the shape given by the site parameter `sigma_thinning_shape`, scaled by
the site parameter `k`:
  - `'iedepth'` (default): proportional to the ice-equivalent depth, `k` at the bedrock;
  - `'uiedepth'`: proportional to the unthinned ice-equivalent depth, `k` at the bottom;
  - `'logthinning'`: `k*|ln(thinning)|`. Since ln(thinning) is the cumulative vertical strain,
    `k` is the relative error on the strain rate. This shape is smaller than the linear one in
    the upper part of the core.
  The log-evidence written in `output.txt` can help to choose the shape and `k`.
- `delta_depths.txt`: air_depth / Ddepth / Ddepth_unc for an ice core

Then you have one directory per site pair, which contains:
- `synchro_horizons.txt`: depth1 / depth2 / age_unc for stratigraphic links observations (two simple archives)
- `ice_synchro_horizons.txt`: depth1 / depth2 / age_unc for ice-ice stratigraphic links observations (one ice core, one simple archive)
- `air_synchro_horizons.txt`: depth1 / depth2 / age_unc for air-air stratigraphic links observations (one ice core, one simple archive)
- `iceice_synchro_horizons.txt`: depth1 / depth2 / age_unc for ice-ice stratigraphic links observations (two ice cores)
- `airair_synchro_horizons.txt`: depth1 / depth2 / age_unc for air-air stratigraphic links observations (two ice cores)
- `iceair_synchro_horizons.txt`: depth1 / depth2 / age_unc for ice-air stratigraphic links observations (two ice cores)
- `airice_synchro_horizons.txt`: depth1 / depth2 / age_unc for air-ice stratigraphic links observations (two ice cores)
For all these synchro files, you can add an optional `phasing` column to specify the age1-age2 phasing

The errors of the observations can be correlated, see below.

A few things you need to know to use paleochrono:
1) You can use whatever units you want but they need to be consistent. For example, if you use meters for the depths and years for the dated horizons, you need to use meters per years for the accumulation rates. 
2) The site specific parameters override the general parameters for all sites. In the very same way, the site-pair specific parameters override the general parameters for all site-pairs.
3) Most of these files are optional. If there is no file for an certain type of observations, that means that there is no observation of this type. By default, the errors of the observations are independent, with the standard deviation given in the observation file.
4) You can put comment at the end of `.yml` or `.txt` file after a # character. This is handy if you want to add a label to, e.g., a dated horizon.

New structure of data .txt files
---------------------------------
Starting April, 5th, 2025, we have a new structure for .txt files.
These files now have a header which contains the name of each column.
The names are specific and should be strictly equal to what Paleochrono expects.
This new structure has several advantages:
- the names in the header explains what each column is
- the columns can now be reordered, as long as the header corresponds (with the same separator)
- you can have your own descriptive columns, e.g., lab-id, method, author, etc.
- it is now possible to have several optional columns, which was not possible with the old format
The `convert_exp_header_in_txt.py` allows to convert an experiment to the new format.
It should work on most .txt files, but there might be corner cases which are not dealt with.
In this case, drop me an email with the file and I will adjust the script.

What is the structure of the general `parameters.yml` file?
--------------------------------------------------------

It contains the list of sites, the optimization method to be used and some settings for the figures.
It is where you define the names of your sites.
Have a look at the file `AICC2023-Hulu/parameters.yml`, it is commented.

The main parameters of the optimization are:
- `opt_method`: the optimization method.
  - `tr_woodbury` (default, recommended): a Gauss-Newton trust-region method where each step is
  computed exactly, using the fact that the number of observations is usually much smaller than
  the number of variables. It is fast and accurate. Its linear algebra uses matrices of size
  (number of observations)², so it becomes slow when the number of observations is not much smaller
  than the number of variables. The posterior uncertainties are computed in the same way, whatever
  the optimization method.
  - `trf`: the trust-region method of scipy's `least_squares`.
  - `lm`: the Levenberg-Marquardt method of scipy's `least_squares` (small experiments only, as it
  needs the full Jacobian matrix).
  - `none`: no optimization, the prior scenario is used.
- `tol` (default `1.e-8`): the tolerance for the termination of the optimization, on the relative
reduction of the cost function, the relative size of the step and the gradient.
With `tr_woodbury`, `1.e-8` gives ages within about 1e-4 (relative) of the optimum.
Note that the model is not perfectly smooth (it uses linear interpolations), so the gradient
cannot be made arbitrarily small.
- `jacobian` (default `semi_adjoint`): how the Jacobian is computed with `trf` and `lm`.
`tr_woodbury` always uses the analytical Jacobian.
- `tr_solver` (default `lsmr`) and `tr_options` (default `{'atol': 1.e-9, 'btol': 1.e-9}`): the
solver of the linear systems of `trf` and its options. With `lsmr`, the tolerances of `tr_options`
need to be tight for the optimizer to converge to the optimum.
- `calc_uncertainties` (default `True`): whether to calculate the posterior uncertainties. With `False`,
they are set to NaN in the outputs and the figures have no confidence intervals, which saves time
when only the optimum, the cost or the log-evidence matter (e.g. to compare prior hypotheses).


What is the structure of a site `parameters.yml` file?
---------------------------------------------------------

It defines age at the top of the core, the unthinned depth at the top of the core, the age equation grid, the correction functions grids and the type of representation of the prior accu scenario (linear or staircase). You can also define other parameters that are used to defined the covariance matrices of the priors.
Have a look at the files `AICC2023-Hulu/EDC/parameters.yml`, it is commented.

The `chol_storage` parameter (default `auto`) defines how the Cholesky factors of the prior
correlation matrices are stored. When the correlation functions vanish beyond a short distance,
these factors are banded and can be stored as sparse matrices, which saves memory and time at
high resolution. With `auto`, the banded storage is used when the band is narrow enough,
`dense` always uses dense matrices and `banded` always uses the banded storage (an error is raised
if the correlation does not vanish).

How do I use the C14 calibration?
---------------------------------
Paleochrono can calibrate your C14 ages using the python module iosacal.
For now Paleochrono uses a least-squares optimization, 
so the distribution of calibrated ages is transformed into a Gaussian distribution by calculating its mean and its standard deviation.

It needs iosacal, a python software for C14 calibration, which is included in the `paleochrono`
environment (see above). In another conda-forge environment, you can install it with:
```
conda install -c conda-forge "iosacal>=0.7"
```
Versions 0.6 and earlier of iosacal do not work with recent versions of setuptools (81 and later),
which no longer provide the `pkg_resources` module they use.
To change the C14 calibration curve, you can set the `c14_cal` key in the site-specific parameters.yml file.
Please have a look at the iosacal doc to have a list of C14 calibration curves:

https://iosacal.readthedocs.io/en/latest/how.html#other-calibration-curves

The `dated_horizons_C14.txt` works with a header to describe the columns.\
The following columns should be present: `depth`, `age` and `age_unc`.\
Optionnally, you can specify `res_age` and `res_unc` for a reservoir age and its uncertainty.\
You can also optionnally specify a per-horizon synchronisation curve with the `calib` column. If you put `default`, the default site calibration curve will be used.\
You can also add other columns, for example `label` if you want to specify a label.\
The order of the columns does not matter, as long as the header is correct.\
Be careful that the C14 ages should always be expressed in BP, even though the rest is expressed in a different ref (e.g., CE).

How to define correlated errors for the observations?
----------------------------------------------------

By default, the errors of the observations are independent, with the standard deviations given in
the observation files (`age_unc`, `dur_unc` or `Ddepth_unc`). Two optional ways allow to define
correlated errors, for all the observation files of sites and site pairs except the C14 ages
(`*_C14.txt`), whose errors stay independent. They can be combined.

1) Systematic errors shared by groups of observations. Add two columns to the observation file:
- `group`: a label of the group of the observation (e.g. the dating method or the laboratory).
An observation with an empty `group` does not belong to any group.
- `sigma_sys`: the standard deviation of the error shared by the observations of the group, in the
same unit as the independent error. It can vary within a group, e.g. for a relative error.

The standard deviation in `age_unc` (or `dur_unc`, `Ddepth_unc`) is then the independent part of
the error, and the covariance of the errors of observations i and j is
`unc_i^2 δ_ij + sigma_sys_i sigma_sys_j` if they are in the same group, `unc_i^2 δ_ij` otherwise.
For example, with two dating methods and one horizon with an independent error only:
```
depth	age	age_unc	group	sigma_sys
100.0	10000	500	methodA	300
200.0	20000	800	methodB	600
300.0	30000	900	methodA	300
400.0	40000	1000		
```

2) A correlation matrix of the independent errors. Put it in a file named after the observation
file, with `_correlation` added: e.g. `ice_age_horizons_correlation.txt` for
`ice_age_horizons.txt`. It contains the n x n correlation matrix, n being the number of
observations of the file, with the rows and columns in the order of the observations of the file.
It must be symmetric, with ones on the diagonal, and positive definite. For example, for three
observations:
```
1.0	0.5	0.25
0.5	1.0	0.5
0.25	0.5	1.0
```

The `parameters_covariance_observations*.py` files of previous versions of Paleochrono are no
longer read: an experiment containing one of them stops with an error message.

The residuals of the figures are the differences between the model and the observations divided by
their total standard deviations. The histograms of the residuals use the whitened residuals, which
are independent with unit variance if the errors follow their assumed distribution.


How to check that a modification of the code does not change the results?
-------------------------------------------------------------------------

Two scripts are provided in the `tests` directory. Run them from the paleochrono directory.

`tests/regression.py` runs experiments with the code of the working directory and with the code of
a git revision (by default `HEAD`, the last commit), on copies of the experiments in a temporary
directory, and compares their outputs:
```
python tests/regression.py
python tests/regression.py Hulu_MSL AICC2023 --ref master --jacobian
```
By default it uses the `Hulu_MSL`, `AICC2023-tuning`, `AICC2023` and `AICC2023-Hulu`
experiments, which takes a few minutes.
It reports whether the outputs are bit-identical or, if not, their maximum differences: ages
(relative, the test fails above `--tol-age`, default 1e-3) and other outputs such as the
uncertainties (relative, the test fails above `--tol-other`, default 5e-2). It also reports the
final cost, the run time and the memory used by both versions.
Small differences are expected when the order of the floating-point operations changes, because
the optimizer amplifies them. Because the model uses linear interpolations, the uncertainties can
also differ by up to ~15 % at a few isolated depths, where a quantity crosses a node of a grid.
Note that `AICC2023-tuning` has two local minima of the cost function, close in cost (848.2 and
848.4): a modification of the optimizer can make it converge to the other one, which changes the
ages by up to ~1.5 kyr in the bottom part of EDC. This is not a bug: check the final cost.
With `--no-uncertainties`, each experiment is also run with `calc_uncertainties: False`: the run must succeed,
the posterior uncertainties must be NaN and all the other outputs must be bit-identical to those
of the normal run.

`tests/jacobian_check.py` compares the analytical Jacobian of the observation residuals to finite
differences, for each site and each site pair (it is also run by `regression.py --jacobian`):
```
python tests/jacobian_check.py AICC2023-Hulu
python tests/jacobian_check.py AICC2023-Hulu --correlated
```
With `--correlated`, the check is made on a temporary copy of the experiment where all the
observations get correlated errors (groups and correlation matrices), and the whitening of the
residuals is also checked against the covariance of these errors.
The relative errors should be around 1e-8; an error above 1e-6 reveals a wrong derivative.
Use it when you modify the model or its Jacobian.

What to do if something goes wrong?
-----------------------------------

Some errors can be eliminated by restarting the kernel in spyder (under "Console">"Restart kernel").
If the problem persist, please post an email to the author or on the mailing list with the error message appearing on the command line.

