#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 11:52:46 2019
Global variables used across all modules.
@author: parrenif
"""
import sys
import os
import yaml

##Default Parameters
list_sites = []
opt_method = 'tr_woodbury'  #tr_woodbury (trust region with exact steps, recommended), trf, lm, leastsq, leastsq-parallel, none
is_parallel = False
jacobian = 'semi_adjoint'
is_jax = False
nb_nodes = 6         #Number of nodes for the leastsq-parallel mode
datadir = './'
color_obs = 'r'       #color for the observations
color_c14 = 'orange'  #color for the C14 dated horizons
color_opt = 'k'       #color for the posterior scenario
color_mod = 'b'       #color for the prior scenario
color_ci = '0.8'      #color for the confidence intervals
color_sigma = 'm'     #color for the uncertainty
color_di = 'g'        #color for the dated intervals
color_resolution = 'y' #Color for the resolution
show_initial = False  #always put to False for now
color_init = 'c'      #always put to 'c' for now
scale_ageci = 10.     #scaling of the confidence interval in the ice and air age figures
show_figures = False  #whether to show or not the figures at the end of the run
show_airlayerthick = False #whether to show the air layer thickness figure (buggy on anaconda)
tol = 1e-8      #Tolerance for the termination.
tr_solver = 'lsmr'
# Options passed to the trust-region solver. For lsmr, tighter tolerances than
# scipy's default (1e-6) are needed to really converge: on AICC2023-LowRes, the
# ages are then within ~1e-5 (relative) of the optimum, instead of ~1e-2.
tr_options = {'atol': 1e-9, 'btol': 1e-9}
age_unit = 'yr'
age_unit_ref = 'B1950'
fig_format = 'pdf'
calc_uncertainties = True
outlier_level = 3.
show_prior_residuals = False
time_axis = False
way = 1.
#nb_runs = 0


def read_parameters():
    global list_sites
    global list_drillings
    global datadir
    global way

    ###Reading parameters directory
    datadir = sys.argv[1]
    if datadir[-1] != '/':
        datadir = datadir+'/'
    if os.path.isdir(datadir):
        print('Experiment directory is: ', datadir)
    else:
        print('Experiment directory does not exist.')
        sys.exit()
    #os.chdir(datadir)
    
    
    filename = datadir+'parameters.yml'
    if os.path.isfile(filename):
        data = yaml.load(open(filename).read(), Loader=yaml.FullLoader)
        if data != None:
            globals().update(data)
    else:
        print('Python format for the global parameters file is deprecated.'
              'Use YAML format instead.')
        exec(open(datadir+'/parameters.py').read())
        globals().update(locals())
        
    # The new name has priority if both are given in the YAML file.
    if 'calc_errors' in globals() and \
            'calc_uncertainties' not in (locals().get('data') or {}):
        print('WARNING: calc_errors is deprecated. Use calc_uncertainties instead.')
        globals()['calc_uncertainties'] = globals()['calc_errors']
    try:
        list_sites = list_drillings
    except NameError:
        pass
    
    if time_axis or age_unit_ref == 'CE':
        way = -1.
    else:
        way = 1.