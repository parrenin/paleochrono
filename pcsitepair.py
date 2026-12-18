#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  7 16:55:54 2019
Module for the SitePair class.
@author: parrenif
"""

import os
import sys
import numpy as np
import pandas as pd
import math as m
import matplotlib.pyplot as mpl
from scipy import stats
import pccfg
from pcmath import obs_errors, obs_whitening, whiten

class SitePair(object):
    """Class for a pair of sites."""
    def __init__(self, site1, site2):
        self.site1 = site1
        self.site2 = site2
        self.label = self.site1.label+'-'+self.site2.label

        self.age_age_label = self.site1.age_label+self.site2.age_label
        if len(self.age_age_label)>0:
            self.age_age_labelsp = self.age_age_label + ' '
            self.age_age_label = self.age_age_label + '_'
        else:
            self.age_age_labelsp = ""
        self.age_age2_labelsp = self.site1.age_label+self.site2.age2_label + ' '
        self.age2_age_labelsp = self.site1.age2_label+self.site2.age_label + ' '
        self.age2_age2_labelsp = self.site1.age2_label+self.site2.age2_label + ' '
        self.age_age2_label = self.site1.age_label+self.site2.age2_label + '_'
        self.age2_age_label = self.site1.age2_label+self.site2.age_label + '_'
        self.age2_age2_label = self.site1.age2_label+self.site2.age2_label + '_'
        

#TODO: allow to have either dlabel1+'-'dlabel2 or dlbel2+'-'dlabel1 as directory
        # Correlation matrices of the independent errors of the observations
        # (None for the identity), see obs_errors in pcmath.
        correlations = {}
        filename =pccfg.datadir+self.site1.label+'-'+self.site2.label+'/'
        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            prefix = 'iceice_'
        elif self.site1.archive == 'icecore' and self.site2.archive != 'icecore':
            prefix = 'ice_'
        elif self.site1.archive != 'icecore' and self.site2.archive == 'icecore':
            prefix = 'ice_'
        else:
            prefix = ''
        filename =pccfg.datadir+self.site1.label+'-'+self.site2.label+'/'+prefix+'synchro_horizons.txt'
        if os.path.isfile(filename):
            df = pd.read_csv(filename, sep=None, comment='#', engine='python')
            self.iceicehorizons_depth1 = df['depth1'].to_numpy(dtype=float)
            self.iceicehorizons_depth2 = df['depth2'].to_numpy(dtype=float)
            self.iceicehorizons_sigma, self.iceicehorizons_group, \
                self.iceicehorizons_sigma_sys, correlations['iceicehorizons'] = \
                obs_errors(df, 'age_unc', filename)
            try:
                self.iceicehorizons_phasing = df['phasing'].to_numpy(dtype=float)
            except:
                self.iceicehorizons_phasing = np.zeros_like(self.iceicehorizons_depth1)
        else:
            correlations['iceicehorizons'] = None
            self.iceicehorizons_group = np.array([], dtype=object)
            self.iceicehorizons_sigma_sys = np.array([])
            self.iceicehorizons_depth1 = np.array([])
            self.iceicehorizons_depth2 = np.array([])
            self.iceicehorizons_sigma = np.array([])
            self.iceicehorizons_phasing = np.array([])

        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            filename = pccfg.datadir+self.site1.label+'-'+self.site2.label+\
                       '/airair_'+'synchro_horizons.txt'
            if os.path.isfile(filename):
                df = pd.read_csv(filename, sep=None, comment='#', engine='python')
                self.airairhorizons_depth1 = df['depth1'].to_numpy(dtype=float)
                self.airairhorizons_depth2 = df['depth2'].to_numpy(dtype=float)
                self.airairhorizons_sigma, self.airairhorizons_group, \
                    self.airairhorizons_sigma_sys, correlations['airairhorizons'] = \
                    obs_errors(df, 'age_unc', filename)
                try:
                    self.airairhorizons_phasing = df['phasing'].to_numpy(dtype=float)
                except:
                    self.airairhorizons_phasing = np.zeros_like(self.airairhorizons_depth1)
            else:
                correlations['airairhorizons'] = None
                self.airairhorizons_group = np.array([], dtype=object)
                self.airairhorizons_sigma_sys = np.array([])
                self.airairhorizons_depth1 = np.array([])
                self.airairhorizons_depth2 = np.array([])
                self.airairhorizons_sigma = np.array([])
                self.airairhorizons_phasing = np.array([])

        if self.site2.archive == 'icecore':
            if self.site1.archive == 'icecore':
                prefix = 'iceair_'
            else:
                prefix = 'air_'
            filename = pccfg.datadir+self.site1.label+'-'+\
                            self.site2.label+'/'+prefix+'synchro_horizons.txt'
            if os.path.isfile(filename):
                df = pd.read_csv(filename, sep=None, comment='#', engine='python')
                self.iceairhorizons_depth1 = df['depth1'].to_numpy(dtype=float)
                self.iceairhorizons_depth2 = df['depth2'].to_numpy(dtype=float)
                self.iceairhorizons_sigma, self.iceairhorizons_group, \
                    self.iceairhorizons_sigma_sys, correlations['iceairhorizons'] = \
                    obs_errors(df, 'age_unc', filename)
                try:
                    self.iceairhorizons_phasing = df['phasing'].to_numpy(dtype=float)
                except:
                    self.iceairhorizons_phasing = np.zeros_like(self.iceairhorizons_depth1)
            else:
                correlations['iceairhorizons'] = None
                self.iceairhorizons_group = np.array([], dtype=object)
                self.iceairhorizons_sigma_sys = np.array([])
                self.iceairhorizons_depth1 = np.array([])
                self.iceairhorizons_depth2 = np.array([])
                self.iceairhorizons_sigma = np.array([])
                self.iceairhorizons_phasing = np.array([])

        if self.site1.archive == 'icecore':
            if self.site2.archive == 'icecore':
                prefix = 'airice_'
            else:
                prefix = 'air_'
            filename = pccfg.datadir+self.site1.label+'-'+\
                        self.site2.label+'/'+prefix+'synchro_horizons.txt'
            if os.path.isfile(filename):
                df = pd.read_csv(filename, sep=None, comment='#', engine='python')
                self.airicehorizons_depth1 = df['depth1'].to_numpy(dtype=float)
                self.airicehorizons_depth2 = df['depth2'].to_numpy(dtype=float)
                self.airicehorizons_sigma, self.airicehorizons_group, \
                    self.airicehorizons_sigma_sys, correlations['airicehorizons'] = \
                    obs_errors(df, 'age_unc', filename)
                try:
                    self.airicehorizons_phasing = df['phasing'].to_numpy(dtype=float)
                except:
                    self.airicehorizons_phasing = np.zeros_like(self.airicehorizons_depth1)
            else:
                correlations['airicehorizons'] = None
                self.airicehorizons_group = np.array([], dtype=object)
                self.airicehorizons_sigma_sys = np.array([])
                self.airicehorizons_depth1 = np.array([])
                self.airicehorizons_depth2 = np.array([])
                self.airicehorizons_sigma = np.array([])
                self.airicehorizons_phasing = np.array([])


        for filename in [pccfg.datadir+'/parameters_covariance_observations_all_site_pairs.py',
                         pccfg.datadir+self.label+'/parameters_covariance_observations.py']:
            if os.path.isfile(filename):
                sys.exit('Error: '+filename+' is no longer read. The correlations of the '
                         'observations are now defined by the columns group and sigma_sys '
                         'of the observation files and by <observation file>_correlation.txt '
                         'files (see the README).')

        # Total standard deviations of the observations, and Cholesky factors of
        # the correlations of their errors (None when they are independent).
        for name in correlations:
            sigma, chol = obs_whitening(getattr(self, name+'_sigma'),
                                        getattr(self, name+'_group'),
                                        getattr(self, name+'_sigma_sys'),
                                        correlations[name], self.label+' '+name)
            setattr(self, name+'_sigma', sigma)
            setattr(self, name+'_chol', chol)

        # Depths where the Jacobians of the sites are needed by this pair
        # (see residuals_jacobian1 and residuals_jacobian2).
        self.site1.add_jac_depths('age', self.iceicehorizons_depth1)
        self.site2.add_jac_depths('age', self.iceicehorizons_depth2)
        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            self.site1.add_jac_depths('airage', self.airairhorizons_depth1)
            self.site2.add_jac_depths('airage', self.airairhorizons_depth2)
        if self.site2.archive == 'icecore':
            self.site1.add_jac_depths('age', self.iceairhorizons_depth1)
            self.site2.add_jac_depths('airage', self.iceairhorizons_depth2)
        if self.site1.archive == 'icecore':
            self.site1.add_jac_depths('airage', self.airicehorizons_depth1)
            self.site2.add_jac_depths('age', self.airicehorizons_depth2)

    def residuals(self):
        """Calculate the residual terms of a pair of sites."""

        if np.size(self.iceicehorizons_depth1) > 0:
            resi_iceice = (self.site1.fct_age(self.iceicehorizons_depth1)-\
                           self.site2.fct_age(self.iceicehorizons_depth2)-\
                           self.iceicehorizons_phasing)/self.iceicehorizons_sigma
            resi_iceice = whiten(self.iceicehorizons_chol, resi_iceice)
            resi = [resi_iceice]
        else:
            resi = [np.array([])]

        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore' and \
            np.size(self.airairhorizons_depth1) > 0:
            resi_airair = (self.site1.fct_airage(self.airairhorizons_depth1)-\
                           self.site2.fct_airage(self.airairhorizons_depth2)-\
                           self.airairhorizons_phasing)/self.airairhorizons_sigma
            resi_airair = whiten(self.airairhorizons_chol, resi_airair)
            resi.append(resi_airair)

        if self.site2.archive == 'icecore' and np.size(self.iceairhorizons_depth1) > 0:
            resi_iceair = (self.site1.fct_age(self.iceairhorizons_depth1)-\
                          self.site2.fct_airage(self.iceairhorizons_depth2)-\
                          self.iceairhorizons_phasing)/self.iceairhorizons_sigma
            resi_iceair = whiten(self.iceairhorizons_chol, resi_iceair)
            resi.append(resi_iceair)

        if self.site1.archive == 'icecore' and np.size(self.airicehorizons_depth1) > 0:
            resi_airice = (self.site1.fct_airage(self.airicehorizons_depth1)-\
                           self.site2.fct_age(self.airicehorizons_depth2)-\
                           self.airicehorizons_phasing)/self.airicehorizons_sigma
            resi_airice = whiten(self.airicehorizons_chol, resi_airice)
            resi.append(resi_airice)

        return np.concatenate(resi)


    def whitened_jac(self, name, jac):
        """Derivatives of the whitened residuals of type name (e.g. 'iceice'),
        from jac, the derivatives of (model - observation) / sigma, with one
        column per observation."""
        return np.transpose(whiten(getattr(self, name+'horizons_chol'), np.transpose(jac)))

    def residuals_jacobian1(self):
#        if np.size(self.iceicehorizons_depth1) > 0:
#            print(np.shape(self.site1.fct_age_jac(self.iceicehorizons_depth1)),
#                  np.shape(self.site2.fct_age(self.iceicehorizons_depth2)),
#                  np.shape(self.iceicehorizons_sigma)
        resi_iceice = self.site1.fct_age_jac(self.iceicehorizons_depth1)/self.iceicehorizons_sigma
        resi = [self.whitened_jac('iceice', resi_iceice)]
        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            resi_airair = self.site1.fct_airage_jac(self.airairhorizons_depth1)/\
                            self.airairhorizons_sigma
            resi.append(self.whitened_jac('airair', resi_airair))
        if self.site2.archive == 'icecore':
            resi_iceair = self.site1.fct_age_jac(self.iceairhorizons_depth1)/\
                            self.iceairhorizons_sigma
            resi.append(self.whitened_jac('iceair', resi_iceair))
        if self.site1.archive == 'icecore':
            resi_airice = self.site1.fct_airage_jac(self.airicehorizons_depth1)/\
                            self.airicehorizons_sigma
            resi.append(self.whitened_jac('airice', resi_airice))
#       else:
#            resi = [np.array([])]
        return np.concatenate(resi, axis=1)

    def residuals_jacobian2(self):
#        if np.size(self.iceicehorizons_depth1) > 0:
        resi_iceice = -self.site2.fct_age_jac(self.iceicehorizons_depth2)/self.iceicehorizons_sigma
        resi = [self.whitened_jac('iceice', resi_iceice)]
        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            resi_airair = -self.site2.fct_airage_jac(self.airairhorizons_depth2)/\
                            self.airairhorizons_sigma
            resi.append(self.whitened_jac('airair', resi_airair))
        if self.site2.archive == 'icecore':
            resi_iceair = -self.site2.fct_airage_jac(self.iceairhorizons_depth2)/\
                            self.iceairhorizons_sigma
            resi.append(self.whitened_jac('iceair', resi_iceair))
        if self.site1.archive == 'icecore':
            resi_airice = -self.site2.fct_age_jac(self.airicehorizons_depth2)/\
                            self.airicehorizons_sigma
            resi.append(self.whitened_jac('airice', resi_airice))
#        else:
#            resi = [np.array([])]
        return np.concatenate(resi, axis=1)

    def figures(self):
        """Build the figures related to a pair of sites."""
        
        if np.size(self.iceicehorizons_depth1)>0:
            
            fig, ax = mpl.subplots()
            mpl.xlabel(self.site1.label+' '+self.site1.age_labelsp+'age ('+pccfg.age_unit+' '+pccfg.age_unit_ref+')')
            if self.iceicehorizons_phasing.any():
                mpl.ylabel(self.site2.label+' '+self.site2.age_labelsp+'age + phasing ('+pccfg.age_unit+' '+pccfg.age_unit_ref+')')
            else:
                mpl.ylabel(self.site2.label+' '+self.site2.age_labelsp+'age ('+pccfg.age_unit+' '+pccfg.age_unit_ref+')')
            if np.size(self.iceicehorizons_depth1) > 0:
                if pccfg.show_initial:
                    mpl.plot(self.site1.fct_age_init(self.iceicehorizons_depth1),
                                 self.site2.fct_age_init(self.iceicehorizons_depth2)+\
                                     self.iceicehorizons_phasing,
                                 color=pccfg.color_init, linestyle='', marker='o', markersize=1,
                                 label="Initial")
                mpl.plot(self.site1.fct_age_model(self.iceicehorizons_depth1),
                             self.site2.fct_age_model(self.iceicehorizons_depth2)+\
                                 self.iceicehorizons_phasing,
                             color=pccfg.color_mod, linestyle='', marker='o', markersize=1,
                             label="Prior")
                mpl.errorbar(self.site1.fct_age(self.iceicehorizons_depth1),
                             self.site2.fct_age(self.iceicehorizons_depth2)+\
                                 self.iceicehorizons_phasing, color=pccfg.color_opt,
                             ecolor=pccfg.color_ci,
                             xerr=np.zeros(np.size(self.iceicehorizons_depth1)),
                             linestyle='', marker='o', markersize=1,
                             label="Posterior $\\pm\\sigma$")
                xstart = self.site1.fct_age(self.iceicehorizons_depth1)-self.iceicehorizons_sigma/2
                ystart = self.site2.fct_age(self.iceicehorizons_depth2)+self.iceicehorizons_phasing+self.iceicehorizons_sigma/2
                for i in range(np.size(self.iceicehorizons_depth1)):
                    mpl.arrow(xstart[i], ystart[i], self.iceicehorizons_sigma[i],
                              -self.iceicehorizons_sigma[i], color=pccfg.color_ci,
                              width=0.0, head_length=0.0, head_width=0.0)
                # This is the phasing
                # xstart = self.site1.fct_age(self.iceicehorizons_depth1)
                # ystart = self.site2.fct_age(self.iceicehorizons_depth2)+self.iceicehorizons_phasing
                # for i in range(np.size(self.iceicehorizons_depth1)):
                #     mpl.arrow(xstart[i], ystart[i], 0., -self.iceicehorizons_phasing[i],
                #               color=pccfg.color_opt, 
                #               width=0.001, head_length=0.0, head_width=0.0)
            x_low, x_up, y_low, y_up = mpl.axis()
#            x_low = self.site1.age_top
#            y_low = self.site2.age_top
#            mpl.axis((x_low, x_up, y_low, y_up))
            rangefig = np.array([min(x_low, y_low), max(x_up, y_up)])
            mpl.plot(rangefig, rangefig, color=pccfg.color_obs, label='1:1 line', zorder=0)
            mpl.legend(loc="best")
            ax.set_aspect('equal')
            mpl.savefig(pccfg.datadir+self.label+'/'+self.age_age_label+'synchro.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
            if not pccfg.show_figures:
                mpl.close()

            resi = (self.site1.fct_age(self.iceicehorizons_depth1)-\
                           self.site2.fct_age(self.iceicehorizons_depth2)-\
                               self.iceicehorizons_phasing)/self.iceicehorizons_sigma
            for i in np.where(np.abs(resi)>pccfg.outlier_level)[0]:
                print('Outlier in '+self.age_age_labelsp+'synchro link:', str(i+1)+"/"+str(len(resi)),
                      "at depth1:", self.iceicehorizons_depth1[i], 
                      self.site1.depth_unit+", level:", "{:.2f}".format(np.abs(resi[i])))
            fig, ax1 = mpl.subplots()
            mpl.title(self.label+' '+self.age_age_label[:-1]+' Residuals')
            mpl.xlabel('Residuals (no unit)')
            mpl.ylabel('Probability density')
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
            mpl.savefig(pccfg.datadir+self.label+'/'+self.age_age_label+'synchro_residuals.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
            if not pccfg.show_figures:
                mpl.close()

        if self.site1.archive == 'icecore' and self.site2.archive == 'icecore':
            if np.size(self.airairhorizons_depth1)>0:
                fig, ax = mpl.subplots()
                mpl.xlabel(self.site1.label+' '+self.site1.age2_labelsp+'age ('+pccfg.age_unit+' '+
                           pccfg.age_unit_ref+')')
                if self.airairhorizons_phasing.any():
                    mpl.ylabel(self.site2.label+' '+self.site2.age2_labelsp+'age + phasing ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                else:
                    mpl.ylabel(self.site2.label+' '+self.site2.age2_labelsp+'age ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                if np.size(self.airairhorizons_depth1) > 0:
                    if pccfg.show_initial:
                        mpl.plot(self.site1.fct_airage_init(self.airairhorizons_depth1),
                                     self.site2.fct_airage_init(self.airairhorizons_depth2)+\
                                         self.airairhorizons_phasing,
                                     color=pccfg.color_init,
                                     linestyle='',
                                     marker='o', markersize=1, label="Initial")
                    mpl.plot(self.site1.fct_airage_model(self.airairhorizons_depth1),
                                 self.site2.fct_airage_model(self.airairhorizons_depth2)+\
                                     self.airairhorizons_phasing,
                                 color=pccfg.color_mod,
                                 linestyle='', marker='o', markersize=1,
                                 label="Prior")
                    # This is the posterior, the errorbar is fake, just for the legend
                    mpl.errorbar(self.site1.fct_airage(self.airairhorizons_depth1),
                                 self.site2.fct_airage(self.airairhorizons_depth2)+\
                                     self.airairhorizons_phasing,
                                 color=pccfg.color_opt, ecolor=pccfg.color_ci,
                                 xerr=np.zeros_like(self.airairhorizons_sigma),
                                 linestyle='', marker='o', markersize=1,
                                 label="Posterior $\\pm\\sigma$")
                    # This is the actual error bar
                    xstart = self.site1.fct_airage(self.airairhorizons_depth1)-\
                                 self.airairhorizons_sigma/2
                    ystart = self.site2.fct_airage(self.airairhorizons_depth2)+\
                                 self.airairhorizons_phasing+\
                                 self.airairhorizons_sigma/2
                    for i in range(np.size(self.airairhorizons_depth1)):
                        mpl.arrow(xstart[i], ystart[i], self.airairhorizons_sigma[i],
                                  -self.airairhorizons_sigma[i], color=pccfg.color_ci,
                                  width=0.0, head_length=0.0, head_width=0.0)
                    # This is the phasing
                    # xstart = self.site1.fct_airage(self.airairhorizons_depth1)
                    # ystart = self.site2.fct_airage(self.airairhorizons_depth2)+self.airairhorizons_phasing
                    # for i in range(np.size(self.airairhorizons_depth1)):
                    #     mpl.arrow(xstart[i], ystart[i], 0., -self.airairhorizons_phasing[i],
                    #               color=pccfg.color_opt, 
                    #               width=0.001, head_length=0.0, head_width=0.0)
                x_low, x_up, y_low, y_up = mpl.axis()
#                x_low = self.site1.age_top
#                y_low = self.site2.age_top
#                mpl.axis((x_low, x_up, y_low, y_up))
                rangefig = np.array([min(x_low, y_low), max(x_up, y_up)])
                mpl.plot(rangefig, rangefig, color=pccfg.color_obs, label='1:1 line',
                         zorder=0)
                mpl.legend(loc="best")
                ax.set_aspect('equal')
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age2_age2_label+'synchro.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()

                # FIXME: this is already calculated in residuals, make a function
                resi = (self.site1.fct_airage(self.airairhorizons_depth1)-\
                               self.site2.fct_airage(self.airairhorizons_depth2)-\
                                   self.airairhorizons_phasing)/self.airairhorizons_sigma
                for i in np.where(np.abs(resi)>pccfg.outlier_level)[0]:
                    print('Outlier in '+self.age2_age2_labelsp+'synchro link:', str(i+1)+"/"+str(len(resi)),
                          "at depth1:", self.airairhorizons_depth1[i], 
                          self.site1.depth_unit+", level:", "{:.2f}".format(np.abs(resi[i])))
                fig, ax1 = mpl.subplots()
                mpl.title(self.label+' '+self.age2_age2_label[:-1]+' Residuals')
                mpl.xlabel('Residuals (no unit)')
                mpl.ylabel('Probability density')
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
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age2_age2_label+'synchro_residuals.'+pccfg.fig_format,
                            format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()


        if self.site2.archive == 'icecore':
            if np.size(self.iceairhorizons_depth1)>0:
                fig, ax = mpl.subplots()
                mpl.xlabel(self.site1.label+' '+self.site1.age_labelsp+'age ('+pccfg.age_unit+' '+
                           pccfg.age_unit_ref+')')
                if self.iceairhorizons_phasing.any():
                    mpl.ylabel(self.site2.label+' '+self.site2.age2_labelsp+'age + phasing ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                else:
                    mpl.ylabel(self.site2.label+' '+self.site2.age2_labelsp+'age ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                if np.size(self.iceairhorizons_depth1) > 0:
                    if pccfg.show_initial:
                        mpl.plot(self.site1.fct_age_init(self.iceairhorizons_depth1),
                                     self.site2.fct_airage_init(self.iceairhorizons_depth2)+\
                                         self.iceairhorizons_phasing,
                                     color=pccfg.color_init,
                                     linestyle='',
                                     marker='o', markersize=1, label="Initial")
                    mpl.plot(self.site1.fct_age_model(self.iceairhorizons_depth1),
                                 self.site2.fct_airage_model(self.iceairhorizons_depth2)+\
                                     self.iceairhorizons_phasing,
                                 color=pccfg.color_mod,
                                 linestyle='', marker='o', markersize=1,
                                 label="Prior")
                    mpl.errorbar(self.site1.fct_age(self.iceairhorizons_depth1),
                                 self.site2.fct_airage(self.iceairhorizons_depth2)+\
                                     self.iceairhorizons_phasing,
                                 color=pccfg.color_opt, ecolor=pccfg.color_ci,
                                 xerr=np.zeros_like(self.iceairhorizons_sigma),
                                 linestyle='', marker='o', markersize=1,
                                 label="Posterior $\\pm\\sigma$")
                    xstart = self.site1.fct_age(self.iceairhorizons_depth1)-\
                                 self.iceairhorizons_sigma/2
                    ystart = self.site2.fct_airage(self.iceairhorizons_depth2)+\
                                 self.iceairhorizons_phasing+\
                                 self.iceairhorizons_sigma/2
                    for i in range(np.size(self.iceairhorizons_depth1)):
                        mpl.arrow(xstart[i], ystart[i], self.iceairhorizons_sigma[i],
                                  -self.iceairhorizons_sigma[i], color=pccfg.color_ci,
                                  width=0.0, head_length=0.0, head_width=0.0)
                    # This is the phasing
                    # xstart = self.site1.fct_age(self.iceairhorizons_depth1)
                    # ystart = self.site2.fct_airage(self.iceairhorizons_depth2)+self.iceairhorizons_phasing
                    # for i in range(np.size(self.iceairhorizons_depth1)):
                    #     mpl.arrow(xstart[i], ystart[i], 0., -self.iceairhorizons_phasing[i],
                    #               color=pccfg.color_opt, 
                    #               width=0.001, head_length=0.0, head_width=0.0)
                x_low, x_up, y_low, y_up = mpl.axis()
#                x_low = self.site1.age_top
#                y_low = self.site2.age_top
#                mpl.axis((x_low, x_up, y_low, y_up))
                rangefig = np.array([min(x_low, y_low), max(x_up, y_up)])
                mpl.plot(rangefig, rangefig, color=pccfg.color_obs, label='1:1 line',
                         zorder=0)
                mpl.legend(loc="best")
                ax.set_aspect('equal')
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age_age2_label+'synchro.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()

                resi = (self.site1.fct_age(self.iceairhorizons_depth1)-\
                              self.site2.fct_airage(self.iceairhorizons_depth2)-\
                                  self.iceairhorizons_phasing)/\
                              self.iceairhorizons_sigma
                for i in np.where(np.abs(resi)>pccfg.outlier_level)[0]:
                    print('Outlier in '+self.age_age2_labelsp+'synchro link:', str(i+1)+"/"+str(len(resi)),
                          "at depth1:", self.iceairhorizons_depth1[i],
                          self.site1.depth_unit+", level:", "{:.2f}".format(np.abs(resi[i])))
                fig, ax1 = mpl.subplots()
                mpl.title(self.label+' '+self.age_age2_label[:-1]+' Residuals')
                mpl.xlabel('Residuals (no unit)')
                mpl.ylabel('Probability density')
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
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age_age2_label+'synchro_residuals.'+pccfg.fig_format,
                            format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()


        if self.site1.archive == 'icecore':
            if np.size(self.airicehorizons_depth1)>0:
                fig, ax = mpl.subplots()
                mpl.xlabel(self.site1.label+' '+self.site1.age2_labelsp+'age ('+pccfg.age_unit+' '+
                           pccfg.age_unit_ref+')')
                if self.airicehorizons_phasing.any():
                    mpl.ylabel(self.site2.label+' '+self.site2.age_labelsp+'age + phasing ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                else:
                    mpl.ylabel(self.site2.label+' '+self.site2.age_labelsp+'age ('+pccfg.age_unit+' '+
                               pccfg.age_unit_ref+')')
                if np.size(self.airicehorizons_depth1) > 0:
                    if pccfg.show_initial:
                        mpl.plot(self.site1.fct_airage_init(self.airicehorizons_depth1),
                                     self.site2.fct_age_init(self.airicehorizons_depth2)+\
                                         self.airicehorizons_phasing,
                                     color=pccfg.color_init,
                                     linestyle='', marker='o', markersize=1, label="Initial")
                    mpl.plot(self.site1.fct_airage_model(self.airicehorizons_depth1),
                                 self.site2.fct_age_model(self.airicehorizons_depth2)+\
                                     self.airicehorizons_phasing,
                                 color=pccfg.color_mod,
                                 linestyle='', marker='o', markersize=1,
                                 label="Prior")
                    mpl.errorbar(self.site1.fct_airage(self.airicehorizons_depth1),
                                 self.site2.fct_age(self.airicehorizons_depth2)+\
                                     self.airicehorizons_phasing,
                                 color=pccfg.color_opt, ecolor=pccfg.color_ci,
                                 xerr=np.zeros_like(self.airicehorizons_sigma),
                                 linestyle='', marker='o', markersize=1,
                                 label="Posterior $\\pm\\sigma$")
                    xstart = self.site1.fct_airage(self.airicehorizons_depth1)-\
                                 self.airicehorizons_sigma/2
                    ystart = self.site2.fct_age(self.airicehorizons_depth2)+\
                                 self.airicehorizons_phasing+\
                                 self.airicehorizons_sigma/2
                    for i in range(np.size(self.airicehorizons_depth1)):
                        mpl.arrow(xstart[i], ystart[i], self.airicehorizons_sigma[i],
                                  -self.airicehorizons_sigma[i], color=pccfg.color_ci,
                                  width=0.0, head_length=0.0, head_width=0.0)
                    # This is the phasing
                    # xstart = self.site1.fct_airage(self.airicehorizons_depth1)
                    # ystart = self.site2.fct_age(self.airicehorizons_depth2)+self.airicehorizons_phasing
                    # for i in range(np.size(self.airicehorizons_depth1)):
                    #     mpl.arrow(xstart[i], ystart[i], 0., -self.airicehorizons_phasing[i],
                    #               color=pccfg.color_opt, 
                    #               width=0.001, head_length=0.0, head_width=0.0)
                x_low, x_up, y_low, y_up = mpl.axis()
#                x_low = self.site1.age_top
#                y_low = self.site2.age_top
#                mpl.axis((x_low, x_up, y_low, y_up))
                rangefig = np.array([min(x_low, y_low), max(x_up, y_up)])
                mpl.plot(rangefig, rangefig, color=pccfg.color_obs, label='1:1 line')
                mpl.legend(loc="best")
                ax.set_aspect('equal')
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age2_age_label+'synchro.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()
                
                resi = (self.site1.fct_airage(self.airicehorizons_depth1)-\
                               self.site2.fct_age(self.airicehorizons_depth2)-\
                                   self.airicehorizons_phasing)/self.airicehorizons_sigma
                for i in np.where(np.abs(resi)>pccfg.outlier_level)[0]:
                    print('Outlier in '+self.age2_age_labelsp+'synchro link:', str(i+1)+"/"+str(len(resi)),
                          "at depth1:", self.airicehorizons_depth1[i],
                          self.site1.depth_unit+", level:", "{:.2f}".format(np.abs(resi[i])))
                fig, ax1 = mpl.subplots()
                mpl.title(self.label+' '+self.age2_age_label[:-1]+' Residuals')
                mpl.xlabel('Residuals (no unit)')
                mpl.ylabel('Probability density')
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
                mpl.savefig(pccfg.datadir+self.label+'/'+self.age2_age_label+'synchro_residuals.'+pccfg.fig_format,
                            format=pccfg.fig_format, bbox_inches='tight')
                if not pccfg.show_figures:
                    mpl.close()


        resi = self.residuals()
        if np.size(resi)>0:
            fig, ax1 = mpl.subplots()
            mpl.title(self.label+' Residuals')
            mpl.xlabel('Residuals (no unit)')
            mpl.ylabel('Probability density')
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
            mpl.savefig(pccfg.datadir+self.label+'/residuals.'+pccfg.fig_format,
                        format=pccfg.fig_format, bbox_inches='tight')
            if not pccfg.show_figures:
                mpl.close()