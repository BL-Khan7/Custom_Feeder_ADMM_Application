#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  4 13:28:34 2019

@author: daniel
"""
import pyomo
import pyomo.opt
import time
import datetime
import os
#import Inv_PVC_Shell as Shell
from pyomo.environ import *                                                         # Possible to import pyomo.environ as pe and use pe.() for Param, Set, Var, ... Pyomo classes.
import pandas as pd
import numpy as np
import sys
import csv 
import scipy.io
import math
from math import sqrt
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as mtick
import datetime

""" Implementing the SubProblem class, which is called upon by main. """
class SubProblem:
    def __init__(self, In_network, In_price, set_rho):                              # Input: prosumer file with ENERGY demand (for power see lines 50-70) and generation; price file with time-of-use and Feed-in-tariff 
        network = str(In_network); price = str(In_price)                            # Converting to string.
        self.consumer_data = pd.read_csv('./Networks/Network'+ network +'.csv')     # Reading CSV file of prosumer data with Pandas. Transforms into a dataframe.
        self.price_data = pd.read_csv('./Prices/PriceSignal_'+ price +'.csv')       # Reading CSV file of price data with Pandas. Transforms into a dataframe.
        self.Ordenic = pd.read_csv('./Ordenic.csv', index_col='Network')            # Reading CSV file of data which matches information about network. Panda transforms it into a dataframe with Network as index.
        # Ensure index is string to support alphanumeric network ids (e.g., 'Montreal')
        self.Ordenic.index = self.Ordenic.index.map(str)
        self.consumer_data.columns = self.consumer_data.columns.str.strip()         # Removes spaces from dataframe headers.
        self.price_data.columns = self.price_data.columns.str.strip()               # Removes spaces from dataframe headers.
        self.Ordenic.columns = self.Ordenic.columns.str.strip()                     # Removes spaces from dataframe headers.
        
        self.consumer_data.set_index(['T','H','B'],inplace=True)                    # Performs indexing of columns 'T', 'H' & 'B' in place, i.e. on the same object.
        #self.T_set = self.= price_data.index.unique()                              # Equivalent to line below if only one index level
        self.T_set = self.consumer_data.index.levels[0]                             # Unique indexes are preserved, but not reordered. Selecting 'T' from multi-index, for time periods.
        self.H_set = self.consumer_data.index.levels[1]                             # Unique indexes are preserved, but not reordered. Selecting 'H' from multi-index, for households.    
        self.B_set = self.consumer_data.index.levels[2]                             # Unique indexes are preserved, but not reordered. Selecting 'B' from multi-index, for buses: [1, 2...].    
        self.consumer_data.reset_index(level='B',inplace=True)                      # Resets bus data back to within dataframe format (utilized in distribution_network()): buses are not an index to prosumers.
        
        self.price_data.set_index('T',inplace=True)                                 # Defining index for set within the dataframe. Only 1 set, for time \mathcal{T}.
        # self.Ordenic is already indexed by 'Network'
        
        '''If there are consumers who are NOT prosumers, include a separate file with index D for Demand-only, using the same format as prosumers (include connection bus).'''
        try:
            self.demand_data = pd.read_csv('./Networks/Demand'+ network +'.csv')    # If demand data exists, then read file into a dataframe.
            self.demand_data.columns = self.demand_data.columns.str.strip()         # Remvoes spaces from dataframe headers.
            self.demand_data.set_index(['T','D'],inplace=True)                      # Performs indexing of columns 'T', 'D' in place, i.e. on the same object.
            self.T2_set = self.demand_data.index.levels[0]                          # Not used, already defined previously. 
            self.D_set = self.demand_data.index.levels[1]                           # Unique indexes are preserved, but not reordered. Selecting 'D' from multi-index, for households with Demand only.
            #self.B_set = self.demand_data.index.levels[2]                          # Not necessary, already defined previously
            #self.demand_data.reset_index(level='B',inplace=True)                   # Not necessary, not altered previously on index setting
        except:
            print("No static demand for this network.")                             # If demand data does not exists, prints a line saying that.
        
                                                                                    # Setting Y matrix, dictionaries for neighbouring buses and house aggregators. 
        self.distribution_network(network)                                          # Function is defined in the same file for convenience. 
                                                                                    # Examples are included to demonstrate input structure for the network matrix.
        # Either of these two should be 1000. Not both!
        self.kW = 1                                                                 # Converts some units given in kW to W if 1000 instead of 1
        self.Y_kW = 1000                                                            # Converts units given in W to kW if 1000 
        self.Ro = set_rho                                            # Delete after testing
        
        # time_z = time.time()                                                        # Records time at this moment
        
        # print("Creating models for Households with ADMM coupled problem...")        
        # self.HousesADMM = {}                                                        # Creates an empty blank dictionary. Each element of the dictionary will be associated with a 
        #                                                                             # prosumer file, using the class HolseholdModel (invoked through the Shell).

    # for i in range (self.Ordenic.loc[network, 'Houses']):                  # Uses information stored at Ordenic file to determine quantity of prosumers.
        #     # RESER: SPECIAL LINES FOR PV ONLY PROSUMERS:                           # If some prosumers are ONLY generators (PV without battery) then these houses have associated values of Bat = 0.
        #     #if (i+1) in [1,3,7,9,13,14,16,17,18,25,23,31,35,36,38,46,58,59,61,66]: Bat = 0
        #     #else: Bat = 1
        #     Bat = 1                                                                 # If all prosumers have PV+Battery, just have Bat = 1.
        #     self.HousesADMM[i+1] = Shell.Housing('./Households/Network'+ network +'/' +str(i+1)+'.csv',
        #                            './Prices/PriceSignal_'+ price +'.csv', self.Ro, Bat)
        #     #self.HousesADMM[i+1] = Shell.Housing('/Py/Network3/Houses/'+str(i+1)+'.csv','/Py/Aggregator/PriceSignal.csv')      # For RPi implementation.
            
        # print("Finished creating models for Households with ADMM coupled problem. \nAll households built in:", time.time() - time_z, " s. \n------------")
              
    
        #try:                                                                       # Used for debugging. Also useful to check on solutions for households.
        #print ("Total households cost when minimizing energy import: ", sum(value(self.HousesADMM[k].HouseX.model.cost_initial()) for k in self.H_set), ".")        
        self.createX(network, self.Ro)                                              # Calls function to create the whole network model (a concrete Pyomo model, not an abstract model!).
        #except:                                                                    # Used for debugging.
        #    print ("Failed to create or solve household subproblems, or create models X and Z.")        
        
    def _create_visualizations(self, network):
        """Create visualizations and save summary statistics for the optimization results."""
        # Create results directory if it doesn't exist
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, 'Results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Plot voltage profiles
        plt.figure(figsize=(12, 6))
        for b in self.B_set:
            voltages = [sqrt(value(self.X.xV_E_ij[t,b])**2 + value(self.X.xV_F_ij[t,b])**2) 
                       for t in self.T_set]
            plt.plot(list(self.T_set), voltages, label=f'Bus {b}')
        
        plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='Voltage Limits')
        plt.axhline(y=1.05, color='r', linestyle='--', alpha=0.5)
        plt.xlabel('Time Period')
        plt.ylabel('Voltage (p.u.)')
        plt.title('Voltage Profiles Across All Buses')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'voltage_profiles_{network}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'))
        plt.close()
        
        # Plot power flows and losses
        plt.figure(figsize=(12, 6))
        total_losses = [sum(abs(value(self.X.Pij[t,(i,j)])) 
                          for i in self.B_set for j in self.Neigh[i])/2 
                       for t in self.T_set]
        plt.plot(list(self.T_set), total_losses, 'k-', label='Total Losses')
        
        # Plot substation power flow
        substation_flows = [value(self.X.Pij[t,(0,1)]) for t in self.T_set]
        plt.plot(list(self.T_set), substation_flows, 'b-', label='Substation Power')
        
        plt.xlabel('Time Period')
        plt.ylabel('Power (kW)')
        plt.title('Network Power Flows and Losses')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'power_flows_{network}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'))
        plt.close()
        
        # Calculate and print summary statistics
        voltage_deviations = [abs(1-sqrt(value(self.X.xV_E_ij[t,b])**2 + value(self.X.xV_F_ij[t,b])**2)) 
                            for t in self.T_set for b in self.B_set]
        voltage_magnitudes = [sqrt(value(self.X.xV_E_ij[t,b])**2 + value(self.X.xV_F_ij[t,b])**2) 
                           for t in self.T_set for b in self.B_set]
        
        print("\nSummary Statistics:")
        print(f"Average voltage deviation from 1.0: {np.mean(voltage_deviations):.4f} p.u.")
        print(f"Maximum voltage: {max(voltage_magnitudes):.4f} p.u.")
        print(f"Minimum voltage: {min(voltage_magnitudes):.4f} p.u.")
        print(f"Average network losses: {np.mean(total_losses):.2f} kW")
        print(f"Peak power flow from substation: {max(abs(np.array(substation_flows))):.2f} kW")
        
        # Save detailed results to CSV
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        results_df = pd.DataFrame({
            'Time': [t for t in self.T_set for b in self.B_set],
            'Bus': [b for t in self.T_set for b in self.B_set],
            'Voltage': voltage_magnitudes,
            'SubstationPower': list(substation_flows) * len(self.B_set),
            'NetworkLosses': list(total_losses) * len(self.B_set)
        })
        
        results_df.to_csv(os.path.join(results_dir, 
                         f'detailed_results_{network}_{timestamp}.csv'),
                         index=False)

    """ Creating a concrete model for the network problem. """
    def createX(self, network, network_rho):         
        time_start = time.time()                                                    # Setting initial timer for control of modelling phase.    
        self.X = ConcreteModel()                                                    # Calling out a concrete model (which has all values for variables within it, not outside it).
        
        # self.X.Ro     = Param(initialize = 1, mutable = True)                       # Defines Rho as parameter. Initial value of 1 for Rho associated with active power variables
        # self.X.Ro_PVC = Param(initialize = 1, mutable = True)                       # Defines Rho as parameter. Initial value of 1 for Rho associated with PVC power variables
        # self.X.Ro_Q   = Param(initialize = 1, mutable = True)                       # Defines Rho as parameter. Initial value of 1 for Rho associated with reactive power variables
        
        """ SETS """
        '''Time, Prosumers, Buses, Consumers'''
        self.X.T = Set(initialize = self.T_set);                                    # Creates set T - time periods; based on \mathcal{T}
        self.X.T2 = Set(initialize = self.X.T - [0])                                # Removes initial time for battery state of charge calculation.
        self.X.H = Set(initialize = self.H_set)                                     # Creates set H - prosumers; based on \mathcal{H}    
        self.X.B = Set(initialize = self.B_set)                                     # Creates set B - buses; based on \mathcal{B}
        try:
            self.X.D = Set(initialize = self.D_set)                                 # Creates set D - demand-only consumers; based on \mathcal{D}. Only if consumers exist in simulation.
            #self.X.D.pprint()                                                      # Debugging: visualizing defined sets.
        except:
            print("No static demand for this network.")
        
        #self.X.H.pprint(); self.X.T.pprint()                                       # Debugging: visualizing defined sets.
        
        '''Buses'''                                                                 # Adding buses which were not read from Prosumers csv data.
        if network == "1" or network == "41" or network == "42" or Ex_network == "43" or Ex_network == "44" or Ex_network == "46" or Ex_network == "47" or Ex_network == "48" or Ex_network == "49":
            self.X.B.add(0)                                                         # Previous networks used strict declarations
        elif network == "2":                                                        
            for mysetn in [0, 1, 2, 3, 4, 9]:
                self.X.B.add(mysetn)
        else:                                                                       # More generally, using Ordenic file to add number of buses as required.
            # Derive existing household buses directly from consumer_data
            try:
                home_buses = sorted(set(int(b) for b in self.consumer_data.index.get_level_values('B').unique()))
            except Exception:
                df_tmp = self.consumer_data.reset_index()
                home_buses = sorted(set(int(b) for b in df_tmp['B'].unique()))

            add_buses = []
            for i in range(int(self.Ordenic.loc[network, 'Buses'])):                # Iterates through the range of all buses in the network.
                if i not in home_buses:                                             # Checks if current bus number is not in any household buses.
                    add_buses.append(i)
    
            for mysetn in add_buses:
                self.X.B.add(mysetn)   
                
        #self.X.B.pprint()                                                          # Debugging: visualizing defined sets.
#        for p in sorted (self.X.B):
#            print(p, self.Demns[p], len(self.Demns[p]))

        '''Lines'''
        def Lines_init(X):                                                          # Defining the set of lines. Checks for neighbors of each bus, and assigns a line to that pair.
            lst = []
            for i, n in self.Neigh.items():
                for j in n: lst.append((i, j))
            return lst
        self.X.L = Set(initialize = Lines_init, dimen=2)                            # 2-Dimensional set of lines.
        
        
        """ PARAMETERS """
        """ Cost parameters """                                                     # Cost parameters [$/kWh] can be converted to [$/Wh] if necessary
        def init_c0(X,j):                                                           # Definitions of model parameter or constraints in Pyomo follow this construction.
            return self.price_data.loc[j, 'c0'] / self.kW                           # Returns values at column "c0" for input on the price data within the model. 
        def init_c1(X,i):
            return self.price_data.loc[i, 'c1'] / self.kW                           # Returns values at column "c1" for input on the price data within the model.     
        def init_c2(X,i):
            return self.price_data.loc[i, 'c2'] / self.kW                           # Returns values at column "c2" for input on the price data within the model. 
        def init_ToU(X,i):
            return self.price_data.loc[i, 'ToU'] / self.kW                          # Returns values at column "Time of Use" for input on the price data within the model. 
        self.X.c2 = Param(self.X.T, initialize = init_c2)                           # Defines c2 as a Parameter within set T.
        self.X.c1 = Param(self.X.T, initialize = init_c1)                           # Defines c1 as a Parameter within set T.        
        self.X.c0 = Param(self.X.T, initialize = init_c0)                           # Defines c0 as a Parameter within set T.                     
        self.X.ToU = Param(self.X.T, initialize = init_ToU)                         # Defines ToU as a Parameter within set T.
                                                                                    # This code uses a fixed feed-in-tariff directly into the objective function. A new parameter can be made for it is desired, as above.        
    
        """ Demand and Generation parameters """                                    # Prosumers fixed demand and generationdata for \mathcal{T} (Not really used in distributed model!)
        def init_demP(X,i,k):                                                           
            return self.kW * self.consumer_data.loc[(i, k), 'demP']                 # Local demand and generation parameters, input from csv
            #return 0.5 * self.consumer_data.loc[(i, k), 'demP']                    # RESER # IMPORTANT: Reduction of 1/2 if reading data in POWER [kW] and not in ENERGY [kWh].
        def init_genP(X,i,k):                                                       # https://pandas.pydata.org/pandas-docs/stable/user_guide/advanced.html
            #return 10.5 * self.consumer_data.loc[(i, k), 'genP']                     # Local demand and generation parameters, input from csv
            return 7.0 * self.consumer_data.loc[(i, k), 'genP']                     # Local demand and generation parameters, input from csv
            #return 0.5 * self.consumer_data.loc[(i, k), 'genP']                    # RESER # IMPORTANT: Reduction of 1/2 if reading data in POWER [kW] and not in ENERGY [kWh].
        self.X.genP = Param(self.X.T, self.X.H, initialize = init_genP)
        self.X.demP = Param(self.X.T, self.X.H, initialize = init_demP)
        
        def init_dem(X,i,k):                                                        # If there are any demand-only customers, assign to demand parameter
            return self.kW * float(self.demand_data.loc[(i, k), 'demP'])
            #return 0.5 * float(self.demand_data.loc[(i, k), 'demP']) # RESER
        try:
            self.X.demand = Param(self.X.T, self.X.D, initialize = init_dem)
        except:
            print("No static demand for this network.")
          
        """ Voltage Limits """ 
        self.X.v2min = Param(initialize=46656); self.X.v2max = Param(initialize=64009)      # -6% of 230V = 216V, 216**2 = 46656;  # 110% of 230V = 253V, 253**2 = 64009
        # self.X.v2min = Param(initialize=25000); self.X.v2max = Param(initialize=99999)    # RESER # Case_A Case_B Case_C 
        #self.X.v2min = Param(initialize=50625); self.X.v2max = Param(initialize=59536)     # -2% of 230V = 225V, 225**2 = 50625;  # +6% of 230V = 244V, 244**2 = 59536 # ACM E-Energy Paper
        
        """ Household Parameters """
        #self.X.hmin = Param(initialize =-10 * self.kW); self.X.hmax = Param(initialize = 10 * self.kW)
        self.X.hmin = Param(initialize =-15 * self.kW)                                      # Minimum and maximum flow into prosumer. Bidirectional flow
        self.X.hmax = Param(initialize = 15 * self.kW)
        self.X.bmin   = Param(initialize =-1.75 * self.kW)                   # Maximum discharging and charging power flow into battery
        self.X.bmax   = Param(initialize = 1.75 * self.kW)
        self.X.cmin   = Param(initialize = 0)                           # Minimum and maximum state of charge of battery        
        self.X.cmax   = Param(initialize = 7.5 * self.kW)
        self.X.soc0   = Param(initialize = 3 * self.kW)                      # Initial state of charge of battery
        self.X.etab   = Param(initialize = 0.92)                        # Battery's efficiency     
        self.X.delta  = Param(default=0.5)
        # RSER Parameters: [-3, 3, 1, 9.8, 3, 0.8]. Standard parameters: [-1.75, 1.75, 0, 7.5, 3, 0.92]
        """ Inverter control """
        self.X.Scap      = Param(self.X.H, mutable = True)                  # Inverter maximum capacity, defined as a percentage of the PV generation
        # self.X.Qmax      = Param(self.X.H, mutable = True)                  # VVC: Maximum reactive power, normally between 15%~60% of maximum S. Tested in algorithm between 5~30%
        self.X.Qmax      = Param(self.X.T, self.X.H, mutable = True)                  # VVC: Maximum reactive power, normally between 15%~60% of maximum S. Tested in algorithm between 5~30%
        self.X.Qmin      = Param(self.X.T, self.X.H, mutable = True)                  # VVC: Maximum reactive power, normally between 15%~60% of maximum S. Tested in algorithm between 5~30%
        self.X.my_max_pv = Param(self.X.H, mutable = True)                                                              # Initializing empty list
        
        for h in sorted(self.H_set):
            self.X.my_max_pv[h] = 0
            for i in self.X.T:                                                  # Searches for the maximum value over the PV generation data. 
                if value(self.X.genP[i,h]) > value(self.X.my_max_pv[h]): 
                    self.X.my_max_pv[h] = self.X.genP[i,h]     # In a more realistic scenario, replace by standarized inverter capacities.
            self.X.Scap[h] = value(self.X.my_max_pv[h])
            for i in self.X.T:                                                  
                self.X.Qmax[i,h] =  0.1 * value(self.X.my_max_pv[h])
                self.X.Qmin[i,h] = -0.1 * value(self.X.my_max_pv[h])
        
        #self.model.Vpoc      = Param(self.model.T, mutable = True)                              # VVC: Voltage at Point of Connection
        #self.model.S      = Var(self.model.T, bounds=(0, self.model.Scap))                     # Variable for apparent power S. Not really used throughout.
        #self.model.Q      = Var(self.model.T, bounds=((-1)*self.model.Qmax,self.model.Qmax))   # VVC: implementation within HEMS optimization. Most likely, will not converge.
        #self.model.Q         = Param(self.model.T, mutable = True)                              # VVC: implementation outside HEMS optimization. Q is A PARAMETER, not a VARIABLE.
        
        
        """ DECISION VARIABLES """
        """ Household Variables """
        self.X.xHouse    = Var(self.X.T, self.X.H, bounds=(self.X.hmin,self.X.hmax))      # Energy flow, p,  to (+) or from (-) prosumer: xHouse[i] = xPlus[i] - xMinus[i]
        self.X.hPlus     = Var(self.X.T, self.X.H, within = NonNegativeReals)                     # Energy flow to (+) prosumer, p^{+}.    
        self.X.hMinus    = Var(self.X.T, self.X.H, within = NonNegativeReals)                     # Energy flow from (-) prosumer, p^{-}.    
        self.X.bSoC      = Var(self.X.T, self.X.H, bounds=(self.X.cmin,self.X.cmax))      # Battery state of charge.
        self.X.xBat      = Var(self.X.T, self.X.H, bounds=(self.X.bmin,self.X.bmax))      # Battery energy flow to charge (+) or discharge (-) the battery: xBat[i] = xBat_in[i] - xBat_out[i]
        self.X.xBat_in   = Var(self.X.T, self.X.H, bounds=(0,self.X.bmax))                    # Battery energy flow to charge (+) the battery.
        self.X.xBat_out  = Var(self.X.T, self.X.H, bounds=(0,self.X.bmax))                    # Battery energy flow to discharge (--) the battery.
        self.X.xPV       = Var(self.X.T, self.X.H, within = NonNegativeReals)                     # PVC: xPV is a variable that allows PV curtailment. This variable can be as high as 
        self.X.xPVC      = Var(self.X.T, self.X.H, within = NonNegativeReals)                     # theoretical PV generation genP, but can be smaller if curtailment is nevessary, given by variable PVC.
        self.X.hQ        = Var(self.X.T, self.X.H, initialize = 0)#, bounds=((-1)*self.model.Qmax,self.model.Qmax))   # VVC: implementation within HEMS optimization. Most likely, will not converge.
        self.X.V_pcc     = Var(self.X.T, self.X.H, bounds=(215.9,253.1))                              # Voltage in point of common coupling, in Volts

        
        # for i in self.model.T:
        #     self.model.xHouse_k[i] = 0; self.model.Lambda_xHouse[i] = 0             
        #     self.model.PVC_k[i] = 0; self.model.Lambda_PVC[i] = 0                                   
        #     self.model.Vpoc[i] = 230; self.model.Q[i] = 0                                     
        #     self.model.xHouse[i] = 0                                                            # Initializing this variable for convention's sake.
        #     self.model.store_xHouse[i], self.model.store_PVC[i], self.model.store_Q[i] = 0, 0, 0

        """ Network Variables """
        self.X.xPlus     = Var(self.X.T, within=NonNegativeReals)
        self.X.xMinus    = Var(self.X.T, within=NonNegativeReals)
        # Generator variables #
        self.X.xGrid     = Var(self.X.T) # Generated active power flow
        self.X.xQ        = Var(self.X.T) # Generated reactive power flow
        # Branches variables #
        self.X.Pij   = Var(self.X.T, self.X.L)
        self.X.Qij   = Var(self.X.T, self.X.L)
        # Bus variables #
        # self.X.xV_E_ij      = Var(self.X.T, self.X.B, bounds=(50,350), initialize = 230) # Real voltage, in Volts # VPP RESER    # Case_A Case_B Case_C
        self.X.xV_E_ij      = Var(self.X.T, self.X.B, bounds=(200,253), initialize = 230) # Real voltage, in Volts 
        self.X.xV_F_ij      = Var(self.X.T, self.X.B, bounds=(-100,100), initialize = 0) # Imaginary voltage, in Volts
        
        # self.X.bar_PVC      = Var(self.X.T, within = NonNegativeReals)       #This_PVC
        # self.X.Total_PVC    = Var(self.X.T, within = NonNegativeReals)      #This_PVC
        # self.X.Total_p_min_PVC  = Var(self.X.T, within = NonNegativeReals)      #This_PVC
        
#            
#        for d in sorted (self.D_set):
#            print("Energy consumption for house number:", d)
#            print("\n\n")
#            for i in sorted (self.T_set):
#                #print(value(self.X.xHouse_k[i,k]))
#                print(value(self.X.demand[i,d]), end=" ")
        
        ## Variables With Pairs on Z##
        # Copies of neighbour variables and pairs #
        # self.X.xHouse_i    = Var(self.X.T, self.X.H, bounds=(self.X.hmin, self.X.hmax))
        # self.X.xHouse_k    = Param(self.X.T, self.X.H, mutable = True)
        # self.X.xPVC_i      = Var(self.X.T, self.X.H, within = NonNegativeReals) #This_PVC
        # self.X.xPVC_k      = Param(self.X.T, self.X.H, mutable = True)      #This_PVC
        
        # self.X.Q_i         = Var(self.X.T, self.X.H)   # Variable for damping how much q changes between iterations
        # self.X.Q_i_Copy    = Param(self.X.T, self.X.H, mutable = True) # Copy for damping Q_i, penalty from previous variable
        # self.X.xPVC_i_Copy = Param(self.X.T, self.X.H, mutable = True) # Copy for damping PVC_i, penalty from previous variable
        # self.X.Q_k         = Param(self.X.T, self.X.H, mutable = True)
        # self.X.Q_k_Copy    = Param(self.X.T, self.X.H, mutable = True) # Copy for analyzing previous result from households to current result of Q_k
        # self.X.V_Copy      = Param(self.X.T, self.X.B, mutable = True)
        # self.X.hPlus     = Var(self.X.T, self.X.H, within = NonNegativeReals)
        # self.X.hMinus    = Var(self.X.T, self.X.H, within = NonNegativeReals)
        # ## Associated Lambdas ##
        # self.X.Lambda_xHouse  = Param(self.X.T, self.X.H, mutable = True)
        # self.X.Lambda_PVC     = Param(self.X.T, self.X.H, mutable = True)       #This_PVC
        # self.X.Lambda_Q       = Param(self.X.T, self.X.H, mutable = True)
        # self.X.Total_PVC        = Var(self.X.T, within = NonNegativeReals)      #This_PVC
        # self.X.Total_p_min_PVC  = Var(self.X.T, within = NonNegativeReals)      #This_PVC
        # self.X.hMinus_k         = Param(self.X.T, self.X.H, mutable = True)
        # for i in self.X.T:
        #     self.X.bar_PVC[i] = 0                                               #This_PVC
        #     self.X.xMinus[i] = 0                                               
        #     self.X.xPlus[i] = 0                                               
        #     for h in self.X.H:
        #         self.X.Lambda_xHouse[i,h] = 0
        #         self.X.Lambda_PVC[i,h]    = 0                                  #This_PVC
        #         self.X.Lambda_Q[i,h]      = 0
        # Setting parameters to zero for initial run on X (not necessary for Z sub-problem)
        
        # Importing initial xHouse_k from bi-level household problems
        # for k in self.H_set:
        #     for i in self.T_set:
        #         self.X.xHouse_i[i,k] = (value(self.HousesADMM[k].HouseX.model.xHouse[i]))
        #         self.X.xHouse_k[i,k] = (value(self.HousesADMM[k].HouseX.model.xHouse[i]))
        #         self.X.hMinus[i,k]   = (value(self.HousesADMM[k].HouseX.model.xMinus[i]))
        #         self.X.hPlus[i,k]    = (value(self.HousesADMM[k].HouseX.model.xPlus[i]))
        #         self.X.xPVC_k[i,k]   = (value(self.HousesADMM[k].HouseX.model.PVC[i]))      #This_PVC
        #         self.X.xPVC_i[i,k]   = (value(self.HousesADMM[k].HouseX.model.PVC[i]))      #This_PVC
        #         self.X.hMinus_k[i,k] = (value(self.HousesADMM[k].HouseX.model.xMinus[i]))   #This_PVC
        #         self.X.Q_k[i,k]      = (value(self.HousesADMM[k].HouseX.model.Q[i]))
        #         self.X.Q_i[i,k]      = 0
        #         self.X.Q_i_Copy[i,k] = 0
        #         self.X.xPVC_i_Copy[i,k] = 0                                                 #This_PVC
                #self.X.xHouse_k[i,k] = 0
                
        ########################### Objective and constraints ###########################
        ### Objective function: X subproblem ###
        # def Xsub_rule(X):
        #     return sum(( self.X.c2[i]*(self.X.xPlus[i]**2) + self.X.c1[i]*self.X.xPlus[i] + 
        #            sum(( self.X.ToU[i] * (self.X.hPlus[i,h]) + (-0.10) * (self.X.hMinus[i,h]) +
        #                 (1)*self.X.Lambda_xHouse[i,h]*(self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h]) +
        #                 0.5*self.X.Ro * ((self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h])**2)
        #             #    + (1)*self.X.Lambda_PVC[i,h]*(self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h]) +       #This_PVC
        #             #    0.5*self.X.Ro_PVC * ((self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h])**2)             #This_PVC
        #                 + 0.5* 1 * ((self.X.Q_i[i,h] - self.X.Q_k[i,h])**2)
        #                 + 0.5* 5 * ((self.X.Q_i[i,h] - self.X.Q_i_Copy[i,h])**2)) for h in self.X.H)
        #            + 0.10 * self.X.bar_PVC[i]                                                           #This_PVC
        #            ) for i in self.X.T)
        # self.X.Xsub = Objective(rule=Xsub_rule)

#        def Xsub_rule_PVC(X):
#            return sum(( self.X.c2[i]*(self.X.xPlus[i]**2) + self.X.c1[i]*self.X.xPlus[i] + 
#                   sum(( self.X.ToU[i] * (self.X.hPlus[i,h]) + (-0.10) * (self.X.hMinus[i,h]) +
#                        (1)*self.X.Lambda_xHouse[i,h]*(self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h]) +
#                        0.5*self.X.Ro * ((self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h])**2)
#                        + (1)*self.X.Lambda_PVC[i,h]*(self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h]) +        #This_PVC   #Migue
#                        0.5*self.X.Ro_PVC * ((self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h])**2)              #This_PVC   #Migue
##                        + 0.5* 5 * ((self.X.xPVC_i[i,h] - self.X.xPVC_i_Copy[i,h])**2)                 #This_PVC
#                        + 0.5* 10 * ((self.X.Q_i[i,h] - self.X.Q_k[i,h])**2)
#                        + 0.5* 10 * ((self.X.Q_i[i,h] - self.X.Q_i_Copy[i,h])**2)) for h in self.X.H)
#                   + (50) * self.X.bar_PVC[i]                                                           #This_PVC
#                   ) for i in self.X.T)
#        self.X.Xsub_PVC = Objective(rule=Xsub_rule_PVC)

        def Xsub_rule_PVC(X):
            return sum(( self.X.c2[i]*(self.X.xPlus[i]**2) + self.X.c1[i]*self.X.xPlus[i] +             # Case_A Case_B Case_C
                   sum(( self.X.ToU[i] * (self.X.hPlus[i,h]) + (-0.10) * (self.X.hMinus[i,h]) 
#                         + (1)*self.X.Lambda_xHouse[i,h]*(self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h]) +
#                         0.5*self.X.Ro * ((self.X.xHouse_i[i,h] - self.X.xHouse_k[i,h])**2)
#                         + (1)*self.X.Lambda_PVC[i,h]*(self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h]) +        #This_PVC   #Migue
#                         0.5*self.X.Ro_PVC * ((self.X.xPVC_i[i,h] - self.X.xPVC_k[i,h])**2)              #This_PVC   #Migue
# #                        + 0.5* 5 * ((self.X.xPVC_i[i,h] - self.X.xPVC_i_Copy[i,h])**2)                 #This_PVC
#                         + (1)*self.X.Lambda_Q[i,h]*(self.X.Q_i[i,h] - self.X.Q_k[i,h])
#                         + 0.5*self.X.Ro_Q * ((self.X.Q_i[i,h] - self.X.Q_k[i,h])**2)
#                         + 0.5* 2.5 * ((self.X.Q_i[i,h] - self.X.Q_i_Copy[i,h])**2)
                        ) for h in self.X.H)
                   #+ (50) * self.X.bar_PVC[i]                                                           #This_PVC # Case_A Case_B Case_C Case_D Case_E
                   ) for i in self.X.T)
        self.X.Xsub_PVC = Objective(rule=Xsub_rule_PVC)


### CHANGE THIS BACK: 0.061 TO 0.1
        
        #        def cost_rule(model):
#            return sum((self.model.ToU[i]*self.model.xPlus[i] + self.model.xMinus[i]*(-0.00010) +
#                       (-1)*self.model.Lambda_xHouse[i]*(self.model.xHouse[i] - self.model.xHouse_k[i]) +
#                       0.5*self.Ro * ((self.model.xHouse[i] - self.model.xHouse_k[i])**2))  for i in self.model.T)
#        self.model.cost = Objective(rule=cost_rule)
#    
        # Prosumers power rule
        # def local_power_rule (X, i, h):
        #     return self.X.hPlus[i,h] - self.X.hMinus[i,h] == self.X.xHouse_i[i,h]
        # self.X.local_power = Constraint(self.X.T, self.X.H, rule=local_power_rule)
        
        # Grid power rule
        def power_rule (X, i):
            return self.X.xPlus[i] - self.X.xMinus[i] == self.X.xGrid[i]
        self.X.power = Constraint(self.X.T, rule=power_rule)
        
        def voltage_limits_rule (X, i, b):      # Absolute Voltage limits rule and Active voltage reference
            if b == 0:                              # Slack (generation) bus
                return (self.X.xV_E_ij[i,b] == 230)
            else:
                return  inequality(self.X.v2min, (self.X.xV_E_ij[i,b]**2 + self.X.xV_F_ij[i,b]**2), self.X.v2max)
        self.X.voltage_limits = Constraint(self.X.T, self.X.B, rule=voltage_limits_rule)

        def voltage_limits_rule_Q (X, i, b):    # Reactive voltage reference 
            if b == 0:
                return (self.X.xV_F_ij[i,b] == 0)
            else: 
                return Constraint.Skip
        self.X.voltage_limits_Q = Constraint(self.X.T, self.X.B, rule=voltage_limits_rule_Q)
        
        def voltage_HEM_rule (X, i, k):      # Absolute Voltage limits rule and Active voltage values for HEM 
            try:
                return (self.X.V_pcc[i,k] == sqrt(self.X.xV_E_ij[i,k]**2 + self.X.xV_F_ij[i,k]**2))
            except:
                return Constraint.Skip
        self.X.voltage_HEM = Constraint(self.X.T, self.X.H, rule=voltage_HEM_rule) 
        
        def XPij_balance_rule(X, i, b, j):
            return self.X.Pij[i,(b,j)] == (self.M_g[b][j]*(self.X.xV_E_ij[i,b]**2+self.X.xV_F_ij[i,b]**2-self.X.xV_E_ij[i,b]*self.X.xV_E_ij[i,j]-self.X.xV_F_ij[i,b]*self.X.xV_F_ij[i,j])+
                       self.M_b[b][j]*(self.X.xV_E_ij[i,b]*self.X.xV_F_ij[i,j]-self.X.xV_F_ij[i,b]*self.X.xV_E_ij[i,j]))/self.Y_kW
        self.X.Pij_balance = Constraint(self.X.T, self.X.L, rule=XPij_balance_rule)
        
        def XQij_balance_rule(X, i, b, j):
            return self.X.Qij[i,(b,j)] == ((-1)*self.M_b[b][j]*(self.X.xV_E_ij[i,b]**2+self.X.xV_F_ij[i,b]**2-self.X.xV_E_ij[i,b]*self.X.xV_E_ij[i,j]-self.X.xV_F_ij[i,b]*self.X.xV_F_ij[i,j])+
                       self.M_g[b][j]*(self.X.xV_E_ij[i,b]*self.X.xV_F_ij[i,j]-self.X.xV_F_ij[i,b]*self.X.xV_E_ij[i,j]))/self.Y_kW
        self.X.Qij_balance = Constraint(self.X.T, self.X.L, rule=XQij_balance_rule)
    
        #Replaced L by actual L (not LuL), created LuL, error for index ((1,0) not valid for Pij anymore!). Trying to change balance rules: goes nowhere? Instead, using LuL as L, hence obsolete Qji & Pji.

        def Xbus_active_balance_rule (X, i, b):  # Bus active power balance constraint 
            if b == 0:      # Generation bus;  # Formula of power sent from node 0 to node 1
                return self.X.xGrid[i] == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b])
            else:           # All consuming buses; each accounting for households which are members (m) of local aggregator on bus (b)
                # Change for additional DEMAND
                #return  (-1) * ( sum((self.X.xHouse_i[i,m]) for m in self.Aggre[b]) + 
                #         sum((self.X.demand[i,d]) for d in self.Demns[b]) ) == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b])
                # Original:
                return  (-1) * sum((self.X.xHouse[i,m]) for m in self.Aggre[b]) == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b]) 
                # Adding PVC difference:  #This_PVC CHECK SIGNAL!
                #return  (-1) * sum((self.X.xHouse_i[i,m]+(self.X.xPVC_i[i,m]-self.X.xPVC_k[i,m])) for m in self.Aggre[b]) == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b]) 
        self.X.local_active_balance = Constraint(self.X.T, self.X.B, rule=Xbus_active_balance_rule) # Change for additional DEMAND
        
#         def Xbus_active_balance_rule_PVC (X, i, b):  # Bus active power balance constraint 
#             if b == 0:      # Generation bus;  # Formula of power sent from node 0 to node 1
#                 return self.X.xGrid[i] == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b])
#             else:           # All consuming buses; each accounting for households which are members (m) of local aggregator on bus (b)
#                 return  (-1) * sum((self.X.xHouse_i[i,m]+(self.X.xPVC_i[i,m]-self.X.xPVC_k[i,m])) for m in self.Aggre[b]) == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b]) 
# #                return  (-1) * sum((self.X.xHouse_i[i,m]+self.X.xPVC_i[i,m]) for m in self.Aggre[b]) == 0.5 * sum((self.X.Pij[i,(b,k)]) for k in self.Neigh[b]) 
#         self.X.local_active_balance_PVC = Constraint(self.X.T, self.X.B, rule=Xbus_active_balance_rule_PVC) #
        
        # Are these required?? Not formulated in paper!
        def Xbus_reactive_balance_rule (X, i, b): # Bus active power balance constraint 
            if b == 0:      # Generation bus; 
                return self.X.xQ[i] == 0.5 * sum(self.X.Qij[i,(b,k)] for k in self.Neigh[b])
            else:           # All consuming buses; each accounting for households which are members (m) of local aggregator on bus (b)
                return  sum((self.X.hQ[i,m]) for m in self.Aggre[b]) == 0.5 * sum(self.X.Qij[i,(b,k)] for k in self.Neigh[b])
        self.X.local_reactive_balance = Constraint(self.X.T, self.X.B, rule=Xbus_reactive_balance_rule)
        
        # Feeder capacity
        def feeder_capacity_rule (X, i):
            return inequality(-100, self.X.xGrid[i], 100)                       # Case_A Case_B Case_C Network 42
        self.X.feeder_capacity = Constraint(self.X.T, rule=feeder_capacity_rule)
        
        #Initial time period
        def initialization_rule (X):
            return self.X.xMinus[0] == 0
        self.X.Initialization= Constraint(rule=initialization_rule )
        
#         def PVC_aggregator_rule (X, i, k):                                     #This_PVC
#             return self.X.xPVC[i,k] <= self.X.bar_PVC[i]                     #This_PVC #Rewrite xPVC_i
#             # return  (self.X.xPVC[i,k] * self.X.Total_PVC[i]) / (
#                 # (self.X.xPVC[i,k] + self.X.hMinus[i,k] + 0.0001) * self.X.Total_p_min_PVC[i]) <= self.X.bar_PVC[i]                     #This_PVC #Rewrite xPVC_i
# #            return  0.1 <= (1/(1+exp(-1000*((self.X.xPVC_k[i,k] + self.X.hMinus_k[i,k])-self.X.bar_PVC[i])))) * (self.X.hMinus[i,k]) + (
# #                    10 * 1/(1+exp(-1000*(-(self.X.xPVC_k[i,k] + self.X.hMinus_k[i,k])+self.X.bar_PVC[i])))) - self.X.bar_PVC[i]     #This_PVC 
#         self.X.PVC = Constraint(self.X.T, self.X.H, rule=PVC_aggregator_rule)  #This_PVC
        
        # def PVC_rule_CheckSum (X, i, k):                                            #This_PVC          #Rewrite 
        #     return self.X.xPVC_i[i,k] <= self.X.xPVC_k[i,k] + self.X.hMinus_k[i,k]
        # self.X.PVC_CheckSum = Constraint(self.X.T, self.X.H, rule=PVC_rule_CheckSum)            #This_PVC
        
        # def PVC_sum_rule_PVC (X, i):                                            #This_PVC          #Rewrite 
        #     return sum((self.X.xPVC[i,k]) for k in self.X.H) == self.X.Total_PVC[i]
        # self.X.PVC_sum_PVC = Constraint(self.X.T, rule=PVC_sum_rule_PVC)            #This_PVC
        
        # def PVC_sum_rule_Gen (X, i):                                            #This_PVC          #Rewrite 
        #     return sum((self.X.xPVC[i,k] + self.X.hMinus[i,k]) for k in self.X.H) == self.X.Total_p_min_PVC[i]
        # self.X.PVC_sum_Gen = Constraint(self.X.T, rule=PVC_sum_rule_Gen)            #This_PVC
        
        # def PVC_sum_rule (X, i):                                            #This_PVC          #Rewrite 
        #     return self.X.Total_PVC[i] * 0 <= sum((self.X.xPVC_i[i,k]) for k in self.X.H)  #This_PVC 
        #     #return sum((self.X.xPVC_k[i,k]) for k in self.X.H)*1  <= sum((self.X.xPVC_i[i,k]) for k in self.X.H)  #This_PVC 
        # self.X.PVC_sum = Constraint(self.X.T, rule=PVC_sum_rule)            #This_PVC
        
#        def PVC_avg_rule (X, i, k):                                            #This_PVC          #Rewrite 
#            return (1/(1+exp(-1000*(self.X.hMinus_k[i,k]-0.1)))) * (self.X.Total_PVC[i] * 0.25)/len(self.H_set) <= (self.X.xPVC_i[i,k])  #This_PVC 
#        self.X.PVC_avg = Constraint(self.X.T, self.X.H, rule=PVC_avg_rule)            #This_PVC
        
        """ Household Constraints """
        def local_power_rule (X, i, k):                                                        # Not enforcing xMinus.xPlus = 0 because 
            return self.X.hPlus[i,k] - self.X.hMinus[i,k] == self.X.xHouse[i,k]                # ToU > FiT ensures xMinus.xPlus = 0 nevertheless.
        self.X.local_power = Constraint(self.X.T, self.X.H, rule=local_power_rule)             # If enforcing, then use bilinear constraint and not simply xMinus.xPlus = 0.
        
        def local_balance_rule (X, i, k):           
            return (self.X.xHouse[i,k] == (self.X.xBat[i,k] + self.X.demP[i,k] - self.X.xPV[i,k]))        
        self.X.local_balance = Constraint(self.X.T, self.X.H, rule=local_balance_rule)        # Balance equation including battery.
        
        """ PV Curtailment (PVC) """
        def PV_rule (X, i, k):                                                                 # Limiting output of PV as variable, not as parameter. Enables PV curtailment.
            return self.X.xPV[i,k] <= self.X.genP[i,k]
        self.X.PV_gen = Constraint(self.X.T, self.X.H, rule=PV_rule)
        
        def PVC_rule (X, i, k):                                                                # Defining PV curtailment.
            return self.X.xPVC[i,k] == self.X.genP[i,k] - self.X.xPV[i,k]
        self.X.PVC_Const = Constraint(self.X.T, self.X.H, rule=PVC_rule)
        
        """ Inverter capacity """
        def Inv_Capacity_rule (X, i, k):                                                       # Limiting PV based on available inverter's apparent rated power Scap,
            return (self.X.xPV[i,k])**2 + (self.X.hQ[i,k])**2 <= self.X.Scap[k]**2             # and required reactive power from VVC response, Q.
        self.X.Inv_Capacity = Constraint(self.X.T, self.X.H, rule=Inv_Capacity_rule)        
        
        """ Battery """
        def local_bat_rule (X, i, k):
            return self.X.xBat_in[i,k] - self.X.xBat_out[i,k] == self.X.xBat[i,k]
        def SoC_rule (X, i, k):                                                                # Battery charging equation, considering a single variable or separated dis/charging variables.
            #return self.X.bSoC[i,k] == (self.X.bSoC[i-self.X.delta] + self.X.etab*self.X.xBat[i,k])
            return self.X.bSoC[i,k] == (self.X.bSoC[i-value(self.X.delta),k] + (self.X.etab*self.X.xBat_in[i,k] - self.X.xBat_out[i,k]*self.X.etab))
        self.startend=[0, 23.5]
        def StartEndSoC_rule (X, i, k):
            return (self.X.bSoC[i,k] == self.X.soc0)
        
        self.X.battery_SoC   = Constraint(self.X.T2, self.X.H, rule=SoC_rule)                 # Note the use of set T2 instead of T, since it excludes time [0] for calculations.
        self.X.StartEndSoC   = Constraint(self.startend, self.X.H, rule=StartEndSoC_rule)     # Enforces start and end SoC for battery. Modify for rolling horizon implementation.    
        self.X.local_bat     = Constraint(self.X.T, self.X.H, rule=local_bat_rule)            # Separates charging and discharging variables.
        
        
        """ Volt-Var Control """
        #RANGE_POINTS = {216.0:(-1)*self.model.Qmax, 225.0:0.0, 244.0:0.0, 253.0:self.model.Qmax}
        
        # RANGE_POINTS = {215.9:value(self.X.Qmax[i,k]), 225.0:0.0, 244.0:0.0, 253.1:value(self.X.Qmin[i,k])}
        # def f(X, i, k, x):
        #     return RANGE_POINTS[x]
        # RANGE_POINTS = {215.9:value(self.X.Qmax[i,k]), 225.0:0.0, 244.0:0.0, 253.1:value(self.X.Qmin[i,k])}
        
        def f(X, i, k, x):
            if x == 215.9:
                return value(self.X.Qmax[i,k])
            elif x == 225.0:
                return 0.0
            elif x == 231.0:
                return 0.0
            elif x == 244.0:
                return 0.0
            else:
                return value(self.X.Qmin[i,k])
        
        self.X.Q_Curve = Piecewise(self.X.T, self.X.H,                            # Indexing sets
                                        self.X.hQ, self.X.V_pcc,                       # Range and domain variables
                                        pw_pts = [215.9, 225.0, 231.0, 244.0, 253.1], 
                                        pw_constr_type = 'EQ', 
                                        # pw_repn = 'CC', # Did not work with Knitro for nearly 24h simulation, gap 0.03%
                                        # pw_repn = 'INC',
                                        pw_repn = 'LOG', # Error: 'Q_Curve[0.0,1]' does not have a list of domain points with length (2^n)+1
                                        #pw_repn = 'MC',
                                        #pw_repn = 'DLOG',
                                        f_rule = f,
                                        # force_pw = True)
                                        # f_rule = {215.9:(self.X.Qmax), 225.0:0.0, 244.0:0.0, 253.1:(self.X.Qmin)},
                                        # force_pw = True)
                                        # f_rule = [0.03, 0.0, 0.0, -0.03], # f)
                                        # f_rule = [value(self.X.Qmax[i,k]), 0, 0, (-1)*value(self.X.Qmax[i,k])], # f)
                                        force_pw = True)
        
        # for idx in model.X.index_set():
        #     PW_PTS[idx] = [-2.0 + i*step for i in range(num_points)]   # [-2.0, ..., 2.0]

        
        # Copy Vpoc into a variable 216 < Vh < 253 ? # page 28 in https://buildmedia.readthedocs.org/media/pdf/pyomo/latest/pyomo.pdf
        
        
        print('Model X built in ' ,time.time() - time_start, ' s. \n------------')
    
        
    ''' Defines a distribution network over existing buses, with admittance matrix, neighbouring buses and house aggregator dictionaries'''
    def distribution_network(self, network):     
        Time_start = time.time()
        
        # Initialize network data structures
        self.M_g = []  # Conductance matrix
        self.M_b = []  # Susceptance matrix
        self.Neigh = {}  # Dictionary of neighboring buses
        
        # Base network initialization
        time_matrix = time.time()  # Track matrix build time
        
        # Load matrix dictionaries from .mat files for matrix initialization
        # Load matrix dictionaries from .mat files for matrix initialization
        network_dir = os.path.dirname(os.path.abspath(__file__))
        Dict_B = scipy.io.loadmat(os.path.join(network_dir, 'Networks', f'{self.Ordenic.loc[network, "B"]}.mat'))
        Dict_G = scipy.io.loadmat(os.path.join(network_dir, 'Networks', f'{self.Ordenic.loc[network, "G"]}.mat'))

        # Resolve correct variable keys inside .mat files (fallback to 'G'/'B' or first non-meta key)
        def resolve_key(mat_dict, preferred):
            keys = [k for k in mat_dict.keys() if not k.startswith('__')]
            if isinstance(preferred, str) and preferred in mat_dict:
                return preferred
            if 'G' in mat_dict:
                return 'G'
            if 'B' in mat_dict:
                return 'B'
            return keys[0] if keys else None

        keyG = resolve_key(Dict_G, self.Ordenic.loc[network, 'G'])
        keyB = resolve_key(Dict_B, self.Ordenic.loc[network, 'B'])
        G_base = Dict_G[keyG]
        B_base = Dict_B[keyB]
        
        if network == "41" or network == "43":
            self.M_g = (+0.13) * G_base     # PVVC
            self.M_b = (+0.14) * B_base     # PVVC
        elif network == '2':
            #g =  1.66667 # Conductance for all lines. Equivalent impedance: (0.15 + j 0.26 = 0.3 | 60 degrees) Ohms for each line.
            #b = -2.88675 # Susceptance for all lines 
            #g =  5 # Conductance for all lines. Equivalent impedance: (0.05 + j 0.09 = 0.1 | 60 degrees) Ohms for each line.
            #b = -8 # Susceptance for all lines.  Bi Lvl ## NOT OK ##
            #g =  10 # Conductance for all lines. Equivalent impedance: (0.05 + j 0.09 = 0.1 | 60 degrees) Ohms for each line.
            #b = -16 # Susceptance for all lines.  Bi Lvl ## NOT OK ##
            g =  15 # Conductance for all lines. Equivalent impedance: (0.05 + j 0.09 = 0.1 | 60 degrees) Ohms for each line.
            b = -24 # Susceptance for all lines. Bi Lvl ## OK ##
            
            self.M_g = [
                    [0, g*10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [g*10, 0, g, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, g, 0, g, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, g, 0, g*2, 0, 0, 0, g, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, g*2, 0, g*2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, g*2, 0, g*4, g*4, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, g*4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, g*4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, g, 0, 0, 0, 0, 0, g*3, 0, g, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, g*3, 0, g*4, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, g*4, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, g, 0, 0, 0, g, g, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, g, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, g, 0, 0, g*4, g*4],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, g*4, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, g*4, 0, 0]]
        
            self.M_b = [
                    [0, b*10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [b*10, 0, b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, b, 0, b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, b, 0, b*2, 0, 0, 0, b, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, b*2, 0, b*2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, b*2, 0, b*4, b*4, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, b*4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, b*4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, b, 0, 0, 0, 0, 0, b*3, 0, b, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, b*3, 0, b*4, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, b*4, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, b, 0, 0, 0, b, b, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b, 0, 0, b*4, b*4],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b*4, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b*4, 0, 0]]
        
        else:
            #print(self.Ordenic.loc[network), 'G'], self.Ordenic.loc[network, 'B'])
            Dict_G = scipy.io.loadmat('./Networks/' + self.Ordenic.loc[network, 'G'] + '.mat')
            Dict_B = scipy.io.loadmat('./Networks/' + self.Ordenic.loc[network, 'B'] + '.mat')
            keyG = resolve_key(Dict_G, self.Ordenic.loc[network, 'G'])
            keyB = resolve_key(Dict_B, self.Ordenic.loc[network, 'B'])
            G_base = Dict_G[keyG]
            B_base = Dict_B[keyB]
            #Dict_G = scipy.io.loadmat('/Py/Network3/G.mat')
            #Dict_B = scipy.io.loadmat('/Py/Network3/B.mat')
            if network == "44" or network == "42":
                #self.M_g = (+0.05) * G_base
                #self.M_b = (+0.05) * B_base
                #self.M_g = (+0.3) * G_base # 57 iter
                #self.M_b = (+0.3) * B_base
                self.M_g = (+0.145) * G_base     # PVVC
                self.M_b = (+0.145) * B_base     # PVVC
#                self.M_g = (+0.15) * G_base    # Original
#                self.M_b = (+0.15) * B_base    # Original
            elif network == "41" or network == "43":
                #self.M_g = (+0.07) * G_base
                #self.M_b = (+0.07) * B_base
                self.M_g = (+0.13) * G_base     # PVVC
                self.M_b = (+0.14) * B_base     # PVVC
#                self.M_g = (+0.15) * G_base     # Original
#                self.M_b = (+0.15) * B_base     # Original
                
            elif network == "46":
                self.M_g = (+0.025) * G_base     # PVVC
                self.M_b = (+0.03)  * B_base     # PVVC
                
            elif network == "47":
                self.M_g = (+0.12)  * G_base     # PVVC
                self.M_b = (+0.135) * B_base     # PVVC

                
            else:
                #print (Dict_G.items(), "\n", Dict_B.items())
                #self.M_g = (+10) * Dict_G[self.Ordenic.loc[int(network), 'G']] # Works for Network 5 
                #self.M_b = (+10) * Dict_B[self.Ordenic.loc[int(network), 'B']] # Works for Network 5 
                self.M_g = (+1) * G_base
                self.M_b = (+1) * B_base
                
            print("Time to build matrixes:", time.time()-time_matrix)


        time_dict = time.time()    
        n_buses = int(self.Ordenic.loc[network, 'Buses'])
        for i in range(n_buses):                  # Restrict dictionaries to configured number of buses
            lst = []                        # comparing to: (multiplying zeros from impedance matrix on non-neighbouring elements) or
            lst2 = []                       # (comparing to searching for all houses to corresponding buses).
            for m in self.H_set:     
                if i == self.consumer_data.loc[(0, m), 'B']:    # Searches each house, and compares its bus (B) to current search (i) bus. 
                    lst2.append(m)                              # If true, appends to list, passed into dictionary further ahead.
            for j in range(n_buses):              # Restrict neighbors to configured bus range
                if self.M_g[i][j] != 0:
                    lst.append(j)
            # Initialize on first iteration
            if i == 0:
                self.Neigh = {}
                self.Aggre = {}       # Empty dictionary declaration
            
            # Add entries for each bus, including bus 0
            self.Neigh[i] = lst    # Using self.Neigh looks enough, instead of self.model.Neigh.
            self.Aggre[i] = lst2    # Assign aggregator list for this bus
                
#        print ("Neighbouring buses list: \n", self.Neigh.items(), '\n')
#        print ("Regional aggregator list: \n", self.Aggre.items(), '\n')
        
        try:
            for i in range(n_buses):                  # Restrict demand-only mapping to configured buses
                lst3 = []                       # (comparing to searching for all demand-only houses to corresponding buses). 
                for m in self.D_set:     
                     if i == self.demand_data.loc[(0, m), 'B']:    # Searches each house, and compares its bus (B) to current search (i) bus. 
                         lst3.append(m)                              # If true, appends to list, passed into dictionary further ahead.
                if i == 0:
                    self.Demns = {}       # Empty dictionary declaration
                else:
                    self.Demns.update({i : lst3})
#            print ("Regional demand-exclusive list: \n", self.Demns.items(), '\n')
        except:
            print("No static demand for this network.")
    
        print("Time to create dictionaries:", time.time()-time_dict)
        
    def solve(self,network,price, criteria_abs, criteria_rel):
        
        #Ex_solver = input("Please type in a linear solver for IPOPT (standard: MA27; basic: MUMPS):\n")
        #Ex_acc = float(input("Please type in an acceptable termination criteria (Epsilon) (e.g. 0.25):\n"))
        #Ex_fin = float(input("Please type in a finishing termination criteria (Epsilon) (e.g. 0.05):\n"))

#        self.X.Xsub_PVC.deactivate()                    ##This_PVC      #Rewrite
        # self.X.local_active_balance_PVC.deactivate()    ##This_PVC      #Rewrite
#        for k in self.H_set:
#                self.HousesADMM[k].HouseX.model.cost_PVC.deactivate()     #This_PVC     #Rewrite
                
        # self.X.Xsub.deactivate()                    ##This_PVC      #Rewrite
        # self.X.local_active_balance.deactivate()    ##This_PVC      #Rewrite       # We already consider changes on p, but changes on PVC & p sound weird!
        # for k in self.H_set:
        #     self.HousesADMM[k].HouseX.model.cost.deactivate()     #This_PVC     #Rewrite
        #     self.HousesADMM[k].HouseX.model.cost_PVC.activate()   #This_PVC     #Rewrite
        
        
        #e_abs = 0.0001; e_rel = 0.001
        e_abs = criteria_abs; e_rel = criteria_rel
        
        algo_time = 0
        time_start = time.time()
        # solver = pyomo.opt.SolverFactory('ipopt')
        # solver.options['linear_solver'] = 'ma27'
        # solver.options['max_iter']= 10000 #number of iterations you wish
        # Try local BONMIN executable first
        solver = None
        
        self.visualize_results = lambda network: self._create_visualizations(network)
        
        try:
            # Look for BONMIN in standard locations
            bonmin_paths = [
                os.path.join(os.path.dirname(__file__), 'bonmin', 'bonmin.exe'),  # Project bonmin folder
                os.path.join(os.path.dirname(__file__), 'Bonmin-1.4.0-win32-msvc9', 'bin', 'bonmin.exe'),  # Original location
                'bonmin.exe',  # System path
            ]
            
            # Try each potential path
            for bonmin_path in bonmin_paths:
                if os.path.exists(bonmin_path):
                    print(f"Found BONMIN at: {bonmin_path}")
                    solver = pyomo.opt.SolverFactory('bonmin', executable=bonmin_path)
                    solver.options['bonmin.algorithm'] = 'B-BB'
                    solver.options['bonmin.time_limit'] = 3600
                    solver.options['ipopt.linear_solver'] = 'mumps'
                    print("Using BONMIN solver with MUMPS linear solver")
                    break
                    
            if solver is None:
                print("BONMIN not found in standard locations")
                # Fall back to IPOPT
                solver = pyomo.opt.SolverFactory('ipopt')
                if solver is not None and solver.available():
                    solver.options['max_iter'] = 10000
                    solver.options['linear_solver'] = 'mumps'
                    print("Using IPOPT solver with MUMPS linear solver")
                        
        except Exception as e:
            print(f"Solver error: {str(e)}")
            
        if solver is None or not solver.available():
            raise RuntimeError("""No suitable solver (BONMIN or IPOPT) found. Please:
            1. Download BONMIN from https://ampl.com/dl/open/bonmin/bonmin-win32.zip
            2. Extract and place bonmin.exe in a folder called 'bonmin' in your project directory
            3. Or install IPOPT via Conda: conda install -c conda-forge ipopt
            """)

        # def set_minlp_solver_options(solver):
        #     """Set MINLP solver options.
        #     Set the options of the MINLP solver.
        #     Parameters
        #     ----------
        #     solver: pyomo.opt.SolverFactory
        #         The solver interface.
        #     """
        #     minlp_solver_options = [('bonmin.num_resolve_at_root', 10),
        #                             ('bonmin.num_retry_unsolved_random_point', 5),
        #                             ('bonmin.num_resolve_at_infeasibles', 5),
        #                             ('bonmin.algorithm', 'B-BB'),
        #                             ('bonmin.time_limit', 45),
        #                             ('acceptable_tol', 1.0e-3),
        #                             ('max_cpu_time', 20),
        #                             ('max_iter', 1000),
        #                             ('bound_relax_factor', 0.0),
        #                             ('bonmin.linear_solver', 'ma27')]
        #     # minlp_solver_rand_seed_option = 'bonmin.random_generator_seed'
        #     minlp_solver_max_seed = 2**31 - 2
        
        #     for (opt_name, opt_value) in minlp_solver_options:
        #         solver.options[opt_name] = opt_value
        
        
        
            # if (minlp_solver_rand_seed_option is not None):
            #     solver.options[minlp_solver_rand_seed_option] = np.random.randint(minlp_solver_max_seed)
        
        # -- end function
        # set_minlp_solver_options(solver)
        
        
        
        # solver.options['linear_solver'] = 'ma27'
        #solver.minlp_solver_options['linear_solver'] = 'ma27'
        # solver.options['ma27_la_init_factor'] = 5
        # solver.options['ipopt.linear_solver'] = 'ma27'
        # solver.options['nlp_linear_solver'] = 'ma27'
        #print('Previously, max number of iterations:', solver.options['max_iter'])
        
        
        # solver.options.option_file_name = "bonmin.opt"
        # with open("bonmin.opt", "w") as f:
        #     # f.write() # Here you can specify options for BONMIN using the "bonmin." prefix
        #     f.write("linear_solver ma27 \n") # This is the IPOPT option
        #     # f.write("nlp_linear_solver ma27 \n") # This is the IPOPT option
        #     f.write("ipopt.linear_solver ma27\n") # This is the BONMIN option
        #     f.write("bonmin.linear_solver ma27\n") # This is the BONMIN option
        
        
        print('----------------------------------------------------------------'+
              '\nBeginning solution of OPF problem.')
        
        # Solve the optimization problem
        self.result_x = solver.solve(self.X, tee = True)
        # self.result_x = solver.solve(self.X, tee = True, options_string="linear_solver=ma27 ipopt_linear_solver=ma27")
        print('Sucessful solution for X. Cost:', value(self.X.Xsub_PVC), "solution time:", time.time() - time_start)
        
        # After successful solve, create visualizations
        if self.result_x.solver.status == pyomo.opt.SolverStatus.ok:
            self._create_visualizations(network)
            print("\nVisualization plots and summary saved in the Results folder.")
        
        # Use repository-local Results directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, 'Results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Generate filename with timestamp
        fname = 'Central_Results_{}_{}.csv'.format(
            network, 
            datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        )
        Ofile = open(os.path.join(results_dir, fname), 'w', newline='')
        writer = csv.writer(Ofile,delimiter=',', quotechar='|', quoting = csv.QUOTE_MINIMAL)
        writer.writerow([network,price])
        writer.writerow(['k','Cost','Time','AvgHouse','r_k','s_k','e_p','e_d'])
        

        g_register, X_V_E, X_V_F = [], [], []
        d_register = []; ep_register = []; ed_register = []; timeX_register = []; timeH_register = []
        r_k = 10; s_k = 10
        e_prim = 1; e_dual = 1;
        t = 1; pp = 0
        
        Adjust_Ro = 0.21 #This_PVC
        
        
        
#        PVCfile= open('/media/daniel/HDDfiles/Projects/CommProject/ADMM_MOPF/Results/PVC_R/RhoRho/1.Mu_PVC_Flat_0x_Alpha50-Adj.21_R5-r2k_5xPV_Out_Q,05_' + 
#                    str(datetime.datetime.now()) + '.csv', "w")                                     #This_PVC
#        PVCwriter = csv.writer(PVCfile,delimiter=',', quotechar='|', quoting = csv.QUOTE_MINIMAL)   #This_PVC
#        
#        pfile= open('/media/daniel/HDDfiles/Projects/CommProject/ADMM_MOPF/Results/PVC_R/RhoRho/1.Mu_p_Flat_0x_Alpha50-Adj.21_R5-r2k_5xPV_Out_Q,05_' + 
#                    str(datetime.datetime.now()) + '.csv', "w")                                     #This_PVC
#        pwriter = csv.writer(pfile,delimiter=',', quotechar='|', quoting = csv.QUOTE_MINIMAL)   #This_PVC
        
#         print('  k  |    Cost    | Time | Avg/House |   r_k   |   s_k   |  e_p  |  e_d  | Rho |')
#         #while r_k > Ex_fin or s_k > Ex_fin:
#         while r_k > e_prim or s_k > e_dual:
        
# #            for i in sorted (self.T_set):                                           # This_PVC #Rewrite
# #                HousePVC  = []                                                      # This_PVC #Rewrite
# #                OPF_PVC   = []                                                      # This_PVC #Rewrite
# #                PVC_Bar   = []                                                      # This_PVC #Rewrite
# #                p_agg     = []
# #                p_house   = []
# #                p_agg_m   = []
# #                p_house_m = []
# #                p_agg_p   = []
# #                p_house_p = []
# #                p_total_m = []
# #                p_total_p = []
# #                for k in sorted (self.H_set):                                       # This_PVC #Rewrite
# #                    HousePVC.append(value(self.HousesADMM[k].HouseX.model.PVC[i]))  # This_PVC #Rewrite
# #                    OPF_PVC.append(value(self.X.xPVC_i[i,k]))                       # This_PVC #Rewrite
# #                    p_agg.append(value(self.X.xHouse_i[i,k]))
# #                    p_house.append(value(self.HousesADMM[k].HouseX.model.xHouse[i]))
# #                    p_agg_m.append(value(self.X.hMinus[i,k]))
# #                    p_house_m.append(value(self.HousesADMM[k].HouseX.model.xMinus[i]))
# #                    p_agg_p.append(value(self.X.hPlus[i,k]))
# #                    p_house_p.append(value(self.HousesADMM[k].HouseX.model.xPlus[i]))
# #                p_total_m.append(value(self.X.xMinus[i]))
# #                p_total_p.append(value(self.X.xPlus[i]))
# #                PVC_Bar.append(value(self.X.bar_PVC[i]))                            # This_PVC #Rewrite
# #                PVCwriter.writerow([t, i] + HousePVC + [" "] + OPF_PVC + [" "] + PVC_Bar) # This_PVC #Rewrite
# #                pwriter.writerow([t, i] + p_house + [" "] + p_house_m + [" "] + p_house_p + [" "] + p_agg + [" "] + p_agg_m + [" "] + p_agg_p + [" "] + p_total_m + [" "] + p_total_p) # This_PVC #Rewrite
# #            PVCwriter.writerow([" "])               # This_PVC #Rewrite
# #            pwriter.writerow([" "])               # This_PVC #Rewrite

            
#             for i in sorted (self.T_set):    
#                 for b in (self.B_set):
#                     try:
#                         self.X.V_Copy[i,b] = math.sqrt(value(self.X.xV_E_ij[i,b])**2 + value(self.X.xV_F_ij[i,b])**2)
#                     except:
#                         self.X.V_Copy[i,b] = 0
#                 for k in self.H_set:
#                      try:
#                          self.X.Q_i_Copy[i,k] = value(self.X.Q_i[i,k])
#                          self.X.xPVC_i_Copy[i,k] = value(self.X.xPVC_i_Copy[i,k])
#                      except:
#                         self.X.Q_i_Copy[i,k] = 0
#                         self.X.xPVC_i_Copy[i,k] = 0

                        
#             if t % 30 == 0: print('  k  |    Cost    | Time | Avg/House |   r_k   |   s_k   |  e_p  |  e_d  | Rho |')
        
# #            print('-----------------\nIteration:', t)
#             # Clearing arrays for residual calculations
#             r_k_vector = [] # r_k is the global primal residual norm, r_k_vector are all primal residual components
#             r_k_rho_vector = []; r_k_Rho_vector = [] # partial primal residual vectors for updating rho and Rho separately
#             s_k_vector = [] # s_k is the global dual residual norm, s_k_vector are all dual residual components
#             s_k_rho_vector = []; s_k_Rho_vector = [] # partial dual residual vectors for updating rho and Rho separately
#             r_k_Qho_vector = []; s_k_Qho_vector = []
#             lambda_vec = []; x_vec = []; z_vec = [];  # Vectors to calculate primal and dual feasibility tolerances
#             lambda_vector = []; p_hat_vec = []; p_vec = []  # Vectors to calculate primal and dual feasibility tolerances
#             Lambda_vector = []; y_hat_vec = []; y_vec = []  # Vectors to calculate primal and dual feasibility tolerances
#             Qambda_vector = []; q_hat_vec = []; q_vec = []  # Vectors to calculate primal and dual feasibility tolerances
#             #store_xHouse, store_PVC = 0, 0
            
#             d_step = []; D_step = []; dual_residual = [];                      
            
            
#             self.X.Ro = self.Ro
#             #self.X.Ro_PVC  = self.Ro/Adjust_Ro     ##This_PVC #OldRR
#             time_x = time.time()
#             self.result_x = solver.solve(self.X) # Solves k-th iteration in X
#             #print('Sucessful solution for X. Cost:', value(self.X.Xsub_PVC), "solution time:", time.time() - time_x)
#             algo_time += time.time() - time_x
#             time_X = time.time() - time_x
# #            print("Sucessful solution for X. Solution time:", time.time() - time_x)
# #            print("Cost:", value(self.X.Xsub))
            
#             # Updates k+1 for Z sub-problem and solves Z
#             time_z = time.time()
#             for k in self.H_set:
#                 self.HousesADMM[k].HouseX.model.Ro = self.Ro;
#                 #self.HousesADMM[k].HouseX.model.Ro_PVC = self.Ro/Adjust_Ro;     #This_PVC #OldRR
#                 self.HousesADMM[k].HouseX.model.Ro_PVC = value(self.X.Ro_PVC)
#                 for i in self.T_set:
#                     self.HousesADMM[k].HouseX.model.xHouse_k[i] = value(self.X.xHouse_i[i,k]) # Updates k+1 for Z sub-problem
#                     # \/ Rewrite below \/
#                     self.HousesADMM[k].HouseX.model.PVC_k[i] = value(self.X.xPVC_i[i,k]) # Updates k+1 for Z sub-problem   #This_PVC #Rewrite
#                     self.HousesADMM[k].HouseX.model.Vpoc[i] = math.sqrt(value(self.X.xV_E_ij[i,k])**2 + value(self.X.xV_F_ij[i,k])**2) # IMPROVE: k IS NOT HOUSEHOLD!
#                     x_vec.append(value(self.X.xHouse_i[i,k]))
#                     x_vec.append(value(self.X.xPVC_i[i,k]))    #This_PVC #Rewrite
#                     x_vec.append(value(self.X.Q_i[i,k]))
#                     p_hat_vec.append(value(self.X.xHouse_i[i,k]))
#                     y_hat_vec.append(value(self.X.xPVC_i[i,k]))
#                     q_hat_vec.append(value(self.X.Q_i[i,k]))
#                     try:
#                         self.HousesADMM[k].HouseX.model.store_xHouse[i] = value(self.HousesADMM[k].HouseX.model.xHouse[i])
#                         self.HousesADMM[k].HouseX.model.store_PVC[i]    = value(self.HousesADMM[k].HouseX.model.PVC[i])
#                         self.HousesADMM[k].HouseX.model.store_Q[i]      = value(self.HousesADMM[k].HouseX.model.Q[i])
# #                        d_step.append(value(self.HousesADMM[k].HouseX.model.xHouse[i])) #OldRR
# #                        d_step.append(value(self.HousesADMM[k].HouseX.model.PVC[i]))   #This_PVC #Rewrite #OldRR
#                     except:
#                         self.HousesADMM[k].HouseX.model.store_xHouse[i] = 0
#                         self.HousesADMM[k].HouseX.model.store_PVC[i]    = 0
#                         self.HousesADMM[k].HouseX.model.store_Q[i]      = 0
# #                        d_step.append(0) #OldRR
# #                        d_step.append(0)   #This_PVC #Rewrite #OldRR
#                 self.HousesADMM[k].HouseX.solve() # Solves k-th iteration in Z
#             algo_time += (time.time() - time_z)/self.Ordenic.loc[int(network), 'Houses']
#             time_H = (time.time() - time_z)/self.Ordenic.loc[int(network), 'Houses']
# #            print('Sucessful solution for houses. Solution time:', time.time() - time_z, 'average/house:', (time.time() - time_z)/self.Ordenic.loc[int(network), 'Houses'])
            
#             # Then update lambda for each house, and renew parameter values for self.X
#             time_L = time.time()            
#             for k in self.H_set:
#                 for i in self.T_set:
#                      self.X.xHouse_k[i,k] = value(self.HousesADMM[k].HouseX.model.xHouse[i])
#                      self.X.xPVC_k[i,k] = value(self.HousesADMM[k].HouseX.model.PVC[i])         #This_PVC
#                      self.X.hMinus_k[i,k] = (value(self.HousesADMM[k].HouseX.model.xMinus[i]))  #This_PVC
#                      self.X.Q_k_Copy[i,k] = value(self.X.Q_k[i,k])
#                      self.X.Q_k[i,k] = (value(self.HousesADMM[k].HouseX.model.Q[i]))
#                      z_vec.append(value(self.HousesADMM[k].HouseX.model.xHouse[i]))
#                      z_vec.append(value(self.HousesADMM[k].HouseX.model.PVC[i]))   #This_PVC #Rewrite
#                      z_vec.append(value(self.HousesADMM[k].HouseX.model.Q[i]))
#                      p_vec.append(value(self.HousesADMM[k].HouseX.model.xHouse[i]))
#                      y_vec.append(value(self.HousesADMM[k].HouseX.model.PVC[i]))
#                      q_vec.append(value(self.HousesADMM[k].HouseX.model.Q[i]))
#                      ### Dual step 
# #                     D_step.append(value(self.HousesADMM[k].HouseX.model.xHouse[i])) #OldRR
# #                     D_step.append(value(self.HousesADMM[k].HouseX.model.PVC[i]))  #This_PVC #Rewrite #OldRR
#                      s_k_rho_vector.append(value(self.X.Ro) * (-1) * (value(self.HousesADMM[k].HouseX.model.xHouse[i]) - value(self.HousesADMM[k].HouseX.model.store_xHouse[i])))
#                      s_k_Rho_vector.append(value(self.X.Ro_PVC) * (-1) * (value(self.HousesADMM[k].HouseX.model.PVC[i]) - value(self.HousesADMM[k].HouseX.model.store_PVC[i])))
#                      s_k_Qho_vector.append(value(self.X.Ro_Q) * (-1) * (value(self.HousesADMM[k].HouseX.model.Q[i]) - value(self.HousesADMM[k].HouseX.model.store_Q[i])))
#                      ### Residual w.r.t. p
#                      residual = value(self.X.xHouse_i[i,k]) - value(self.HousesADMM[k].HouseX.model.xHouse[i])
#                      #print("Residual:", k, i, residual)    
#                      r_k_rho_vector.append(residual)
#                      #r_k_vector.append(residual) #OldRR
#                      self.X.Lambda_xHouse[i,k] = value(self.X.Lambda_xHouse[i,k]) + value(self.X.Ro)*residual
#                      self.HousesADMM[k].HouseX.model.Lambda_xHouse[i] = value(self.HousesADMM[k].HouseX.model.Lambda_xHouse[i]) + value(self.HousesADMM[k].HouseX.model.Ro)*residual
#                      lambda_vec.append(value(self.X.Lambda_xHouse[i,k]))
#                      lambda_vector.append(value(self.X.Lambda_xHouse[i,k]))
#                      ### Residual w.r.t. PVC    #Rewrite
#                      PVC_residual = value(self.X.xPVC_i[i,k]) - value(self.HousesADMM[k].HouseX.model.PVC[i])  #This_PVC  
#                      r_k_Rho_vector.append(PVC_residual)          #This_PVC           
#                      #r_k_vector.append(PVC_residual) #OldRR
#                      self.X.Lambda_PVC[i,k] = value(self.X.Lambda_PVC[i,k]) + value(self.X.Ro_PVC)*PVC_residual    #This_PVC
#                      self.HousesADMM[k].HouseX.model.Lambda_PVC[i] = value(self.HousesADMM[k].HouseX.model.Lambda_PVC[i]) + value(self.HousesADMM[k].HouseX.model.Ro_PVC)*PVC_residual    #This_PVC
#                      lambda_vec.append(value(self.X.Lambda_PVC[i,k]))  #This_PVC
#                      Lambda_vector.append(value(self.X.Lambda_PVC[i,k]))
                     
#                      #r_k_Qho_vector
#                      Q_residual = value(self.X.Q_i[i,k]) - value(self.X.Q_k[i,k])
#                      r_k_Qho_vector.append(Q_residual)
#                      self.X.Lambda_Q[i,k] = value(self.X.Lambda_Q[i,k]) + value(self.X.Ro_Q)*Q_residual
#                      lambda_vec.append(value(self.X.Lambda_Q[i,k]))
#                      Qambda_vector.append(value(self.X.Lambda_Q[i,k]))

# #            print(s_k_rho_vector)
# #            print("Done")
# #            print(s_k_Rho_vector)
# #            print("Done")
# #            print(r_k_rho_vector)
# #            print("Done")
# #            print(r_k_Rho_vector)
# #            print("Done")
            
#             algo_time += time.time() - time_L
# #            print('Updated Lambdas. Step time:', time.time() - time_L)
            
#             time_N = time.time()
#             #for i in range(len(D_step)):                                               #OldRR 
#             #    dual_residual.append(((-1)*value(self.X.Ro))*(D_step[i] - d_step[i]))  #OldRR 
#             #s_k = np.linalg.norm(np.asarray(dual_residual))                            #OldRR 
#             #r_k = np.linalg.norm(np.asarray(r_k_vector))                               #OldRR
#             #s_k = np.linalg.norm(np.asarray([i*self.X.Ro for i in s_k_rho_vector]+[i*self.X.Ro_PVC for i in s_k_Rho_vector]))  
            
            
#             r_k_ro = np.linalg.norm(np.asarray(r_k_rho_vector)) 
#             r_k_Ro = np.linalg.norm(np.asarray(r_k_Rho_vector)) 
#             r_k_Qo = np.linalg.norm(np.asarray(r_k_Qho_vector)) 
#             r_k = np.linalg.norm(np.asarray(r_k_rho_vector + r_k_Rho_vector + r_k_Qho_vector)) 

#             s_k_ro = np.linalg.norm(np.asarray(s_k_rho_vector)) 
#             s_k_Ro = np.linalg.norm(np.asarray(s_k_Rho_vector)) 
#             s_k_Qo = np.linalg.norm(np.asarray(s_k_Qho_vector)) 
#             s_k = np.linalg.norm(np.asarray(s_k_rho_vector + s_k_Rho_vector + s_k_Qho_vector))         
            
#             e_prim = e_abs*np.sqrt(3*len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*max( np.linalg.norm(np.asarray(x_vec)), np.linalg.norm(np.asarray(z_vec)) )
#             e_dual = e_abs*np.sqrt(3*len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*np.linalg.norm(np.asarray(lambda_vec)) 
            
#             e_prim_ro = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*max( np.linalg.norm(np.asarray(p_hat_vec)), np.linalg.norm(np.asarray(p_vec)) )
#             e_dual_ro = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*np.linalg.norm(np.asarray(lambda_vector)) 
#             e_prim_Ro = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*max( np.linalg.norm(np.asarray(y_hat_vec)), np.linalg.norm(np.asarray(y_vec)) )
#             e_dual_Ro = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*np.linalg.norm(np.asarray(Lambda_vector)) 
#             e_prim_Qo = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*max( np.linalg.norm(np.asarray(q_hat_vec)), np.linalg.norm(np.asarray(q_vec)) )
#             e_dual_Qo = e_abs*np.sqrt(len(self.T_set)*self.Ordenic.loc[int(network), 'Houses']) + e_rel*np.linalg.norm(np.asarray(Qambda_vector)) 

# #            print("Residuals for:  Power      PVC      VVC      Global")
# #            print("   Primal      ", round(r_k_ro,4), round(r_k_Ro,4), round(r_k_Qo,4), round(r_k,4))
# #            print("   Dual        ", round(s_k_ro,4), round(s_k_Ro,4), round(s_k_Qo,4), round(s_k,4))
# #            print("Proportions    ", round(r_k_ro/s_k_ro,4), round(r_k_Ro/s_k_Ro,4), round(r_k_Qo/s_k_Qo,4), round(r_k/s_k,4))
# #            print("Inverse        ", round(s_k_ro/r_k_ro,4), round(s_k_Ro/r_k_Ro,4), round(s_k_Qo/r_k_Qo,4), round(s_k/r_k,4))            
# #
# #            print("\nTolerances for:  Power      PVC      VVC      Global")
# #            print("e Primal        ", round(e_prim_ro,4), round(e_prim_Ro,4), round(e_prim_Qo,4), round(e_prim,4))
# #            print("e Dual          ", round(e_dual_ro,4), round(e_dual_Ro,4), round(e_dual_Qo,4), round(e_dual,4))
# #            print("Proportions     ", round(e_prim_ro/e_dual_ro,4), round(e_prim_Ro/e_dual_Ro,4), round(e_prim_Qo/e_dual_Qo,4), round(e_prim/e_dual,4))
# #            print("Inverse         ", round(e_dual_ro/e_prim_ro,4), round(e_dual_Ro/e_prim_Ro,4), round(e_dual_Qo/e_prim_Qo,4), round(e_dual/e_prim,4))
#             ### INCLUDED 2X HOUSES BECAUSE OF PV DOUBLING THE SIZE OF COUPLING CONSTRAINTS

#             ### ADAPTIVE PENALTY: Residual Balancing ###
#             if t > 3:
#                 small_tol = 1.05 #1.5 # 5% up or down of mu values
#                 eta_up = 1.15 #1.3 #1.8 # 1.35 # 1.15
#                 eta_down = 0.9 #0.8 #0.6 # 0.75 # 0.9
# #                mu_up = small_tol * e_prim/e_dual # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.
# #                mu_down = small_tol * e_dual/e_prim
                
# #                
#                 # mu_up = (1/2.7) * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.
#                 # mu_down = 2.7 * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.
#                 # mu_up = (1/0.85) * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.   # Works excellent for flat Network B
#                 # mu_down = 0.85 * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.     # Works excellent for flat Network B
#                 # mu_up = (1/1.62) * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.   # Works for proportional Network B
#                 # mu_down = 1.62 * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.     # Works for proportional Network B
#                 mu_up = (1/1.15) * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.
#                 mu_down = 1.15 * small_tol # TRY WITH FIXED 2.7 IF IT WORKS WEIRD WITH DYNAMIC SETTING.
# #                
#                 if r_k_ro > (s_k_ro * mu_up) :
#                     self.Ro = self.Ro * eta_up
#                 elif s_k_ro > (r_k_ro * mu_down) :
#                     self.Ro = self.Ro * eta_down
#                 else:
#                     None # self.Ro remains unaltered
                    
#                 if r_k_Ro > (s_k_Ro * mu_up) :
#                     self.X.Ro_PVC = value(self.X.Ro_PVC) * eta_up
#                 elif s_k_Ro > (r_k_Ro * mu_down) :
#                     self.X.Ro_PVC = value(self.X.Ro_PVC) * eta_down
#                 else:
#                     None # self.Ro remains unaltered
                    
#                 if r_k_Qo > (s_k_Qo * mu_up) :
#                     self.X.Ro_Q = value(self.X.Ro_Q) * eta_up
#                 elif s_k_Qo > (r_k_Qo * mu_down) :
#                     self.X.Ro_Q = value(self.X.Ro_Q) * eta_down
#                 else:
#                     None # self.Ro remains unaltered
                
#                 med_tol = 1.2
#                 Eta_up = 1.15 #1.3 #1.8 # 1.35 # 1.05
#                 Eta_down = 0.9 #0.8 #0.6 # 0.75 # 0.9
#                 mu_up_p = med_tol * e_prim_ro/e_dual_ro
#                 mu_down_p = med_tol * e_dual_ro/e_prim_ro
#                 mu_up_y = med_tol * e_prim_Ro/e_dual_Ro
#                 mu_down_y = med_tol * e_dual_Ro/e_prim_Ro
#                 mu_up_q = med_tol * e_prim_Qo/e_dual_Qo
#                 mu_down_q = med_tol * e_dual_Qo/e_prim_Qo
                
#                 # if r_k_ro > (s_k_ro * mu_up_p) :
#                 #     self.Ro = self.Ro * Eta_up
#                 # elif s_k_ro > (r_k_ro * mu_down_p) :
#                 #     self.Ro = self.Ro * Eta_down
#                 # else:
#                 #     None # self.Ro remains unaltered
                    
#                 # if r_k_Ro > (s_k_Ro * mu_up_y) :
#                 #     self.X.Ro_PVC = value(self.X.Ro_PVC) * Eta_up
#                 # elif s_k_Ro > (r_k_Ro * mu_down_y) :
#                 #     self.X.Ro_PVC = value(self.X.Ro_PVC) * Eta_down
#                 # else:
#                 #     None # self.X.Ro_PVC remains unaltered
                    
#                 # if r_k_Qo > (s_k_Qo * mu_up_q) :
#                 #     self.X.Ro_Q = value(self.X.Ro_Q) * Eta_up
#                 # elif s_k_Qo > (r_k_Qo * mu_down_q) :
#                 #     self.X.Ro_Q = value(self.X.Ro_Q) * Eta_down
#                 # else:
#                 #     None # self.X.Ro_PVC remains unaltered
                    
#             if value(self.X.Ro_PVC) > 25:
#                 self.X.Ro_PVC = 25
#             elif value(self.X.Ro_PVC) < 0.0005:
#                 self.X.Ro_PVC = 0.0005
#                  # OldRR: ####################################################################################  #OldRR 
# #                if r_k > (s_k * mu_up) :                
# #                #if r_k > s_k * 10:
# #                    self.Ro = self.Ro*eta_up
# #                elif s_k > (r_k * mu_down) :
# #                #elif s_k > r_k * 10 :
# #                    self.Ro = self.Ro*eta_down
# #                else:
# #                    None # self.Ro remains unaltered
#             if self.Ro > 25:
#                 self.Ro = 25
#             elif self.Ro < 0.0005:
#                 self.Ro = 0.0005
#             ### ADAPTIVE PENALTY: Residual Balancing ###            
# #            
# #            if t > 21:
# #                self.Ro = 1
            
#             algo_time += time.time() - time_N
# #            print("Primal residual:", r_k, "and dual:", s_k, ". Step time:", time.time() - time_N)


# #            print('  ', t, ' | ', round(value(self.X.Xsub),3), ' | ', round(time_X,2), ' | ', round(time_H,2), ' | ', round(r_k,4), ' | ', round(s_k,4), ' | ', round(e_prim,5), ' | ', round(e_dual,5), ' | ', round(self.Ro,3))
#             # This_PVC #Rewrite
#             print('  ', t, ' | ', round(value(self.X.Xsub_PVC),3), ' | ', round(time_X,2), ' | ', round(time_H,2), ' | ', round(r_k,4), ' | ', round(s_k,4), ' | ', round(e_prim,5), ' | ', round(e_dual,5), ' | ', round(self.Ro,3), ' | ', round(value(self.X.Ro_PVC),3), ' | ', round(value(self.X.Ro_Q),3))

#             # If very detailed results (TMI):
#             Cut_at_each_iter = [] #Prosumers PV curtailment
#             PVC = [] #Prosumers PV curtailment variable
#             xPVC = [] #Prosumers PV curtailment @ aggregator
#             #PVC_Bar = []
#             for k in sorted (self.H_set):
#                 DailyCut  = 0
#                 DailyPVC  = 0
#                 DailyxPVC = 0
#                 PVC_Bar   = []
#                 for i in sorted (self.T_set):    
#                     DailyCut  += value(self.HousesADMM[k].HouseX.model.genP[i]) - value(self.HousesADMM[k].HouseX.model.xPV[i])
#                     DailyPVC  += value(self.HousesADMM[k].HouseX.model.PVC[i])
#                     DailyxPVC += value(self.X.xPVC_i[i,k]) #Rewrite
#                     PVC_Bar.append(value(self.X.bar_PVC[i]))
#                 Cut_at_each_iter.append(DailyCut)
#                 PVC.append(DailyPVC)
#                 xPVC.append(DailyxPVC)
                
# #            writer.writerow([t, value(self.X.Xsub), time_X, time_H, r_k, s_k, e_prim, e_dual, self.Ro] + Cut_at_each_iter + PVC + xPVC + PVC_Bar)
#             # This_PVC #Rewrite
#             writer.writerow([t, value(self.X.Xsub_PVC), time_X, time_H, r_k, s_k, e_prim, e_dual, self.Ro, value(self.X.Ro_PVC)] + Cut_at_each_iter + PVC + xPVC + PVC_Bar)
            

#             # NOT TMI:
# #            writer.writerow([t, value(self.X.Xsub), time_X, time_H, r_k, s_k, e_prim, e_dual, self.Ro])
            
#             # Registers values
#             X_V_E.append(round(value(self.X.xV_E_ij[23.5, (self.Ordenic.loc[int(network), 'Buses'] - 1)]),2))
#             X_V_F.append(round(value(self.X.xV_F_ij[23.5, (self.Ordenic.loc[int(network), 'Buses'] - 1)]),2))
#             g_register.append(r_k); d_register.append(s_k); ep_register.append(e_prim); ed_register.append(e_dual); timeX_register.append(time_X); timeH_register.append(time_H)

#             t = t + 1
            
#             ### DEBUGGING ###
            
# #            print("Energy consumption for houses:")
# #            for i in sorted (self.T_set):
# #                print(sum((value(self.X.xHouse_k[i,k]) for h in self.H_set) ))
# #                #print(value(self.X.xHouse_k[i,k]), end=" ")
# #            print("xGrid:")
# #            for i in sorted (self.T_set):
# #                print(value(self.X.xGrid[i]))
# #            print("Voltages:")
# #            print("-------------------------------------\nHigh price:")
# #            for i in self.X.B:
# #                print(i, (round(value(self.X.xV_E_ij[15.5,i]),2)), '+ j', (round(value(self.X.xV_F_ij[15.5,i]),2)))
# #            print("-------------------------------------\nLow price:")
# #            for i in self.X.B:
# #                print(i, (round(value(self.X.xV_E_ij[23.5,i]),2)), '+ j', (round(value(self.X.xV_F_ij[23.5,i]),2)))
            
            
#             ### DEBUGGING ###
            
            
            
            
#             #if t > 3500:
# #            if t > 21:
# #                print("-------------------------------p hat------------------------------------")
# #                
# #                print("-------------------------------p hat------------------------------------")
# #            if t > 100:
# #                print("Did not converge within 100 iterations! Exiting this routine.")
# #                break
#             if t > 3500:
#                 print("Did not converge within 3500 iterations! Exiting this routine.")
#                 break
# #            if value(self.X.Xsub) > 5000:
# #                print("Diverging!!! Exiting this routine.")
# #                break
                
# #            #if r_k < Ex_acc and s_k < Ex_acc and pp == 0:
# #            if r_k < Ex_acc and pp == 0:
# #                print("xGrid:")
# #                for i in sorted (self.T_set):
# #                    print(value(self.X.xGrid[i]))
# #                print('---------------------------------\n Acceptable solutions achieved. \n Runtime: ',
# #                      time.time() - time_start, ' s. Algorithm time:', algo_time, '\n',
# #                      X_V_E, '\n',X_V_F, '\n', ' \n')
# #                print('Total number of iterations:', t-1, '\nr_k:', r_k,'| s_k:', s_k,'\nFinal cost:', value(self.X.Xsub))
# #                #print("Total households cost when obeying aggregator problem:", sum (value(self.HousesADMM[k].HouseX.model.cost)for k in self.H_set))
# #                print("Total network cost:", sum(( value(self.X.c2[i])*(value(self.X.xPlus[i])**2) ) for i in self.X.T))
# #                print("Total houses costs:", sum((sum((value(self.X.ToU[i])*value(self.X.hPlus[i,k])) for k in self.X.H) ) for i in self.X.T))
# #                print("Total houses PV:", sum((sum(((-0.10)*value(self.X.hMinus[i,k])) for k in self.X.H) ) for i in self.X.T))
# #                pp = 1
# #                print('  k  |    Cost    | Time | Avg/House |   r_k   |   s_k   |')
# #                print('*********************************************************')
                
#         print('*********************************************************\n Final solutions achieved. \n Runtime: ',
#                       time.time() - time_start, ' s. Algorithm time:', algo_time, '\n')#,
#                       #X_V_E, '\n',X_V_F, '\n', ' \n')#Saving results of decreasing g...')
#         #np.savetxt("g_all_iterations", np.array(g_register))
#         #print('Total number of iterations:', t-1, ', r_k:', r_k, '\nFinal cost:', value(self.X.Xsub))
#         print('End of ADMM optimization.') 
        
        writer.writerow(['AlgoTime', 'NetworkCost', 'HousesCost', 'HousesPV', 'Total Cost'])
        writer.writerow([algo_time, sum(( value(self.X.c2[i])*(value(self.X.xPlus[i])**2) ) for i in self.X.T
                        ), sum((sum((value(self.X.ToU[i])*value(self.X.hPlus[i,k])) for k in self.X.H) ) for i in self.X.T
                          ), sum((sum(((-0.10)*value(self.X.hMinus[i,k])) for k in self.X.H) ) for i in self.X.T
                            ), sum(( value(self.X.c2[i])*(value(self.X.xPlus[i])**2) ) for i in self.X.T 
                        ) + sum((sum((value(self.X.ToU[i])*value(self.X.hPlus[i,k])) for k in self.X.H) ) for i in self.X.T
                          ) + sum((sum(((-0.10)*value(self.X.hMinus[i,k])) for k in self.X.H) ) for i in self.X.T)])

### RESER: CHANGE THIS BACK: 0.061 TO 0.10

#        writer.writerow(['hat{P}_House','P_House', 'P_Bat', 'SoC'])
#        for k in sorted (self.H_set):
#            for i in sorted (self.T_set):
#                writer.writerow([value(self.X.xHouse_i[i,k]), value(self.HousesADMM[k].HouseX.model.xHouse[i]), value(self.HousesADMM[k].HouseX.model.xBat[i]), value(self.HousesADMM[k].HouseX.model.bSoC[i])])

#        writer.writerow(['P_Grid', 'Q_Grid'])
#        for i in sorted (self.T_set):
#            writer.writerow([value(self.X.xGrid[i]), value(self.X.xQ[i])])
                
#        writer.writerow(['E', 'F', 'V'])
#        #for b in sorted (self.X.B):
#        for b in sorted (self.B_set):
#            for i in sorted (self.T_set):
#                writer.writerow([value(self.X.xV_E_ij[i,b]), value(self.X.xV_F_ij[i,b]), math.sqrt(
#                        value(self.X.xV_E_ij[i,b])**2 + value(self.X.xV_F_ij[i,b])**2)])
                
#        writer.writerow(['P_flow', 'Q_flow'])
#        for b in sorted (self.B_set):
#            for k in sorted (self.Neigh[b]):
#                for i in sorted (self.T_set):
#                    writer.writerow([value(self.X.Pij[i,(b,k)]), value(self.X.Qij[i,(b,k)])])
                
                
        # New Writing Format
        writer.writerow(['Prosumer net active power profiles'])
        for i in sorted (self.T_set):    
            Store_results = []
            for k in sorted (self.H_set):
                Store_results.append(value(self.X.xHouse[i,k]))
            writer.writerow(Store_results)
        
        writer.writerow(['Prosumer reactive power profiles'])
        for i in sorted (self.T_set):    
            Store_results = []
            for k in sorted (self.H_set):
                Store_results.append(value(self.X.hQ[i,k]))
            writer.writerow(Store_results)
        
        
#        writer.writerow(['Consumer net power profiles'])
#        for i in sorted (self.T_set):    
#            Store_results = []
#            for k in sorted (self.D_set):
#                Store_results.append(value(self.X.demand[i,k]))
#            writer.writerow(Store_results)
        ### Change for additional DEMAND             
            
            
        writer.writerow(['Voltage profiles for prosumers'])
        Store_bus = []
        Store_cons = []
        for b in sorted (self.B_set):
            if len(self.Aggre[b]) == 1:
                Store_bus.append(b)
                Store_cons.append(self.Aggre[b])
        writer.writerow(Store_cons)
        for i in sorted (self.T_set):    
            Store_results = []
            for b in (Store_bus):
                Store_results.append( math.sqrt(value(self.X.xV_E_ij[i,b])**2 + value(self.X.xV_F_ij[i,b])**2) )
            writer.writerow(Store_results)
        
        
        # writer.writerow(['Voltage profiles at prosumers'])
        # for i in sorted (self.T_set):
        #     Store_results = []
        #     for k in sorted (self.H_set):
        #         Store_results.append( value(self.HousesADMM[k].HouseX.model.Vpoc[i]) )
        #     writer.writerow(Store_results)
        
#        writer.writerow(['Voltage profiles for consumers'])
#        Store_bus = []
#        Store_cons = []
#        #for p in sorted (self.X.B):
#        for p in range(self.Ordenic.loc[int(network), 'Buses']):
##            print(p, self.Demns[p], len(self.Demns[p]))
#            try:
#                if len(self.Demns[p]) == 1:
#                    Store_bus.append(p)
#                    Store_cons.append(self.Demns[p])
#            except:
#                None
#        writer.writerow(Store_cons)
#        for i in sorted (self.T_set):    
#            Store_results = []
#            for p in (Store_bus):
#                Store_results.append( math.sqrt(value(self.X.xV_E_ij[i,p])**2 + value(self.X.xV_F_ij[i,p])**2) )
#            writer.writerow(Store_results)
        ### Change for additional DEMAND             
            
        writer.writerow(['P_Grid', 'Q_Grid'])
        for i in sorted (self.T_set):
            writer.writerow([value(self.X.xGrid[i]), value(self.X.xQ[i])])
            
            
#        writer.writerow(['Prosumers PV curtailment'])
#        for i in sorted (self.T_set):    
#            Store_results = []
#            for k in sorted (self.H_set):
#                Store_results.append(value(self.HousesADMM[k].HouseX.model.genP[i]) - value(self.HousesADMM[k].HouseX.model.xPV[i]))
#            writer.writerow(Store_results)

        y_avg_df = []; y_max_df = 0
        writer.writerow(['Prosumer PVC'])
        for i in sorted (self.T_set):    
            Store_results = []
            for k in sorted (self.H_set):
                Store_results.append(value(self.X.xPVC[i,k]))
            writer.writerow(Store_results)
            
            
        # Abs_r =  [abs(ele) for ele in r_k_rho_vector] ; Abs_R =  [abs(ele) for ele in r_k_Rho_vector]; Abs_Q =  [abs(ele) for ele in r_k_Qho_vector]
        # def Average(lst):
        #     return sum(lst) / len(lst)
        # #writer.writerow(['p_maxdiff y_maxdiff avg_p avg_y'])
        # #writer.writerow([max(Abs_r), max(Abs_R), Average(Abs_r), Average(Abs_R)])
        # writer.writerow(['Max_P_diff Max_Y_diff Max_Q_diff Avg_P Avg_Y Avg_Q'])
        # writer.writerow([round(1000*max(Abs_r),4), round(1000*max(Abs_R),4), round(1000*max(Abs_Q),4), round(1000*Average(Abs_r),4), round(1000*Average(Abs_R),4), round(1000*Average(Abs_Q),4)])
        
#        for k in sorted (self.H_set):
#            print("Energy consumption for house number:", k)
#            for i in sorted (self.T_set):
#                print(value(self.X.xHouse_k[i,k]))
#                #print(value(self.X.xHouse_k[i,k]), end=" ")
#        print("xGrid:")
#        for i in sorted (self.T_set):
#            print(value(self.X.xGrid[i]))
#        print("Voltages:")
#        print("-------------------------------------\nHigh price:")
#        for i in self.X.B:
#            print(i, (round(value(self.X.xV_E_ij[15.5,i]),2)), '+ j', (round(value(self.X.xV_F_ij[15.5,i]),2)))
#        print("-------------------------------------\nLow price:")
#        for i in self.X.B:
#            print(i, (round(value(self.X.xV_E_ij[23.5,i]),2)), '+ j', (round(value(self.X.xV_F_ij[23.5,i]),2)))
        #print("Total households cost when obeying aggregator problem:", sum (value(self.HousesADMM[k].HouseX.model.cost)for k in self.H_set))
#        print("Total network cost:", sum(( value(self.X.c2[i])*(value(self.X.xPlus[i])**2) ) for i in self.X.T))
#        print("Total houses costs:", sum((sum((value(self.X.ToU[i])*value(self.X.hPlus[i,k])) for k in self.X.H) ) for i in self.X.T))
#        print("Total houses PV:", sum((sum(((-0.10)*value(self.X.hMinus[i,k])) for k in self.X.H) ) for i in self.X.T))
        
        # Retrieve original cost for comparison with centralized solution
        #print('Optimization successfully performed. \nCost: ', self.model.cost(), ', Solver time = ', time.time() - time_start, ' s.')
        
        Ofile.close()
        
        # Plotting #
        hist_V = []
        for i in sorted (self.T_set):
            for b in sorted (self.B_set):
                if b != 0:
                    hist_V.append(math.sqrt(value(self.X.xV_E_ij[i,b])**2 + value(self.X.xV_F_ij[i,b])**2 ) / 230)
        num_bins = 2*math.ceil(100*(max(hist_V) - min(hist_V)))
        print(num_bins, min(hist_V), max(hist_V))


        Y_ax_pminus = []; Y_ax_y = []; Y_ax_prop_py = []
        for k in sorted (self.H_set):
            house_y, house_pminus = 0, 0
            for i in sorted (self.T_set):
                house_pminus += value(self.X.hMinus[i,k])
                house_y += value(self.X.xPVC[i,k])
            Y_ax_pminus.append(house_pminus)
            Y_ax_y.append((-1)*house_y)
            Y_ax_prop_py.append(house_y/(house_y+house_pminus))
        
        
        scatter_volt = {}
        scatter_volt_vpp = {}
        scatter_q = {}
        for k in sorted (self.H_set):
            scatter_volt[k] = []
            scatter_volt_vpp[k] = []
            scatter_q[k] = []
            for i in sorted (self.T_set):
                scatter_volt[k].append(math.sqrt(value(self.X.xV_E_ij[i,k])**2 + value(self.X.xV_F_ij[i,k])**2 ))
                scatter_volt_vpp[k].append(value(self.X.V_pcc[i,k]))
                scatter_q[k].append(value(self.X.hQ[i,k]))
                
        
        
        Latency = 0.5
        X_ax_time = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22, 22.5, 23, 23.5]
        
        X_ax_pros = []
        for i in range (int(self.Ordenic.loc[network, 'Houses'])): X_ax_pros.append(i+1)
        
        X_ax_iter = []; cnt = 0
        for i in g_register:
            cnt = cnt + 1
            X_ax_iter.append(cnt)
        
        
        #Y_ax_FiT = [0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]
        Y_ax_feeder, Y_ax_ToU, Y_ax_Houses, Y_ax_Volt = [], [], [], []
        LoadData = {}
        
#        for i in sorted (self.T_set):
#            Y_ax_ToU.append(value(self.X.ToU[i]))
#            Y_ax_feeder.append(value(self.X.xGrid[i]))
#            this_sum = 0
#            for k in sorted(self.H_set):
#                this_sum = this_sum + value(self.X.xHouse_i[i,k])
#            Y_ax_Houses.append(this_sum)
#            Y_ax_Volt.append(value(self.X.xV_E_ij[i,25]))
            
#        for k in sorted(self.H_set):
#            Inner_Prosumer_Power = []
#            for i in sorted (self.T_set):
#                Inner_Prosumer_Power.append(value(self.X.xHouse_i[i,k]))
#            LoadData[str(k)] = Inner_Prosumer_Power
            
#        X_ax_str = [] 
#        for i in sorted (self.T_set):
#            X_ax_str.append(str(i))
            
#        #print(X_ax_str); print(LoadData)
#        Plot_df = pd.DataFrame(index = X_ax_str, data = LoadData) 
        
        
        #for i in sorted (self.T_set):    
        #    Store_results = []
        #    for k in sorted (self.H_set):
        #        Store_results.append(value(self.X.xHouse_i[i,k]))
        #    writer.writerow(Store_results)            

        # Y axis of primal/dual residuals: #
        # g_register # d_register # ep_register # ed_register#     
        
        
        font = FontProperties(); font.set_family('serif'); font.set_name('Times New Roman'); font.set_size('14')
        
        # Residuals and tolerances
#         plt.figure(1)
#         plt.rcParams["mathtext.fontset"] = "cm" # This turns \varepsilon into \epsilon for plotting labels
#         plt.plot(X_ax_iter, g_register, color='black', label=r'$ \| r_{k} \| $')
#         plt.plot(X_ax_iter, d_register, color='blue', label=r'$ \| s_{k} \| $')
#         plt.plot(X_ax_iter, ep_register, color='black', ls=':')#, label=r'$\epsilon^{prim}$')
#         plt.plot(X_ax_iter, ed_register, color='blue', ls=':')#, label=r'$\epsilon^{dual}$')
#         #plt.setp(ax5.get_xticklabels(), visible=True)
#         #plt.title('Evolution of residuals in ADMM', fontsize='15', fontproperties=font)
#         plt.ylabel('Residuals', fontsize='10', fontproperties=font)
#         plt.xlabel('Iterations  ' + r'$k$', fontsize='10')
#         plt.grid(True)
# #        plt.legend(loc='upper right')
#         plt.yscale('log')
#         plt.xlim(1, len(X_ax_iter))
#         plt.margins(x=0)
#         plt.show()
        
        
        plt.figure(2)
        #plt.title('Histogram of voltage levels across prosumers', fontsize='15', fontproperties=font)
        n, bins, patches = plt.hist(hist_V, num_bins, facecolor = 'white', edgecolor = 'black') #, alpha = 0.75)
        plt.ylabel('Occurrences', fontsize='10', fontproperties=font)
        plt.margins(x=0)
        plt.xlabel('Voltage [p.u.]', fontsize='10')
        plt.xlim(0.95, 1.25)
        plt.show()
        
        plt.figure(3)
        plt.bar(X_ax_pros, Y_ax_pminus, width = 1, color = 'black', alpha = 0.75, edgecolor='black', label='Exported ' + r'$(p_{h}^{-})$')
        plt.bar(X_ax_pros, Y_ax_y, width = 1, color = 'red', alpha = 0.75, edgecolor='black', label='Curtailed ' + r'$(y_{h})$')
        plt.legend(loc='upper right')
        plt.margins(x=0)
        plt.xlabel('Prosumers\' index', fontsize='10')
        plt.ylabel('Energy over ' +r'$\mathcal{T}$'+ ' [kWh]', fontsize='10')
        plt.show()
        
        fig = plt.figure(4)
        ax1 = fig.add_subplot(111)
        ax1.scatter(scatter_volt[1], scatter_q[1], s=10, c='b', marker="s", label='h1')
        ax1.scatter(scatter_volt[2], scatter_q[2], s=10, c='k', marker="s", label='h2')
        ax1.scatter(scatter_volt[3], scatter_q[3], s=10, c='y', marker="s", label='h3')
        ax1.scatter(scatter_volt[4], scatter_q[4], s=10, c='c', marker="s", label='h4')
        ax1.scatter(scatter_volt[5], scatter_q[5], s=10, c='r', marker="o", label='h5')
        plt.legend(loc='upper left');
        plt.ylabel(r'$q_{h}$', fontsize='10')
        plt.xlabel(r'$v_{h}$', fontsize='10')
        plt.margins(x=0)
        plt.show()
        
        
        fig = plt.figure(5)
        ax1 = fig.add_subplot(111)
        ax1.scatter(scatter_volt_vpp[1], scatter_q[1], s=10, c='b', marker="s", label='h1')
        ax1.scatter(scatter_volt_vpp[2], scatter_q[2], s=10, c='k', marker="s", label='h2')
        ax1.scatter(scatter_volt_vpp[3], scatter_q[3], s=10, c='y', marker="s", label='h3')
        ax1.scatter(scatter_volt_vpp[4], scatter_q[4], s=10, c='c', marker="s", label='h4')
        ax1.scatter(scatter_volt_vpp[5], scatter_q[5], s=10, c='r', marker="o", label='h5')
        plt.legend(loc='upper left');
        plt.ylabel(r'$q_{h}$', fontsize='10')
        plt.xlabel(r'$v_{h}$', fontsize='10')
        plt.margins(x=0)
        plt.show()
        
        scatter_volt = {}
        scatter_volt_vpp = {}
        scatter_q = {}
        
        # plt.bar(X_ax_pros, Y_ax_prop_py, width = 1, color = 'red', alpha = 0.75, edgecolor='black')
        # plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        # plt.ylabel(r'$y_{h}/(p_{h}^{-}+y_{h})$', fontsize='10')
        # plt.xlabel('Prosumers\' index', fontsize='10')
        # plt.margins(x=0)
        # plt.show()
        
if __name__ == '__main__':
    
        #Criteria_abs = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001, 0.000005, 0.000001]#, 0.0000005, 0.0000001]    
        #Criteria_rel = [1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001]#, 0.000005, 0.000001]
        
#        Set_Rho_41 = [1.7, 1.75, 1.8, 1.85, 1.9, 1.95]
#        Set_Rho_42 = [1.7, 1.75, 1.8, 1.85, 1.9, 1.95]
#        
#        Set_Rho_41 = [1, 1.05, 1.1, 1.15, 1.2, 1.65]
#        Set_Rho_42 = [1, 1.05, 1.1, 1.15, 1.2, 1.65]
#        
#        Set_Rho_41 = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
#        Set_Rho_42 = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
#        
#        Set_Rho_41 = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
#        Set_Rho_42 = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
#        
#        Set_Rho_41 = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
#        Set_Rho_42 = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
        
        
        
        #Criteria_abs = [0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001, 0.000005, 0.000001]#, 0.0000005, 0.0000001]    
        #Criteria_rel = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001]#, 0.000005, 0.000001]

#        Criteria_abs = [0.0000005]    
#        Criteria_rel = [0.000005]
#        #Set_Rho_41 = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
#        #Set_Rho_42 = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
#        
#        #Set_Rho_41 = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
#        #Set_Rho_42 = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
#        
#        Set_Rho_41 = [0.2]
#        Set_Rho_42 = [0.15]
#        
#        Ex_network = [41, 42]
#        Ex_price = [5, 3]
        
        Time_start = time.time()
        # Allow non-interactive execution: accept network and price via command-line args
        if len(sys.argv) >= 3:
            Ex_network = sys.argv[1]
            Ex_price = sys.argv[2]
        else:
            Ex_network = input("Please enter which network will be used, or 0 for the list of networks:\n")
        while Ex_network == "0":
            print("\n Number | Network | Buses | Houses: \n---------------------\n 1  |  Network 1  |  5  |  4  \n" + 
                  " 2  |  Network 2  |  15 |  21 \n 3  |  Network 3  | 541 | 100 \n 31 | Network 3_1 | 100 |  40 " + 
                  "\n 32 | Network 3_2 | 200 |  40 \n 33 | Network 3_3 | 140 |  70 \n 34 | Network 3_4 | 350 |  70 " + 
                  "\n---------------------\n")
            Ex_network = input("Please enter which network will be used:\n")
            
        if Ex_network == "41" or Ex_network == "42" or Ex_network == "43" or Ex_network == "44" or Ex_network == "46" or Ex_network == "47":
            print("Adjust: request user to also input demand/PV profile!")
            
        if 'Ex_price' not in locals():
            Ex_price = input("Please enter which prices will be used, or 0 for the list of prices:\n")
            while Ex_price == "0":
                print("\n All prices in $/kWh. \n Number | Network: Quadratic & Linear | Houses: TOU & FIT\n---------------------\n" + 
                      " 1  |  0.0001   &  0  |  0.12, 0.22, 0.52 & 0.10  \n" + 
                      " 2  |  0.00002  &  0  |  0.12, 0.22, 0.52 & 0.10  \n" + 
                      " 8  |  0.004    &  0  |  0.12, 0.22, 0.52 & 0.10  \n" + 
                      "\n---------------------\n")
                Ex_price = input("Please enter which network will be used:\n")
        
        solveprob = SubProblem(Ex_network, Ex_price, 1)
        
        #time.sleep(24000)
        
        # solveprob.solve(Ex_network, Ex_price, 0.0036, 0.036) #Rewrite - 0.0001 and 0.001
        solveprob.solve(Ex_network, Ex_price, 0.00075, 0.0075) #Rewrite - 0.0001 and 0.001
        # solveprob.solve(Ex_network, Ex_price, 0.0001, 0.001) #Rewrite - 0.0001 and 0.001
#        solveprob.solve(Ex_network, Ex_price, 0.0001, 1)
       
        
        
        #for net_ix, net_it in enumerate(Ex_network):
#        for crit_ix, crit_it in enumerate(Criteria_abs):
#            for r_ix, r_it in enumerate(Set_Rho_41):
#                print("Network",Ex_network[net_ix],"now using Rho =", Set_Rho_41[r_ix],"and e_[primal,dual]= [", Criteria_abs[crit_ix], ",", Criteria_rel[crit_ix],"].")
#                solveprob = SubProblem(Ex_network[net_ix], Ex_price[net_ix], Set_Rho_41[r_ix])    
#                solveprob.solve(Ex_network[net_ix], Ex_price[net_ix], Criteria_abs[crit_ix], Criteria_rel[crit_ix])
#                

#        for crit_ix, crit_it in enumerate(Criteria_abs):
#            for r_ix, r_it in enumerate(Set_Rho_42):
#                print("Network",Ex_network[1],"now using Rho =", Set_Rho_42[r_ix],"and e_[primal,dual]= [", Criteria_abs[crit_ix], ",", Criteria_rel[crit_ix],"].")
#                solveprob = SubProblem(Ex_network[1], Ex_price[1], Set_Rho_42[r_ix])    
#                solveprob.solve(Ex_network[1], Ex_price[1], Criteria_abs[crit_ix], Criteria_rel[crit_ix])
#                print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - ")

#        for crit_ix, crit_it in enumerate(Criteria_abs):
#            for r_ix, r_it in enumerate(Set_Rho_41):
#                print("Network",Ex_network[0],"now using Rho =", Set_Rho_41[r_ix],"and e_[primal,dual]= [", Criteria_abs[crit_ix], ",", Criteria_rel[crit_ix],"].")
#                solveprob = SubProblem(Ex_network[0], Ex_price[0], Set_Rho_41[r_ix])    
#                solveprob.solve(Ex_network[0], Ex_price[0], Criteria_abs[crit_ix], Criteria_rel[crit_ix])
#                print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - ")


        print('---------------------------------')
        print('Total run time: ' , time.time() - Time_start, ' s.')