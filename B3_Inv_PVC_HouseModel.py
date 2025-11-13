#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  9 12:27:54 2019

@author: daniel
"""
import pyomo
import pyomo.opt
import time
import os
from pyomo.environ import *
import pandas as pd

""" Implementing the HouseholdModel class, which is called upon directly by an aggregator (if they are in the same computer) or within this very same code (for an actual distributed implementation). """
class HouseholdModel():                                                     
    def __init__(self,consumerfile,pricefile,Rho,Bat):                      # Input: prosumer file with ENERGY demand (for power see lines 50-70) and generation; price file with time-of-use and Feed-in-tariff 
        # Ensure Results directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.results_dir = os.path.join(script_dir, 'Results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.consumer_data = pd.read_csv(consumerfile)                      # Reading CSV file of prosumer data with Pandas. Transforms into a dataframe.
        self.price_data = pd.read_csv(pricefile)                            # Reading CSV file of price data with Pandas. Transforms into a dataframe.
        self.consumer_data.columns = self.consumer_data.columns.str.strip() # Removes spaces from dataframe headers.
        self.price_data.columns = self.price_data.columns.str.strip()       # Removes spaces from dataframe headers.
        self.price_data.set_index('T',inplace=True)                         # Defining index for set within the dataframe. Only 1 set, for time \mathcal{T}.
        self.consumer_data.set_index('T',inplace=True)                      # Defining index for set within the dataframe. Only 1 set, for time \mathcal{T}.
        self.T_set = self.consumer_data.index.unique()                      # Extracting the values of T (e.g., 0, 0.5, 1, ... 23.5 for 30-minutes windows wihtin a day).
            
        house_rho = Rho                                                     # Reads initial value for Rho for both p and PVC, y. 
        My_Bat = Bat                                                        # Auxiliary variable. Allows for batteries to be included or 
                                                                            # removed from prosumer model, for simulations with prosumers with PV and demand only.        
        
        self.createModel(house_rho, My_Bat)                                 # Calls function to create the whole model (a concrete Pyomo model, not an abstract model!).
        
    """ Creating a concrete model for this individual prosumer. """
    def createModel(self, Rho, Bat):                                        # https://cfwebprod.sandia.gov/cfdocs/CompResearch/docs/pyomo_bilevel_sandreport.pdf
        time_start = time.time()                                            # Setting initial timer for control of modelling phase.
        self.model = ConcreteModel()                                        # Calling out a concrete model (which has all values for variables within it, not outside it).
            
        
        """ SETS """
        self.model.T = Set(initialize = self.T_set)                         # Creates set T - time periods based on \mathcal{T}
        self.model.T2 = Set(initialize = self.model.T - [0])                # Removes initial time for battery state of charge calculation.
        
        
        """ PARAMETERS """
        """ ADMM parameters """
        self.model.Ro     = Param(initialize = Rho, mutable = True)         # ADMM: Value for rho associated with active power p. Mutable parameter as it changes further on ADMM.
        self.model.Ro_PVC = Param(initialize = Rho, mutable = True)         # ADMM, PVC: Value for rho_PVC associated with active power curtailment y. Mutable parameter as it changes further on ADMM.
        self.model.Ro_Q   = Param(initialize = Rho, mutable = True)         # ADMM, PVC: Value for rho_PVC associated with reactive power q. Mutable parameter as it changes further on ADMM.
        
        """ Temporal parameters """                                         # Ideally, one would read and calculate these details from CSV data, so changes to \mathcal{T} wouldn't require explicitly changing parameters
        self.model.t0     = Param(default=0.0)                              # First time step. 0 for general testing of one time horizon \mathcal{T}
        self.model.tend   = Param(initialize=23.5)                          # Last time step. 23.5 for 30-minute window, 23.75 for 15-minute window, etc.
        self.model.delta  = Param(default=0.5)                              # Time interval. 0.5 for 30-minute window, 0.25 for 15-minute window, etc.
    
        """ Cost parameters """
        kW = 1                                                              # Change accordingly to convert units given in Wh to kWh; according to aggregator problem calculation.
        def init_ToU(X,i):                                                  # Definitions of model parameter or constraints in Pyomo follow this construction.
            return self.price_data.loc[i, 'ToU'] / kW                       # Returns values at column "Time of Use" for input on the price data within the model. 
        self.model.ToU = Param(self.model.T, initialize = init_ToU)         # Defines ToU as a Parameter within set T.
                                                                            # This code uses a fixed feed-in-tariff directly into the objective function. A new parameter can be made for it is desired, as above.        
        
        """ Demand and Generation parameters """                            # Prosumer fixed demand and generation data for \mathcal{T}
        def init_demP(model,i):                                             # Local fixed demand parameters, input from csv at column demP
            return kW * self.consumer_data.loc[i, 'demP']                   # Altering the value for bulk demand can be done by multiplying this term
            #return 0.5 * self.consumer_data.loc[i, 'demP'] # RESER         # IMPORTANT: Reduction of 1/2 if reading data in POWER [kW] and not in ENERGY [kWh].
        def init_genP(model,i):                                             # Local fixed generation parameters, input from csv at column genP
            return 4.5 * self.consumer_data.loc[i, 'genP']                  # Altering the value for bulk demand can be done by multiplying this term. 
            #return 0.5 * self.consumer_data.loc[i, 'genP'] # RESER         # IMPORTANT: Reduction of 1/2 if reading data in POWER [kW] and not in ENERGY [kWh].
        self.model.genP   = Param(self.model.T, initialize = init_genP)     # Further reading for .loc : https://pandas.pydata.org/pandas-docs/stable/user_guide/advanced.html
        self.model.demP   = Param(self.model.T, initialize = init_demP)     # If loads have reactive power: self.model.demQ = ...
        
#        print("Generation")                                                # Sample for visualization and confirmation of input into the model.
#        for i in sorted (self.T_set): print(value(self.model.genP[i]), end=" ")
#        print("\nDemand"); for i in sorted (self.T_set): print(value(self.model.demP[i]), end=" ")
        
        """ Battery parameters """                                          # Possibly include in a separate 'control' file instead of in-line initializations 
        self.model.bmin   = Param(initialize =-1.75 * kW)                   # Maximum discharging and charging power flow into battery
        self.model.bmax   = Param(initialize = 1.75 * kW)
        self.model.cmin   = Param(initialize = 0)                           # Minimum and maximum state of charge of battery        
        self.model.cmax   = Param(initialize = 7.5 * kW)
        self.model.soc0   = Param(initialize = 3 * kW)                      # Initial state of charge of battery
        self.model.etab   = Param(initialize = 0.92)                        # Battery's efficiency        
                                                                            # RSER Parameters: [-3, 3, 1, 9.8, 3, 0.8]. Standard parameters: [-1.75, 1.75, 0, 7.5, 3, 0.92]
        
        """ Household circuit breaker """
        self.model.hmin   = Param(initialize =-15/5 * kW)                     # Minimum and maximum flow into prosumer. Bidirectional flow
        self.model.hmax   = Param(initialize = 15/5 * kW)
        
        """ Inverter control """
        my_max_pv = 0                                                                           # Initializing variable at zero
        for i in self.model.T:                                                                  # Searches for the maximum value over the PV generation data. 
            if self.model.genP[i] > my_max_pv: my_max_pv = self.model.genP [i]                  # In a more realistic scenario, replace by standarized inverter capacities.
        
        self.model.Scap      = Param(initialize = 1.0 * my_max_pv)                              # Inverter maximum capacity, defined as a percentage of the PV generation
        self.model.Qmax      = Param(initialize = 0.1 * self.model.Scap)                        # VVC: Maximum reactive power, normally between 15%~60% of maximum S. Tested in algorithm between 5~30%
        #self.model.Vpoc      = Param(self.model.T, mutable = True)                              # VVC: Voltage at Point of Connection
        #self.model.S         = Var(self.model.T, bounds=(0, self.model.Scap))                     # Variable for apparent power S. Not really used throughout.
        self.model.Q         = Var(self.model.T, bounds=((-1)*self.model.Qmax,self.model.Qmax))   # VVC: implementation within HEMS optimization. 
        # self.model.Q         = Param(self.model.T, mutable = True)                              # VVC: implementation outside HEMS optimization. Q is A PARAMETER, not a VARIABLE.
        
        
        """ DECISION VARIABLES """                                                              # All variables are within set T.            
        self.model.xHouse    = Var(self.model.T, bounds=(self.model.hmin,self.model.hmax))      # Energy flow, p,  to (+) or from (-) prosumer: xHouse[i] = xPlus[i] - xMinus[i]
        self.model.xPlus     = Var(self.model.T, within = NonNegativeReals)                     # Energy flow to (+) prosumer, p^{+}.    
        self.model.xMinus    = Var(self.model.T, within = NonNegativeReals)                     # Energy flow from (-) prosumer, p^{-}.    
        self.model.bSoC      = Var(self.model.T, bounds=(self.model.cmin,self.model.cmax))      # Battery state of charge.
        self.model.xBat      = Var(self.model.T, bounds=(self.model.bmin,self.model.bmax))      # Battery energy flow to charge (+) or discharge (-) the battery: xBat[i] = xBat_in[i] - xBat_out[i]
        self.model.xBat_in   = Var(self.model.T, bounds=(0,self.model.bmax))                    # Battery energy flow to charge (+) the battery.
        self.model.xBat_out  = Var(self.model.T, bounds=(0,self.model.bmax))                    # Battery energy flow to discharge (--) the battery.
        self.model.xPV       = Var(self.model.T, within = NonNegativeReals)                     # PVC: xPV is a variable that allows PV curtailment. This variable can be as high as 
        self.model.PVC       = Var(self.model.T, within = NonNegativeReals)                     # theoretical PV generation genP, but can be smaller if curtailment is nevessary, given by variable PVC.
        
        self.model.VWC_Limit = Param(self.model.T, initialize = 1, mutable = True)              # VWC Implementation
        
        """ ADMM pairs and Lambda """
        self.model.xHouse_k      = Param(self.model.T, mutable = True)                          # ADMM: Copy of aggregator's value for xHouse, or p^{k+1}.
        self.model.PVC_k         = Param(self.model.T, mutable = True)                          # ADMM, PVC: Copy of aggregator's value for PVC, or y^{k+1}.
        self.model.Q_k           = Param(self.model.T, mutable = True)                          # ADMM, Q: Copy of aggregator's value for Q, or q^{k+1}.
        self.model.Lambda_xHouse = Param(self.model.T, mutable = True)                          # ADMM: Lambda (dual variable) value associated with previous variable.        
        self.model.Lambda_PVC    = Param(self.model.T, mutable = True)                          # ADMM: Lambda (dual variable) value associated with previous variable.
        self.model.Lambda_Q      = Param(self.model.T, mutable = True)                          # ADMM: Lambda (dual variable) value associated with previous variable.
        self.model.store_xHouse  = Param(self.model.T, mutable = True)                          # ADMM: For better dual residual calculations
        self.model.store_PVC     = Param(self.model.T, mutable = True)                          # ADMM, PVC: For better dual residual calculations
        self.model.store_Q       = Param(self.model.T, mutable = True)                          # ADMM, VVC: For better dual residual calculations
        
        
        """ Parameter's initialization: all values equal zero, except voltage at 1 p.u. """
        for i in self.model.T:
            self.model.xHouse_k[i] = 0; self.model.Lambda_xHouse[i] = 0             
            self.model.PVC_k[i] = 0;    self.model.Lambda_PVC[i] = 0       
            self.model.Q_k[i] = 0;      self.model.Lambda_Q[i] = 0       
            #self.model.Vpoc[i] = 230; #self.model.Q[i] = 0                                     
            self.model.xHouse[i] = 0                                                            # Initializing this variable for convention's sake.
            self.model.store_xHouse[i], self.model.store_PVC[i], self.model.store_Q[i] = 0, 0, 0
        

        
        """ OBJECTIVE """
            
        """ Initial (non-ADMM) objective function: minimize total generation cost over \mathcal{T} """
        def cost_rule_initial(model):                                                           # Time-of-use times energy input minus feed-in-tariff times energy output # RESER FiT: -0.061       
            return sum((self.model.ToU[i]*self.model.xPlus[i] * 50 + self.model.xMinus[i]*(-0.0010)) * 50  for i in self.model.T)
        self.model.cost_initial = Objective(rule=cost_rule_initial)                             # Define cost_initial as an Objective object.
        
        """ Simple ADMM objective function: minimize total generation cost over \mathcal{T} plus Lagrangian with energy variable p """
        def cost_rule(model):
            return sum((self.model.ToU[i]*self.model.xPlus[i] * 50 + self.model.xMinus[i]*(-0.0010) * 50 +
                       (-1)*self.model.Lambda_xHouse[i]*(self.model.xHouse[i] - self.model.xHouse_k[i]) +
                       0.5*self.model.Ro * ((self.model.xHouse[i] - self.model.xHouse_k[i])**2)
                       + (-1)*self.model.Lambda_Q[i]*(self.model.Q[i] - self.model.Q_k[i]) +   
                       0.5*self.model.Ro_Q * ((self.model.Q[i] - self.model.Q_k[i])**2))  for i in self.model.T)
        self.model.cost = Objective(rule=cost_rule)
        
        """ Full ADMM objective function: minimize total generation cost over \mathcal{T} plus Lagrangian with energy variable p and curtailment variable y """
        def cost_rule_PVC(model):
            return sum((self.model.ToU[i]*self.model.xPlus[i] * 50 + self.model.xMinus[i]*(-0.0010) * 50 +
                       (-1)*self.model.Lambda_xHouse[i]*(self.model.xHouse[i] - self.model.xHouse_k[i]) +
                       0.5*self.model.Ro * ((self.model.xHouse[i] - self.model.xHouse_k[i])**2)
                       + (-1)*self.model.Lambda_PVC[i]*(self.model.PVC[i] - self.model.PVC_k[i]) +   
                       0.5*self.model.Ro_PVC * ((self.model.PVC[i] - self.model.PVC_k[i])**2)
                       + (-1)*self.model.Lambda_Q[i]*(self.model.Q[i] - self.model.Q_k[i]) +   
                       0.5*self.model.Ro_Q * ((self.model.Q[i] - self.model.Q_k[i])**2)
                       )  for i in self.model.T)
        self.model.cost_PVC = Objective(rule=cost_rule_PVC)                                     # Only one of the objective functions must be enabled at each time. 
                                                                                                # This is done using .activate() and .deactivate() methods at relevant places (Shell and Aggregator files).
    
        """ CONSTRAINTS """
        def local_power_rule (model, i):                                                        # Not enforcing xMinus.xPlus = 0 because 
            return self.model.xPlus[i] - self.model.xMinus[i] == self.model.xHouse[i]           # ToU > FiT ensures xMinus.xPlus = 0 nevertheless.
        self.model.local_power = Constraint(self.model.T, rule=local_power_rule)                # If enforcing, then use bilinear constraint and not simply xMinus.xPlus = 0.
                
        """ PV Curtailment (PVC) """
        def PV_rule (model, i):                                                                 # Limiting output of PV as variable, not as parameter. Enables PV curtailment.
            return self.model.xPV[i] <= self.model.genP[i] * self.model.VWC_Limit[i]            # VWC Implementation
        self.model.PV_gen = Constraint(self.model.T, rule=PV_rule)
        
        def PVC_rule (model, i):                                                                # Defining PV curtailment.
            return self.model.PVC[i] * 50 == self.model.genP[i] - self.model.xPV[i]
        self.model.PVC_Const = Constraint(self.model.T, rule=PVC_rule)
        
        """ Inverter capacity """
        def Inv_Capacity_rule (model, i):                                                       # Limiting PV based on available inverter's apparent rated power Scap,
            return (self.model.xPV[i])**2 + (self.model.Q[i] * 5)**2 <= self.model.Scap**2          # and required reactive power from VVC response, Q.
        self.model.Inv_Capacity = Constraint(self.model.T, rule=Inv_Capacity_rule)        
        
        """ Battery """
        def local_balance_rule_NoBat (model, i):                                                # Energy balance equation, considering battery or not.
            return (self.model.xHouse[i] * 50 == (self.model.demP[i] - self.model.xPV[i]))           # They are defined but initialized further down below, according to presence or not of battery.
        def local_balance_rule (model, i):           
            return (self.model.xHouse[i] * 50 == (self.model.xBat[i] + self.model.demP[i] - self.model.xPV[i]))
        def local_bat_rule (model, i):
            return self.model.xBat_in[i] - self.model.xBat_out[i] == self.model.xBat[i]
        def SoC_rule (model, i):                                                                # Battery charging equation, considering a single variable or separated dis/charging variables.
            #return self.model.bSoC[i] == (self.model.bSoC[i-self.model.delta] + self.model.etab*self.model.xBat[i])
            return self.model.bSoC[i] == (self.model.bSoC[i-self.model.delta] + (self.model.etab*self.model.xBat_in[i] - self.model.xBat_out[i]*self.model.etab))
        self.startend=[0, 23.5]
        def StartEndSoC_rule (model, i):
            return (self.model.bSoC[i] == self.model.soc0)
                                                                                                # For enabling prosumers without batteries, simply input Bat = 0 for HouseModel initialization.
        if Bat == 1:
            self.model.local_balance = Constraint(self.model.T, rule=local_balance_rule)        # Balance equation including battery.
            self.model.battery_SoC   = Constraint(self.model.T2, rule=SoC_rule)                 # Note the use of set T2 instead of T, since it excludes time [0] for calculations.
            self.model.StartEndSoC   = Constraint(self.startend, rule=StartEndSoC_rule)         # Enforces start and end SoC for battery. Modify for rolling horizon implementation.    
            self.model.local_bat     = Constraint(self.model.T, rule=local_bat_rule)            # Separates charging and discharging variables.
        else:
            self.model.local_balance = Constraint(self.model.T, rule=local_balance_rule_NoBat)  # Balance equation excluding battery.
    
        #print('Model built in ' ,time.time() - time_start, ' s. \n------------')               # Verify time taken for building the prosumer model.


        """ ****** Implementing Volt-Var within HEMS optimization: See code at the end of the code. Paste here and do required modifications. ****** """
        
        
    """ End of prosumer model. """
        
    
    
    """ Solver function"""
    def solve(self):                                                                            # Defining routine of solver for model. 
        
        time_start = time.time()                                                                # Setting initial timer for control of solving phase.
        
                
        # for i in sorted (self.T_set):                                                           # VVC implemented outside of optimization algorithm.
        #     if value(self.model.Vpoc[i]) > 253:                                                 # Note both V and Q are not variables within the model.
        #         self.model.Q[i] = self.model.Qmax*(-1)                                          # We instead set Q[i] as a parameter, according to the  
        #     elif value(self.model.Vpoc[i]) < 216:                                               # point-of-connection voltage, Vpoc[i]. 
        #         self.model.Q[i] = self.model.Qmax                                               # Vpoc[i] is, in turn assigned for each prosumer by the 
        #     elif 216 <= value(self.model.Vpoc[i]) <= 225:                                       # aggregator's optimization results for the voltage at point of connection.
        #         self.model.Q[i] = value(self.model.Qmax)*(225-value(self.model.Vpoc[i]))/9      
        #     elif 244 <= value(self.model.Vpoc[i]) <= 253:                                       # The values for voltages V1, V2, V3, V4 can be changed according to VVC regulations.
        #         self.model.Q[i] = value(self.model.Qmax)*(-1)*(value(self.model.Vpoc[i])-244)/9 # The denominator 9 should be changed accordingly.
        #     else:                                                                               # As shown previously, the value for Qmax can be changed as desired, from 0 to 1.   
        #         self.model.Q[i] = 0
        
        solver = pyomo.opt.SolverFactory('ipopt')                                               # Calls the solver for the problem. Will be utilized at every instance of the problem.
        # Prefer a portable linear solver. The original code used HSL MA27 which is not available on most systems.
        # Use MUMPS as a broadly available alternative. If you have MA27/HSL, set solver.options['linear_solver']='ma27' manually.
        try:
            solver.options['linear_solver'] = 'mumps'
        except Exception:
            # Fallback to no explicit option; IPOPT will choose its default linear solver.
            pass
        results = solver.solve(self.model)                                                      # This line solves the prosumer optimization problem.
            
        if (results.solver.status != pyomo.opt.SolverStatus.ok):                                # The following lines offer printing confirmation or auxiliary data.
            print('Check solver not ok?')
        #else:
            #print('Cost: ', self.model.cost(), ', Solver time = ', time.time() - time_start, ' s.')
            #print('Optimization successfully performed. \nCost: ', self.model.cost(), ', Solver time = ', time.time() - time_start, ' s.')        
        if (results.solver.termination_condition != pyomo.opt.TerminationCondition.optimal):  
            print('Check solver optimality?') 


            
""" When actually using a distributed implementation, the HouseholdModel class is initialized and iterated through  
    along with a communication protocol. At a stand-alone implementation (all the code, aggregator and households 
    within the same PC) this class is started over a shell file, and iterated directly from the master file."""            
            
            
""" Implementing VVC within optimization problem: """
            
        # def Q_Curve_rule (model, i):   # https://pyomo.readthedocs.io/en/stable/library_reference/kernel/piecewise/piecewise.html
                                         # https://github.com/Pyomo/pyomo/tree/master/examples/pyomo/piecewise
                                         # http://www.mit.edu/~jvielma/presentations/PWL_PITT_08.pdf # J. P. Vielma, S. Ahmed, G. Nemhauser. “Mixed-Integer Models for Non-separable Piecewise Linear Optimization: Unifying framework and Extensions”
        
#        self.model.Vinv = Var(self.model.T, bounds = (215.0, 254.0))
#        
#        def Voltage_pcc_rule (model, i):
#            return self.model.Vinv[i] == self.model.Vpoc[i]
#        self.model.Voltage_pcc = Constraint(self.model.T, rule=Voltage_pcc_rule)
#        
#        #RANGE_POINTS = {216.0:(-1)*self.model.Qmax, 225.0:0.0, 244.0:0.0, 253.0:self.model.Qmax}
#        
#        RANGE_POINTS = {215.0:self.model.Qmax, 225.0:0.0, 244.0:0.0, 254.0:(-1)*self.model.Qmax}
#        def f(model, i, x):
#            return RANGE_POINTS[x]
#        
#        #def f(model, self.model.T, x):
#         #   return RANGE_POINTS[x]
#        
#        self.model.Q_Curve = Piecewise(self.model.T, self.model.Q, self.model.Vinv, 
#                                       pw_pts = [215.0, 225.0, 244.0, 254.0], 
#                                       pw_constr_type = 'EQ', 
#                                       #pw_repn = 'INC',
#                                       pw_repn = 'LOG',
#                                       f_rule = f)
#                                       #f_rule = {216.0:(-1)*value(self.model.Qmax), 225.0:0.0, 244.0:0.0, 253.0:value(self.model.Qmax)})
#                                       #f_rule = [0.3, 0.0, 0.0, -0.3]) # f)
#                                       #f_rule = [(-1)*value(self.model.Qmax), 0, 0, value(self.model.Qmax)]) # f)
#                                       
#        # Copy Vpoc into a variable 216 < Vh < 253 ? # page 28 in https://buildmedia.readthedocs.org/media/pdf/pyomo/latest/pyomo.pdf