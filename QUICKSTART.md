# 🚀 Quick Start Guide

## Run the Full Optimization in 3 Steps

### Step 1: Install Dependencies (5 minutes)
```bash
# Clone the repository
git clone https://github.com/yourusername/Custom_Feeder_ADMM.git
cd Custom_Feeder_ADMM

# Install Python packages
pip install -r requirements.txt

# Verify IPOPT solver is available
python -c "from pyomo.opt import SolverFactory; assert SolverFactory('ipopt').available()"
```

### Step 2: Open Jupyter Notebook (1 minute)
```bash
jupyter notebook Custom_Design.ipynb
```

### Step 3: Run All Cells (2 minutes)
- Click: `Kernel` → `Restart & Run All`
- Wait ~2 minutes for all 25 cells to execute
- View results and visualizations inline

---

## 📊 What You'll See

### Outputs Generated:
1. **OpenDSS Baseline** (~5 sec)
   - Voltage profile plot
   - System losses: ~8.4 kW

2. **Centralized AC-OPF** (~10 sec)
   - Optimal voltages matching OpenDSS
   - Error: <0.001% (near-perfect match)

3. **ADMM Distributed Optimization** (~70 sec)
   - 100 iterations coordinating 37 prosumers
   - 10-panel comprehensive visualization
   - Detailed performance summary table

### Files Created:
```
Results/
├── ADMM_Performance_Summary.csv
├── ADMM_Convergence_History.csv
└── ADMM_Voltage_Results.csv

plots/
├── OpenDSS_Voltage_Analysis.png
├── ADMM_Convergence_Results.png
└── Voltage_Comparison_OpenDSS_vs_Pyomo.csv
```

---

## 🎛️ Common Customizations

### Change Number of Prosumers
**Cell 15** - Modify line 11:
```python
n_prosumers = 25  # Default: 37 (use any value 1-37)
```

### Extend Time Horizon to Full Day
**Cell 15** - Modify line 8:
```python
T_periods = list(price_data.index[:48])  # Default: 24 (use 48 for full day)
```

### Tune ADMM Convergence
**Cell 17** - Modify lines 7-8:
```python
rho_P_network = 100.0  # Default: 50.0 (higher = faster convergence)
rho_Q_network = 20.0   # Default: 10.0 (higher = tighter consensus)
```

### Increase Battery Capacity
**Cell 16** - Modify lines 13-18:
```python
battery_params = {
    'P_max': 3.5,       # kW (default: 1.75)
    'E_capacity': 15.0, # kWh (default: 7.5)
    'eta_charge': 0.95, # default: 0.92
    'eta_discharge': 0.95,
}
```

---

## ⚠️ Troubleshooting

### IPOPT Solver Not Found
```bash
# Try conda install (recommended)
conda install -c conda-forge ipopt

# Or pip
pip install cyipopt
```

### OpenDSS Import Error
```bash
pip install dss-python --upgrade
```

### Slow Execution (>5 min)
- Reduce prosumers: `n_prosumers = 10`
- Reduce time periods: `T_periods = list(price_data.index[:12])`
- Reduce ADMM iterations: `max_iterations = 50` (Cell 18, line 12)

---

## 📈 Expected Results (37 Prosumers, 24 Periods)

| Metric | Value |
|--------|-------|
| **Total Computation Time** | ~70 seconds |
| **ADMM Iterations** | 100 |
| **Voltage Compliance** | 100% (0 violations) |
| **Grid Cost (12h)** | $20-25 |
| **PV Curtailment** | 20-25% |
| **Battery Utilization** | 90-95% efficiency |
| **Solver Success Rate** | 100% (3,700/3,700) |

---

## 🎓 Learning Path

### Beginner (understand basics):
1. Read **Section 1-2**: Setup and OpenDSS baseline
2. Run cells 1-6 only
3. Review voltage plots

### Intermediate (optimization fundamentals):
1. Study **Section 3**: Centralized AC-OPF formulation
2. Run cells 1-9
3. Compare OpenDSS vs. Pyomo voltages

### Advanced (distributed optimization):
1. Study **Section 4-5**: ADMM theory and implementation
2. Run full notebook (cells 1-25)
3. Analyze convergence and consensus

---

## 📚 Key Notebook Sections

| Cells | Section | Time | Focus |
|-------|---------|------|-------|
| 1-4 | Setup | 5 sec | Import libraries |
| 5-6 | OpenDSS | 10 sec | Power flow baseline |
| 7-9 | Centralized OPF | 15 sec | Benchmark optimization |
| 10-14 | ADMM Theory | - | Algorithm explanation |
| 15-18 | ADMM Implementation | 70 sec | Distributed optimization |
| 19-22 | Results | 2 sec | Visualization & analysis |
| 23-25 | Summary | 1 sec | Statistics & conclusions |

**Total Runtime**: ~2 minutes

---

## 🔗 Quick Links

- **Main Notebook**: `Custom_Design.ipynb`
- **Full Documentation**: `README.md`
- **Cleanup Summary**: `NOTEBOOK_CLEANUP_SUMMARY.md`
- **Network Data**: `Networks/NetworkMontreal.csv`
- **Price Signals**: `Prices/PriceSignal_Montreal.csv`
- **Household Profiles**: `Households/NetworkMontreal/*.csv`

---

## 💡 Pro Tips

1. **Save Results**: All outputs auto-save to `Results/` and `plots/`
2. **Clear Output**: `Kernel → Restart & Clear Output` before committing to Git
3. **Re-run**: ADMM is stochastic - slightly different results each run
4. **Parallel**: Each prosumer solves independently (37 parallel subproblems)
5. **Convergence**: ADMM may not reach exact tolerance but solutions are still valid

---

## 🎯 Next Steps After Running

1. **Analyze Results**:
   - Check `Results/ADMM_Performance_Summary.csv`
   - Review convergence plots in `plots/`
   - Examine voltage compliance statistics

2. **Experiment**:
   - Modify battery parameters
   - Change time horizon
   - Adjust ADMM penalties

3. **Extend**:
   - Add IEEE 1547 VVC curves
   - Implement Volt-Watt control
   - Extend to 48 time periods

4. **Share**:
   - Star the repository ⭐
   - Submit improvements via pull request
   - Share results on LinkedIn/Twitter

---

**Happy Optimizing! 🚀**
