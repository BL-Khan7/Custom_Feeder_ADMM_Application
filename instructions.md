This repo implements distributed and central power/voltage control experiments using Pyomo models (prosumers + aggregator).

- Big picture:
  - Household optimization (HEMS / prosumer) is defined in `B3_Inv_PVC_HouseModel.py` (class `HouseholdModel`).
  - The VVC wrapper that calls the household solver and exposes the Volt-VAR control is `B3_Inv_PVC_Shell.py` (class `VVCModel`).
  - ADMM / network-level problems (aggregator side) are in `B3_ADMM_Inv_PVC_MOPF.py` and `Central_PVVC_MOPF_2.py` (class `SubProblem` builds the Pyomo network model `X`).

- Key data directories and formats:
  - `Households/NetworkNN/<H>.csv` — household time series. Files use a Time index column `T` and typically columns `demP`, `genP`. Many scripts expect a MultiIndex `(T,H,B)` when reading network CSVs.
  - `Networks/NetworkNN.csv` — aggregator-level CSVs: expected MultiIndex with `T,H,B`. Use `./Networks/Network41.csv` as canonical example.
  - `Prices/PriceSignal_<N>.csv` — price files with columns `c0`, `c1`, `c2`, `ToU`. Scripts use `ToU`, `c0..c2` to build cost params.
  - `Ordenic.csv` — network metadata (number of houses, buses, ID filename) used to add buses / locate household files.

- How to run
  - Small smoke test (single household):  `B3_Inv_PVC_HouseModel.py` which has an `if __name__ == '__main__'` demo that reads `High.csv` + a `PriceSignal_*.csv`.
  - To run the ADMM-style aggregator: `B3_ADMM_Inv_PVC_MOPF.py` (it constructs `HousesADMM` from `Households/Network*/` files and then builds the network model `X`).

- Important runtime dependencies and solvers
  - Python packages: `pyomo`, `pandas`, `numpy`, `scipy`, `matplotlib`.
  - Non-Python solver: `ipopt` is invoked by default. Code configures `solver.options['linear_solver'] = 'MA27'` (HSL MA27); MA27 requires a suitable HSL-enabled IPOPT build or change to another linear solver (e.g., `mumps`) or use commercial solvers (CPLEX) if available.
  - Notes for Windows: pre-install Ipopt and ensure it is on PATH or point Pyomo to an executable. Some code writes results to a hard-coded Windows path (`D:/Project/ADMM/Results/...`) — change before running if you don't have `D:`.
  - Linear Solver Configuration: Code defaults to using MUMPS as the linear solver for better portability. Access to HSL libraries can use MA27:
    1. Ensure an HSL-enabled IPOPT build
    2. Change  `solver.options['linear_solver'] = 'mumps'` to `solver.options['linear_solver'] = 'ma27'` 
    3. Without HSL libraries, MUMPS is default

- Project-specific coding
  - Models reuse Pyomo components and toggle objectives/constraints via `.activate()` / `.deactivate()`. When modifying behaviour prefer toggling over creating duplicate models.
  - Units are inconsistent in places: watch `kW` vs `Y_kW` variables (often `kW = 1` or `1000` conversions). Double-check unit conversions before changing formulas.
  - Voltage is represented in two ways: absolute volts (e.g., `xV_E_ij` around 230) and per-unit (e.g., `v_i` or `v_VVC` around 1.0). Be explicit which one you use and update both code   and comments.
  - Many data readers call `df.columns.str.strip()` and then set MultiIndex on `['T','H','B']`. Follow the same CSV column names when adding tests or new data.
  - Initialization: household models are built and solved once to get initial `xHouse_k`, `v_VVC` results which the aggregator reads as Params. Preserve that sequence when changing orchestration.

- Code smells / gotchas to watch for (and fix carefully)
  - Hard-coded paths: e.g. result CSV path in `B3_Inv_PVC_HouseModel.py` uses `D:/Project/ADMM/Results/`. Replace with a configurable output path.
  - Try/except with broad excepts around optional `Demand` CSVs — prefer catching FileNotFoundError if you change error handling.
  - Solver option `MA27` if unavailable; fallback logic or clear error messages help users run on different machines.

- What to change when adding features or tests
  - Add small unit-style smoke tests that load one household CSV (from `Households/Network41/1.csv`) and call `HouseholdModel(...).solve()`; keep tests data-light (one or two time steps).
  - When changing `T` resolution, adjust `delta` in `HouseholdModel` and provide matching `PriceSignal_*.csv` entries.
