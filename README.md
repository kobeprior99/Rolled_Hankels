# Rolled Hankels
 
**EENG 515: Mathematical Methods for Signals and Systems, Colorado School of Mines**
Zach Brewer, Riley Pogue, Kobe Prior, Jacob Stanley
 
This project uses Hankel-based system identification on passive RLC networks. It covers the Eigensystem Realization Algorithm (ERA) for offline identification and reduced-order modeling, then Observer/Kalman Filter Identification (OKID) for real-time tracking and adaptive control of a time-varying circuit.
 
## Scripts
 
| Script | Paper section | Description |
|---|---|---|
| `RLC_id.m` | II–III | Tests ERA on a series RLC circuit. Covers how well it reproduces the system under ideal conditions (sweeping R, L and C), how robust it is to white, pink and narrowband noise, and second-order approximation of a fourth-order RLC network. |
| `noise_analysis.m` | III | Adds white, pink and narrowband noise to the impulse response and compares the ERA-identified model with the true system at each noise type and level. |
| `monte_carlo.m` | III | Repeats ERA identification over many random noise realizations and reports error statistics, showing how consistent the method is rather than relying on a single trial. |
| `low_order_approx.m` | III | Builds reduced-order models of the fourth-order RLC network by keeping only the first r singular values in the truncated SVD, and compares the second-order approximation with the full system. |
| `RLC_rt_sys_id.m` | IV | Real-time identification. Changes R, L and C at set times while OKID, run over a sliding window, estimates the Markov parameters. ERA then turns them into a state-space model (A, B, C, D). Tracks the estimated natural frequency and damping ratio against the true values. |
| `controlling_changing_system.m` | V | Closed-loop control of the time-varying RLC circuit. The sliding-window OKID/ERA model from `RLC_rt_sys_id.m` updates an adaptive Model Predictive Controller (MPC) as the plant changes, so the output keeps tracking a reference signal. |
 
## Requirements
 
- MATLAB
- Control System Toolbox (`ss`, `c2d`, `lsim`)
- Model Predictive Control Toolbox (`mpcmoveAdaptive`), needed only for `controlling_changing_system.m`
 
## Usage
 
Each script runs on its own. Open it in MATLAB and run it to reproduce the matching figures in the paper.
 
