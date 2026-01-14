# AoIEnergyUAVTraOpt - UAV Trajectory Optimization Framework

Comprehensive framework for UAV trajectory optimization in wireless sensor network monitoring systems, combining mathematical optimization (Problem P9) and reinforcement learning approaches.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Mathematical Optimization (P9)](#mathematical-optimization-p9)
- [Reinforcement Learning](#reinforcement-learning)
- [Figures and Visualizations](#figures-and-visualizations)
- [Installation](#installation)
- [Usage](#usage)
- [Results and Analysis](#results-and-analysis)
- [References](#references)

## 🎯 Overview

This project implements a dual-approach framework for optimizing UAV trajectories in wireless sensor networks:

1. **Mathematical Optimization (P9)**: Extends the framework from Liao et al. (2022) using Successive Convex Approximation (SCA) to minimize a weighted combination of Age of Information (AoI) and energy consumption.

2. **Reinforcement Learning**: Implements Q-Learning and SARSA algorithms for adaptive trajectory optimization in dynamic environments with obstacles and imperfect communication conditions.

The framework addresses:
- Single and multi-sensor scenarios
- Different spatial configurations (random, square, circle, hexagon)
- Closed-loop trajectories (base station return missions)
- Communication radius impact analysis
- Performance comparison and theoretical analysis

## 📁 Project Structure

### Original MATLAB Files (Reference Implementation)

- **`SCADemo.m`**: Original MATLAB implementation of Problem P9 for single sensor scenario using SCA method
- **`run_scenarios.m`**: MATLAB script to run multiple P9 optimization scenarios with varying AoI/Energy weights
- **`comm_parameters.mat`**: Communication parameters (bandwidth, transmission power, channel gain, noise, altitude, data size, communication radius)
- **`energy_parameters.mat`**: Energy model parameters (P_0, P_i, U_tip, v_0, d0, s, rou, A, V_max, B, D, H, P_t, rou_0, sigma_2)
- **`testdata_cvx.mat`**: Test data (initial point, final point, sensor locations)

### Python Implementation - Trajectory Generation

#### Core Optimization Module
- **`optimize_trajectory_p9.py`**: 
  - Core P9 optimization engine using `scipy.optimize.minimize`
  - Implements full P9 energy model (rotary-wing UAV propulsion)
  - Bézier curve smoothing for smooth trajectories
  - Functions:
    - `optimize_trajectory_p9()`: Optimizes single trajectory segment
    - `optimize_multi_sensor_trajectory_p9()`: Multi-sensor non-closed-loop optimization
    - `optimize_closed_loop_trajectory_p9()`: Closed-loop trajectory optimization
    - `smooth_trajectory_with_arcs()`: Bézier curve smoothing

#### Figure Generation Scripts
- **`generate_figure2_standalone.py`**: 
  - Generates Figure 2: Single sensor optimized trajectory
  - Generates multi-sensor figures (random, square, circle, hexagon configurations)
  - Features: Directional arrows, reduced communication zones, complete start-to-end trajectories
  - Uses P9 optimization with Bézier smoothing

- **`generate_figure4_standalone.py`**: 
  - Generates Figure 4: Multi-scenario comparison showing impact of weighting factors (λ)
  - Displays 5 different trajectories for different AoI/Energy trade-offs
  - Consistent viewing area with Figure 2

- **`generate_figure5_standalone.py`**: 
  - Generates Figure 5: SCA algorithm convergence analysis
  - Shows convergence behavior of the optimization algorithm

- **`generate_figure7_standalone.py`**: 
  - Generates Figure 7: Quantitative comparison of mission time vs. energy consumption
  - Trade-off analysis for different lambda values

- **`generate_closed_loop_scenarios.py`**: 
  - Generates 4 closed-loop trajectory scenarios:
    - Random configuration: Normal and increased communication radius
    - Hexagon configuration: Normal and increased communication radius
  - Base station positioned far from sensors
  - Uses P9 optimization with Bézier smoothing

#### Analysis Scripts
- **`analyze_multi_sensor_scenarios.py`**: 
  - Analyzes multi-sensor configurations (random, square, circle, hexagon)
  - Calculates metrics: distance, time (including data collection), energy, AoI, P9 objective
  - Uses full P9 energy model
  - Generates comparison table (Table 2 in paper)
  - Outputs: `multi_sensor_results.json`, `multi_sensor_analysis_results.txt`

- **`analyze_closed_loop_scenarios_p9.py`**: 
  - Analyzes 4 closed-loop scenarios
  - Calculates metrics using full P9 model
  - Validates energy increase with communication radius
  - Generates comparison table (Table 3 in paper)
  - Outputs: `closed_loop_results_p9.json`, `closed_loop_table_latex.txt`

### Generated Results

#### JSON Data Files
- **`multi_sensor_results.json`**: Performance metrics for all multi-sensor configurations
- **`closed_loop_results_p9.json`**: Performance metrics for closed-loop scenarios

#### Text Output Files
- **`multi_sensor_analysis_results.txt`**: Formatted analysis results for multi-sensor scenarios
- **`closed_loop_table_latex.txt`**: LaTeX table format for closed-loop comparison

### Paper and Documentation

- **`paper.tex`**: Complete LaTeX source for the research paper
- **`paper.pdf`**: Compiled research paper (22 pages)
- **`README.md`**: This file
- **`INSTRUCTIONS.md`**: Detailed execution guide for MATLAB scripts

### Generated Figures (in `images/` directory)

#### Mathematical Optimization Figures
- **`figure2_trajectory.png`**: Single sensor optimized trajectory (Figure 2)
- **`figure4_multi_scenarios.png`**: Multi-scenario comparison (Figure 3/4)
- **`figure5_convergence.png`**: SCA convergence analysis (Figure 5)
- **`figure7_quantitative_comparison.png`**: Time-energy trade-off (Figure 7)

#### Multi-Sensor Configuration Figures
- **`figure2_random_6sensors.png`**: Random configuration with 6 sensors
- **`figure2_square_6sensors.png`**: Square grid configuration with 6 sensors
- **`figure2_circle_6sensors.png`**: Circular configuration with 6 sensors
- **`figure2_hexagon_6sensors.png`**: Hexagonal configuration with 6 sensors

#### Closed-Loop Scenario Figures
- **`figure_closed_loop_random_scenario_1_-_normal_radius.png`**: Random, normal radius
- **`figure_closed_loop_random_scenario_2_-_increased_radius.png`**: Random, increased radius
- **`figure_closed_loop_hexagon_scenario_1_-_normal_radius.png`**: Hexagon, normal radius
- **`figure_closed_loop_hexagon_scenario_2_-_increased_radius.png`**: Hexagon, increased radius

#### Reinforcement Learning Figures
- **`KPI1.png`**: Learning curves (Q-Learning, SARSA, Random)
- **`KPI2.png`**: Average flying time comparison
- **`KPI3.png`**: Average reward comparison
- **`KPI4.png`**: Min-Max reward range distribution
- **`KPI5.png`**: Success rate analysis
- **`Trajectories_Comparison.png`**: Best trajectories comparison (Q-Learning vs SARSA)
- **`simulation_screenshot.png`**: RL environment visualization

#### Other Figures
- **`figure1.png`**: System architecture overview
- **`figure3_pareto.png`**: Pareto frontier (if available)
- **`figure6_power_model.png`**: Power model visualization (if available)
- **`figure8_communication_rate.png`**: Communication rate model (if available)

## 🔬 Mathematical Optimization (P9)

### Problem Formulation

The continuous trajectory optimization problem (P9) minimizes:

```
minimize: λ·AoI + (1-λ)·Energy
```

Subject to:
- Data collection constraints
- Communication rate constraints
- Velocity and distance constraints
- Communication range constraints

### Key Features

1. **Full P9 Energy Model**: Implements complete rotary-wing UAV propulsion model:
   - Blade profile power (P_0)
   - Induced power (P_i)
   - Velocity-dependent terms (Z_m, Y_m)
   - Energy: E_m = P_0·(T_m + (3/U_tip²)·δ_m²/T_m) + P_i·Z_m + 0.5·d0·ρ·s·A·Y_m

2. **Communication Rate Model**: Shannon capacity-based:
   - R(q) = B·log₂(1 + γ/(H² + ||q - w||²))
   - Position-dependent rate for continuous optimization

3. **Bézier Curve Smoothing**: 
   - Smooth trajectory generation with arcs
   - Prevents sharp turns and direct changes
   - Applied both locally (per segment) and globally

4. **SCA Method**: Successive Convex Approximation
   - Iteratively solves convex approximations
   - Handles non-convex rate and energy constraints
   - Convergence typically within 10 iterations

### Usage

```python
# Single sensor trajectory
from optimize_trajectory_p9 import optimize_trajectory_p9
trajectory = optimize_trajectory_p9(start_point, end_point, sensor_locations, 
                                    connect_radius, p9_params, lambda_val=0.5)

# Multi-sensor trajectory
from optimize_trajectory_p9 import optimize_multi_sensor_trajectory_p9
trajectory = optimize_multi_sensor_trajectory_p9(start_point, end_point, 
                                                  sensor_locations, connect_radius, 
                                                  p9_params, lambda_val=0.5)

# Closed-loop trajectory
from optimize_trajectory_p9 import optimize_closed_loop_trajectory_p9
trajectory = optimize_closed_loop_trajectory_p9(start_end_point, sensor_locations, 
                                                 connect_radius, p9_params, lambda_val=0.5)
```

## 🤖 Reinforcement Learning

### Algorithms Implemented

1. **Q-Learning** (Off-policy):
   - Learning rate: α = 0.3
   - Discount factor: γ = 0.99
   - ε-greedy exploration with exponential decay

2. **SARSA** (On-policy):
   - Learning rate: α = 0.6
   - Discount factor: γ = 0.99
   - ε-greedy exploration with exponential decay

### Environment

- **Grid**: 15×15 discrete grid
- **State Space**: (x, y, t) - position and time step
- **Action Space**: {UP, DOWN, LEFT, RIGHT}
- **Obstacles**: Rectangular blocks creating NLOS conditions
- **Sensors**: 8 sensor nodes with communication zones
- **Mission Duration**: 50 time steps

### Reward Function

```
r_t = min_i R_i(x_t, y_t) + penalty(x_t, y_t, t)
```

Where:
- `R_i(x, y)`: Communication rate with sensor i (Shannon capacity with NLOS attenuation)
- `penalty`: Temporal constraints (early return, late return penalties)

### Key Findings

- Q-Learning achieves higher average reward and success rate
- SARSA is more robust to aggressive hyperparameter settings
- Both algorithms learn effective obstacle avoidance and optimal positioning
- RL approach complements mathematical optimization for dynamic environments

## 📊 Figures and Visualizations

### Generation Workflow

1. **Figure 2 (Single Sensor)**:
   ```bash
   python generate_figure2_standalone.py
   ```
   Generates: `images/figure2_trajectory.png`

2. **Figure 4 (Multi-Scenario)**:
   ```bash
   python generate_figure4_standalone.py
   ```
   Generates: `images/figure4_multi_scenarios.png`

3. **Multi-Sensor Configurations**:
   ```bash
   python generate_figure2_standalone.py
   ```
   Generates: `images/figure2_random_6sensors.png`, `figure2_square_6sensors.png`, etc.

4. **Closed-Loop Scenarios**:
   ```bash
   python generate_closed_loop_scenarios.py
   ```
   Generates: 4 closed-loop scenario figures

5. **Convergence Analysis**:
   ```bash
   python generate_figure5_standalone.py
   ```
   Generates: `images/figure5_convergence.png`

6. **Quantitative Comparison**:
   ```bash
   python generate_figure7_standalone.py
   ```
   Generates: `images/figure7_quantitative_comparison.png`

## 💻 Installation

### Python Requirements

```bash
pip install numpy scipy matplotlib scikit-learn
```

Required packages:
- `numpy`: Numerical computations
- `scipy`: Optimization (scipy.optimize.minimize)
- `matplotlib`: Figure generation
- `scipy.io`: MATLAB file reading (.mat files)

### MATLAB Requirements

- MATLAB R2018b or later
- CVX (Convex Optimization Toolbox)
- MOSEK (recommended) or SDPT3/SeDuMi

See `INSTRUCTIONS.md` for detailed MATLAB setup.

## 🚀 Usage

### Python Scripts

#### Generate All Figures
```bash
# Single sensor and multi-sensor figures
python generate_figure2_standalone.py

# Multi-scenario comparison
python generate_figure4_standalone.py

# Closed-loop scenarios
python generate_closed_loop_scenarios.py

# Convergence analysis
python generate_figure5_standalone.py

# Quantitative comparison
python generate_figure7_standalone.py
```

#### Run Analysis
```bash
# Multi-sensor performance analysis
python analyze_multi_sensor_scenarios.py

# Closed-loop scenarios analysis
python analyze_closed_loop_scenarios_p9.py
```

### MATLAB Scripts

```matlab
% Single sensor optimization
SCADemo

% Multiple scenarios
run_scenarios
```

## 📈 Results and Analysis

### Performance Metrics

The analysis scripts calculate:
- **Distance (m)**: Total trajectory distance
- **Time (s)**: Mission time (flight time + data collection time)
- **Energy (J)**: Total energy consumption (full P9 model)
- **AoI (s)**: Age of Information contribution
- **Objective P9**: Weighted combination (λ·AoI + (1-λ)·Energy)

### Key Results

1. **Multi-Sensor Configurations** (λ = 0.5):
   - Best: Square (Objective: 558.73)
   - Second: Random (Objective: 559.11)
   - Circle/Hexagon: 720.89 (tied)

2. **Closed-Loop Scenarios**:
   - Energy increases with communication radius (validates theoretical model)
   - Random configuration benefits more from increased radius
   - Trade-off between time/distance and energy consumption

3. **Reinforcement Learning**:
   - Q-Learning: Higher average reward, faster convergence
   - SARSA: More robust to hyperparameter variations
   - Both achieve high success rates (>90%)

### Tables Generated

- **Table 2**: Multi-sensor configuration comparison
- **Table 3**: Closed-loop scenario comparison

## 📚 References

### Original Paper
- Y. Liao and V. Friderikos, "Energy and Age Pareto Optimal Trajectories in UAV-assisted Wireless Data Collection," IEEE Transactions on Vehicular Technology, vol. 71, no. 8, Aug. 2022.

### Code Repositories
- [Original P9 Implementation](https://github.com/Yuanliaoo/AoIEnergyUAVTraOpt.git)
- [ML-Based UAV Trajectory Optimization](https://github.com/benselloum-nizar/ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems)
- [UAV Trajectory Optimization (cfoh)](https://github.com/cfoh/UAV-Trajectory-Optimization)

### Key Contributions

1. **Extension of P9 Framework**:
   - Multi-sensor scenarios with different spatial configurations
   - Closed-loop trajectory scenarios
   - Full P9 model implementation in Python

2. **Bézier Curve Smoothing**:
   - Smooth trajectory generation
   - Arc-based turns instead of sharp corners

3. **Reinforcement Learning Framework**:
   - Q-Learning and SARSA implementations
   - Comprehensive performance analysis
   - Hyperparameter sensitivity study

4. **Quantitative Analysis**:
   - Performance comparison tables
   - Theoretical justification (mathematical proof)
   - Energy-radius relationship validation

## 🔧 Configuration

### Key Parameters

**Communication Parameters** (`comm_parameters.mat`):
- `B`: Bandwidth (2 MHz)
- `D`: Data size (500 Mbits)
- `H`: UAV altitude (100 m)
- `P_t`: Transmission power (0.1 W)
- `Connect_radius`: Communication radius (variable)

**Energy Parameters** (`energy_parameters.mat`):
- `P_0`: Blade profile power (79.86 W)
- `P_i`: Induced power (88.63 W)
- `V_max`: Maximum velocity (30 m/s)
- `AoI_para`: AoI weight (λ)
- `Energy_para`: Energy weight (1-λ)

### Python Configuration

Modify parameters in:
- `optimize_trajectory_p9.py`: P9 optimization parameters
- `generate_*.py`: Figure generation parameters
- `analyze_*.py`: Analysis parameters

## 📝 Notes

- All trajectories use P9 optimization with Bézier smoothing
- Energy calculations use the complete rotary-wing UAV propulsion model
- Time includes both flight time and data collection time
- Communication rate follows Shannon capacity with NLOS attenuation (RL)
- All figures are generated with consistent viewing areas for comparison

## 🤝 Contributing

This project extends the original work by Liao et al. (2022) with:
- Python implementation of P9 optimization
- Multi-sensor scenario analysis
- Closed-loop trajectory scenarios
- Reinforcement learning framework
- Comprehensive visualization and analysis tools

## 📄 License

See original repository for license information.

## 👥 Authors

- Marouane Bahhou
- Nizar Benselloum
- Supervisor: Dr. Mustapha Benjillali

---

For detailed execution instructions, see `INSTRUCTIONS.md`.
