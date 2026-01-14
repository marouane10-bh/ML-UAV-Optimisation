# UAV Trajectory Optimization for Monitoring Systems

Comprehensive framework for UAV trajectory optimization in wireless sensor network monitoring systems, combining mathematical optimization and reinforcement learning approaches.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Projects Included](#projects-included)
  - [AoIEnergyUAVTraOpt](#aoienergyuavtraopt)
  - [ML-Based-UAV-Trajectory-Optimization](#ml-based-uav-trajectory-optimization)
- [Installation](#installation)
- [Usage](#usage)
- [Results and Analysis](#results-and-analysis)
- [References](#references)

## 🎯 Overview

This work presents a comprehensive approach for UAV trajectory optimization in wireless sensor networks, exploring two complementary methodologies:

1. **Mathematical Optimization (Problem P9)**: Uses Successive Convex Approximation (SCA) to minimize a weighted combination of Age of Information (AoI) and energy consumption, based on the complete energy model of rotary-wing UAVs.

2. **Reinforcement Learning**: Implements Q-Learning and SARSA algorithms for adaptive trajectory optimization in dynamic environments with obstacles and imperfect communication conditions.

### Main Objectives

- Trajectory optimization for data collection missions
- Minimization of Age of Information (AoI)
- Reduction of energy consumption
- Management of multi-sensor scenarios with different spatial configurations
- Closed-loop trajectories (return to base station)
- Adaptation to dynamic environments with obstacles

### Visualizations

#### Mathematical Optimization - Multi-Scenario Comparison

The following figure compares optimized trajectories for different parameter settings, illustrating the impact of weighting factors λ (AoI weight) and (1-λ) (Energy weight) on the UAV path:

![Multi-Scenario Comparison - Mathematical Optimization](AoIEnergyUAVTraOpt/images/figure4_multi_scenarios.png)

*Comparison of optimized trajectories for five different scenarios: (1) Priority on AoI (λ=1.0), (2) Priority on Energy (λ=0.1), (3) Balanced (λ=0.5), (4) Moderate AoI priority (λ=0.7), and (5) Moderate Energy priority (λ=0.3). The figure shows how different trade-offs between AoI minimization and energy efficiency result in distinct flight paths within the communication zone. When prioritizing AoI, the UAV tends to take more direct routes to minimize mission time, while energy-prioritized scenarios result in longer but more energy-efficient paths. All trajectories start from the initial point (black pentagon) and end at the final point (black pentagon), demonstrating the flexibility of the optimization framework.*

#### Reinforcement Learning - Trajectory Comparison

The following figure compares the best trajectories obtained by reinforcement learning algorithms:

![Trajectory Comparison - Reinforcement Learning](ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems/results/plots/best_trajectories.png)

*Comparison of best trajectories (episodes with highest reward) for Q-Learning and SARSA on a 15×15 grid. The visualization shows how each algorithm navigates around obstacles (dark grey blocks), serves sensor nodes (blue circles), and returns to the start/end point (green square with 'X'). This comparison illustrates the different strategies adopted by each algorithm to optimize communication while respecting environmental constraints.*

## 📁 Project Structure

```
UAV/
├── AoIEnergyUAVTraOpt/                          # Mathematical optimization project
│   ├── optimize_trajectory_p9.py                # Main P9 optimization engine
│   ├── generate_figure2_standalone.py           # Trajectory figure generation
│   ├── generate_figure4_standalone.py           # Multi-scenario comparison
│   ├── generate_figure5_standalone.py           # Convergence analysis
│   ├── generate_figure7_standalone.py           # Quantitative comparison
│   ├── generate_closed_loop_scenarios.py        # Closed-loop scenarios
│   ├── analyze_multi_sensor_scenarios.py        # Multi-sensor analysis
│   ├── analyze_closed_loop_scenarios_p9.py      # Closed-loop analysis
│   ├── SCADemo.m                                # Original MATLAB script
│   ├── run_scenarios.m                          # MATLAB multi-scenario script
│   ├── comm_parameters.mat                      # Communication parameters
│   ├── energy_parameters.mat                    # Energy parameters
│   ├── paper.tex                                # Research paper LaTeX source
│   ├── paper.pdf                                # Research paper (22 pages)
│   ├── README.md                                # Project documentation
│   └── images/                                  # Generated figures
│
└── ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems/  # Reinforcement learning project
    ├── uav.py                                   # Main simulation script
    ├── compare_algorithms.py                    # Algorithm comparison
    ├── visualize_the_best_trajectory.py         # Trajectory visualization
    ├── requirements.txt                         # Python dependencies
    ├── README.md                                # Project documentation
    ├── rl/                                      # Reinforcement learning algorithms
    │   ├── qlearning.py                         # Q-Learning implementation
    │   ├── sarsa.py                             # SARSA implementation
    │   ├── randomact.py                         # Random action (baseline)
    │   └── rlbase.py                            # RL base class
    ├── uavenv/                                  # UAV environment
    │   ├── base.py                              # Environment base class
    │   └── uav2dgrid.py                         # 2D grid environment
    ├── uploads/                                 # Pre-trained models
    │   ├── Q-Learning-load.json
    │   └── SARSA-load.json
    └── results/                                 # Training results
        ├── Q_Learning_results.json
        ├── SARSA_results.json
        ├── Random_Action_results.json
        └── plots/                               # KPI plots
            ├── KPI1.png                         # Learning curves
            ├── KPI2.png                         # Average flight time
            ├── KPI3.png                         # Average reward
            ├── KPI4.png                         # Min-max reward range
            ├── KPI5.png                         # Success rate
            └── best_trajectories.png            # Trajectory comparison
```

## 🔬 Projects Included

### AoIEnergyUAVTraOpt

**Mathematical Optimization based on Problem P9**

This project implements a continuous optimization approach using Successive Convex Approximation (SCA) to solve the UAV trajectory optimization problem.

#### Key Features

- **Complete P9 Energy Model**: Full implementation of rotary-wing UAV propulsion model
  - Blade profile power (P₀)
  - Induced power (Pᵢ)
  - Velocity-dependent terms (Zₘ, Yₘ)
  - Complete energy calculation: Eₘ = P₀·(Tₘ + (3/U_tip²)·δₘ²/Tₘ) + Pᵢ·Zₘ + 0.5·d0·ρ·s·A·Yₘ

- **Communication Rate Model**: Based on Shannon capacity
  - R(q) = B·log₂(1 + γ/(H² + ||q - w||²))
  - Position-dependent rate for continuous optimization

- **Bézier Curve Smoothing**: Smooth trajectory generation with arcs, avoiding sharp turns

- **SCA Method**: Successive Convex Approximation
  - Iteratively solves convex approximations
  - Handles non-convex rate and energy constraints
  - Convergence typically in less than 10 iterations

#### Supported Scenarios

- **Single-sensor scenarios**: Optimization for a single sensor
- **Multi-sensor scenarios**: Various spatial configurations
  - Random configuration
  - Square grid configuration
  - Circular configuration
  - Hexagonal configuration
- **Closed-loop trajectories**: Missions with return to base station
- **Communication radius analysis**: Impact of communication radius on energy

#### Usage

```python
# Single-sensor trajectory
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

#### Figure Generation

```bash
# Figure 2: Optimized single-sensor trajectory
python generate_figure2_standalone.py

# Figure 4: Multi-scenario comparison
python generate_figure4_standalone.py

# Closed-loop scenarios
python generate_closed_loop_scenarios.py

# Convergence analysis
python generate_figure5_standalone.py

# Quantitative comparison
python generate_figure7_standalone.py
```

#### Analysis

```bash
# Multi-sensor analysis
python analyze_multi_sensor_scenarios.py

# Closed-loop scenarios analysis
python analyze_closed_loop_scenarios_p9.py
```

### ML-Based-UAV-Trajectory-Optimization

**Reinforcement Learning Optimization**

This project implements reinforcement learning algorithms for adaptive trajectory optimization in dynamic environments with obstacles.

#### Implemented Algorithms

1. **Q-Learning** (Off-policy):
   - Learning rate: α = 0.3
   - Discount factor: γ = 0.99
   - ε-greedy exploration with exponential decay

2. **SARSA** (On-policy):
   - Learning rate: α = 0.6
   - Discount factor: γ = 0.99
   - ε-greedy exploration with exponential decay

3. **Random Action** (Baseline): Random action for comparison

#### Environment

- **Grid**: 15×15 discrete grid
- **State Space**: (x, y, t) - position and time step
- **Action Space**: {UP, DOWN, LEFT, RIGHT}
- **Obstacles**: Rectangular blocks creating NLOS conditions
- **Sensors**: 8 sensor nodes with communication zones
- **Mission Duration**: 50 time steps
- **Start/End Point**: Left-bottom cell (bottom-left corner)

#### Reward Function

The reward is based on the minimum communication rate with sensors:

```
r_t = min_i R_i(x_t, y_t) + penalty(x_t, y_t, t)
```

Where:
- `R_i(x, y)`: Communication rate with sensor i (Shannon capacity with NLOS attenuation)
- `penalty`: Temporal constraints (penalties for early/late return)

#### Key Features

- Adaptation of terminology UE → SN (Sensor Nodes)
- Automatic model loading and saving
- Automatic algorithm comparison with KPI generation
- Visualization of optimal trajectories
- Support for pre-trained models

#### Usage

**Run Individual Algorithm**

Modify `uav.py` to select the desired algorithm:

```python
# For Random Action
ai = RandomAction()

# For SARSA
ai = SARSA(len(env.action_space), exploration=EXPLORATION_FLAG)

# For Q-Learning
ai = Q_Learning(len(env.action_space), exploration=EXPLORATION_FLAG)
```

Then run:
```bash
python uav.py
```

Results will be automatically saved to `results/{Algorithm_Name}_results.json`.

**Compare Algorithms**

After running `uav.py` for each algorithm, generate comparison plots:

```bash
python compare_algorithms.py
```

This will generate 5 KPI plots in `results/plots/`:
- `KPI1.png`: Reward after episodes (learning curves)
- `KPI2.png`: Average flight time
- `KPI3.png`: Average reward
- `KPI4.png`: Min-max reward range
- `KPI5.png`: Success rate

**Load Pre-trained Models**

Pre-trained models are available in `uploads/`:
- `Q-Learning-load.json`
- `SARSA-load.json`

The code will automatically load these models when `LOAD_DATA_FLAG = True` in `uav.py`.

## 💻 Installation

### Python Requirements

For **AoIEnergyUAVTraOpt**:

```bash
pip install numpy scipy matplotlib scikit-learn
```

Required packages:
- `numpy`: Numerical computations
- `scipy`: Optimization (scipy.optimize.minimize)
- `matplotlib`: Figure generation
- `scipy.io`: MATLAB file reading (.mat files)

For **ML-Based-UAV-Trajectory-Optimization**:

```bash
pip install -r ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems/requirements.txt
```

Essential packages:
- `numpy`
- `pandas` (for comparison script)
- `matplotlib` (for plotting)
- `pygame` (for visualization)
- `shapely` (for geometric calculations)

**Recommended Python version**: Python 3.9.20 or higher

### MATLAB Requirements (for AoIEnergyUAVTraOpt)

- MATLAB R2018b or later
- **CVX** (Convex Optimization Toolbox)
  - Download: http://cvxr.com/cvx/
  - Installation: Extract to a folder and run `cvx_setup.m` in MATLAB
- **MOSEK** (recommended) or SDPT3/SeDuMi

See `AoIEnergyUAVTraOpt/INSTRUCTIONS.md` for detailed MATLAB installation instructions.

## 🚀 Usage

### AoIEnergyUAVTraOpt Project

#### Python Scripts

```bash
cd AoIEnergyUAVTraOpt

# Generate all figures
python generate_figure2_standalone.py    # Single and multi-sensor trajectories
python generate_figure4_standalone.py    # Multi-scenario comparison
python generate_closed_loop_scenarios.py # Closed-loop scenarios
python generate_figure5_standalone.py    # Convergence analysis
python generate_figure7_standalone.py    # Quantitative comparison

# Run analyses
python analyze_multi_sensor_scenarios.py      # Multi-sensor analysis
python analyze_closed_loop_scenarios_p9.py    # Closed-loop analysis
```

#### MATLAB Scripts

```matlab
cd AoIEnergyUAVTraOpt

% Single-sensor optimization
SCADemo

% Multiple scenarios
run_scenarios
```

### ML-Based-UAV-Trajectory-Optimization Project

```bash
cd ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems

# Train an algorithm (modify uav.py to choose the algorithm)
python uav.py

# Compare all algorithms
python compare_algorithms.py

# Visualize best trajectories
python visualize_the_best_trajectory.py
```

## 📈 Results and Analysis

### Performance Metrics

#### AoIEnergyUAVTraOpt

Analysis scripts calculate:
- **Distance (m)**: Total trajectory distance
- **Time (s)**: Mission time (flight time + data collection time)
- **Energy (J)**: Total energy consumption (complete P9 model)
- **AoI (s)**: Age of Information contribution
- **P9 Objective**: Weighted combination (λ·AoI + (1-λ)·Energy)

#### Key Results - Mathematical Optimization

1. **Multi-Sensor Configurations** (λ = 0.5):
   - Best: Square (Objective: 558.73)
   - Second: Random (Objective: 559.11)
   - Circle/Hexagon: 720.89 (tied)

2. **Closed-Loop Scenarios**:
   - Energy increases with communication radius (validates theoretical model)
   - Random configuration benefits more from increased radius
   - Trade-off between time/distance and energy consumption

3. **Generated Tables**:
   - **Table 2**: Multi-sensor configuration comparison
   - **Table 3**: Closed-loop scenario comparison

#### ML-Based-UAV-Trajectory-Optimization

KPI metrics include:
- **Learning curves**: Reward evolution over episodes
- **Average flight time**: Trajectory efficiency
- **Average reward**: Overall performance
- **Min-max reward range**: Algorithm stability
- **Success rate**: Percentage of successful missions

#### Key Results - Reinforcement Learning

1. **Q-Learning**:
   - Higher average reward
   - Faster convergence
   - High success rate (>90%)

2. **SARSA**:
   - More robust to hyperparameter variations
   - More stable on-policy approach
   - High success rate (>90%)

3. **Observations**:
   - Both algorithms effectively learn obstacle avoidance
   - Optimal positioning in the median region between sensors
   - Both algorithms decide the optimal time to return to base

## 📚 References

### Scientific Papers

1. **Liao et al. (2022)** - Base for mathematical optimization:
   - Y. Liao and V. Friderikos, "Energy and Age Pareto Optimal Trajectories in UAV-assisted Wireless Data Collection," IEEE Transactions on Vehicular Technology, vol. 71, no. 8, Aug. 2022.

2. **Bayerlein et al. (2018)** - Base for reinforcement learning:
   - H. Bayerlein, P. De Kerret and D. Gesbert, "Trajectory Optimization for Autonomous Flying Base Station via Reinforcement Learning," IEEE 19th International Workshop on Signal Processing Advances in Wireless Communications (SPAWC), 2018, pp. 1-5.

### Code Repositories

- [Original P9 Implementation](https://github.com/Yuanliaoo/AoIEnergyUAVTraOpt.git)
- [ML-Based UAV Trajectory Optimization](https://github.com/benselloum-nizar/ML-Based-UAV-Trajectory-Optimization-in-Monitoring-Systems)
- [UAV Trajectory Optimization (cfoh)](https://github.com/cfoh/UAV-Trajectory-Optimization)

### Main Contributions

1. **P9 Framework Extension**:
   - Multi-sensor scenarios with different spatial configurations
   - Closed-loop trajectory scenarios
   - Complete P9 model implementation in Python
   - Bézier curve smoothing

2. **Reinforcement Learning Framework**:
   - Q-Learning and SARSA implementations
   - Comprehensive performance analysis
   - Hyperparameter sensitivity study
   - Adaptation for sensor nodes (SN)

3. **Quantitative Analysis**:
   - Performance comparison tables
   - Theoretical justification (mathematical proof)
   - Validation of energy-radius relationship

## ⚙️ Configuration

### Key Parameters - AoIEnergyUAVTraOpt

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

### Parameters - ML-Based-UAV-Trajectory-Optimization

**Scenario**:
- Grid: 15×15 cells
- Area: 1600×1600 meters
- UAV altitude: 40 meters
- Thermal noise: -174 dBm per Hz
- Mission duration: 50 time steps

**Reward**:
- Based on minimum communication rate: `reward = min(r1, r2)`
- Penalties for early/late return
- Penalty if failed to return to base

## 📝 Important Notes

- All trajectories in AoIEnergyUAVTraOpt use P9 optimization with Bézier smoothing
- Energy calculations use the complete rotary-wing UAV propulsion model
- Time includes both flight time and data collection time
- Communication rate follows Shannon capacity with NLOS attenuation (RL)
- All figures are generated with consistent viewing areas for comparison
- Both projects are complementary: mathematical optimization for static scenarios, RL for dynamic environments

## 👥 Authors

- **Marouane Bahhou**
- **Nizar Benselloum**
- **Supervisor**: Dr. Mustapha Benjillali

## 📄 License

See original repositories for license information.

---

## 🔄 Complementarity of Approaches

The two projects present complementary approaches for UAV trajectory optimization:

- **Mathematical Optimization (AoIEnergyUAVTraOpt)**: Ideal for scenarios with known parameters, detailed energy models, and requiring guaranteed optimal solutions. Excellent for theoretical analysis and performance comparisons.

- **Reinforcement Learning (ML-Based-UAV-Trajectory-Optimization)**: Suitable for dynamic environments with obstacles, variable communication conditions, and requiring real-time adaptation. Excellent for practical scenarios with uncertainties.

Together, these two approaches offer a comprehensive view of UAV trajectory optimization methods, covering both theoretical and practical aspects of research in this field.
