# 🛡️ MTD-ATLAS: Adaptive Target Layering Analysis Simulator

![Project Status](https://img.shields.io/badge/Status-Functional-green)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

This repository contains the implementation of **ATLAS (Adaptive Target Layering Analysis Simulator)**, a simulation tool designed to analyze the effectiveness of Moving Target Defense (MTD) strategies in cybersecurity.

## 📄 About the Project

The main objective of this project is to simulate and analyze the **Mean Time To Attack (MTTA)** in systems that use adaptive configuration rotation. The simulator allows visualizing how the **Reconnaissance Time** influences the probability of successful attacks and system resilience.

The project compares agent-based simulation results with analytical reference data (SPN Model), enabling validation of rotation strategies.

### 🎯 Specific Objectives
- Simulate attack and defense scenarios in dynamic environments.
- Analyze the impact of reconnaissance time (`t_recon`) on MTTA.
- Compare simulation results (**ATLAS Simulation**) with theoretical models (**SPN Model**).
- Visualize configuration rotation logic and MTTA curve construction in real-time.

## 📊 Data and Simulation

The simulator generates synthetic data based on probabilistic distributions:
- **Migration:** Poisson Distribution.
- **Attack:** Exponential Distribution.

The `MTTA.csv` file stores tabulated data comparing scenarios with and without diversity.

**Key Parameters:**
- **Runs:** 5000 iterations per batch.
- **Configurations (ND):** 3 types of system configurations.
- **Mean Migration Time:** 0.05.

## 🛠️ Technologies Used

The project was developed in **Python**. The main libraries are:

- **Numpy**: Numerical calculations and random number generation.
- **Matplotlib**: Data visualization and real-time simulation animation.

## 🚀 How to Run

### Prerequisites
Ensure you have Python installed.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/PASID-ATLAS.git
   cd PASID-ATLAS
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the simulation:
   ```bash
   python main.py
   ```

## 📈 Results

Running the script generates an animated graphical interface containing:
1. **Rotation Logic (MTD):** Visualization of system states and the active configuration.
2. **MTTA Curve Construction:** Comparative graph between the SPN Model (Ref) and ATLAS Simulation in real-time.

The simulator calculates the average MTTA for different reconnaissance times, demonstrating the effectiveness of the diversity strategy.

## 📂 Repository Structure

```
📂PASID-ATLAS/
├── 🐍 main.py              # Main ATLAS simulation script
├── 📊 MTTA.csv             # Output/Reference data file
├── 📄 requirements.txt     # Project dependencies list
├── 📝 LICENSE              # Usage license
└── 📄 README.md            # Project documentation
```

## ⚠️ Important Notices

> [!NOTE]
> **Academic Simulation:** This project is a simulation for research and analysis of cybersecurity concepts (MTD).

> [!CAUTION]
> **Resource Usage:** The simulation executes thousands of iterations (`SIMULATION_RUNS = 5000`) and generates real-time animations, which may consume considerable CPU resources.

## 📝 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.
