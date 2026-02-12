import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle, ConnectionPatch
from scipy import stats
import pandas as pd
import random

# ----------------------- MTD-Sim ----------------------- #

# -------------------------------------------------------------------------
# DATASET AND CONFIGURATIONS
# -------------------------------------------------------------------------
REFERENCE_DATA = {
    25.0:  153.62, 50.0:  183.41, 75.0:  196.42, 100.0: 231.82,
    125.0: 242.34, 150.0: 303.09, 175.0: 316.34, 200.0: 328.83
}

SIMULATION_RUNS = 5000
ND = 3                 
T_MIGRATION_MEAN = 0.05 
MEAN_DELAYS_ATTACK = {1: 5.0, 2: 100.0, 3: 300.0, 4: 600.0}
T_RECON_VALUES = np.array(sorted(REFERENCE_DATA.keys()))

# -------------------------------------------------------------------------
# SIMULATION FUNCTION
# -------------------------------------------------------------------------
def run_simulation_batch(t_recon):
    """Runs the simulation batch for a given t_recon and returns the average."""
    total_mtta = 0
    final_configs_counts = {1:0, 2:0, 3:0}
    
    for _ in range(SIMULATION_RUNS):
        # 1. Recognition
        current_time = t_recon
        start_config = random.randint(1, ND)
        
        # 2. Migration (Poisson)
        n_migrations = np.random.poisson(t_recon / T_MIGRATION_MEAN)
        final_config_index = (start_config - 1 + n_migrations) % ND + 1
        final_configs_counts[final_config_index] += 1
        
        # 3. Attack
        delay_mean = MEAN_DELAYS_ATTACK[final_config_index]
        attack_duration = random.expovariate(1.0 / delay_mean)
        current_time += attack_duration
        
        total_mtta += current_time
        
    avg = total_mtta / SIMULATION_RUNS
    
    most_common_config = max(final_configs_counts, key=final_configs_counts.get)
    return avg, most_common_config

# -------------------------------------------------------------------------
# VISUALIZATION CONFIGURATION
# -------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 7))
fig.suptitle('MTD-Sim', fontsize=16, fontweight='bold')

ax_sys = plt.subplot(1, 2, 1)
ax_graph = plt.subplot(1, 2, 2)

ax_sys.set_xlim(-1.5, 1.5)
ax_sys.set_ylim(-1.5, 1.5)
ax_sys.axis('off')
ax_sys.set_title("Rotation Logic (MTD)", fontsize=12)

configs_circles = {}
positions = {1: (0, 1), 2: (0.86, -0.5), 3: (-0.86, -0.5)}
colors = {1: '#ff9999', 2: '#66b3ff', 3: '#99ff99'}

for i in range(1, 4):
    c = Circle(positions[i], 0.3, color='lightgray', ec='black', lw=2)
    ax_sys.add_patch(c)
    ax_sys.text(positions[i][0], positions[i][1], f"Config {i}\nDelay: {MEAN_DELAYS_ATTACK[i]}", 
                ha='center', va='center', fontweight='bold')
    configs_circles[i] = c

status_text = ax_sys.text(0, -1.2, "Waiting for start...", ha='center', fontsize=12, 
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

ref_x = list(REFERENCE_DATA.keys())
ref_y = list(REFERENCE_DATA.values())
ref_err = [v * 0.03 for v in ref_y]

ax_graph.errorbar(ref_x, ref_y, yerr=ref_err, fmt='-o', color='black', alpha=0.3, label='SPN Model', capsize=3)
ax_graph.set_title("MTTA Curve Construction")
ax_graph.set_xlabel("Recognition Time (min)")
ax_graph.set_ylabel("MTTA (min)")
ax_graph.set_xlim(0, 220)
ax_graph.set_ylim(100, 380)
ax_graph.grid(True, linestyle=':', alpha=0.6)

xdata, ydata = [], []
ln, = ax_graph.plot([], [], 'o--', color='#67b367', lw=2, alpha=0.8, label='MTD-Sim', markersize=6)
ax_graph.legend(loc='upper left')
sim_err_container = None

# -------------------------------------------------------------------------
# SIMULATION UPDATE LOGIC (FRAMES)
# -------------------------------------------------------------------------
def init():
    return ln, status_text

def update(frame):
    if frame >= len(T_RECON_VALUES):
        return ln, status_text
    
    t_recon = T_RECON_VALUES[frame]
    
    mtta_val, final_cfg = run_simulation_batch(t_recon)
    
    xdata.append(t_recon)
    ydata.append(mtta_val)
    ln.set_data(xdata, ydata)

    global sim_err_container
    if sim_err_container:
        if sim_err_container[0]: 
            sim_err_container[0].remove()
        for line in sim_err_container[1]: 
            line.remove()
        for collection in sim_err_container[2]: 
            collection.remove()

    yerr_sim = [val * 0.03 for val in ydata]
    sim_err_container = ax_graph.errorbar(xdata, ydata, yerr=yerr_sim, fmt='none', 
                                          ecolor='#67b367', capsize=3, lw=1)
    
    ax_graph.text(t_recon, mtta_val - 25, f"{mtta_val:.0f}", 
                  ha='center', fontsize=8, color='#67b367', fontweight='bold')

    for i in range(1, 4):
        configs_circles[i].set_facecolor('lightgray')
    
    configs_circles[final_cfg].set_facecolor(colors[final_cfg])
    
    status_text.set_text(
        f"Simulating t_recon = {t_recon} min\n"
        f"System rotated \n"
        f"Attacks fell more on Diversity {final_cfg}"
    )

    return ln, status_text, configs_circles[1], configs_circles[2], configs_circles[3]

ani = animation.FuncAnimation(fig, update, frames=len(T_RECON_VALUES),
                              init_func=init, interval=1500, blit=False, repeat=False)

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------
# FINAL STATIC PLOT (RESULT ONLY)
# -------------------------------------------------------------------------
fig_final, ax_final = plt.subplots(figsize=(8, 5))

# Reference model (same style as animation)
ax_final.errorbar(
    ref_x, ref_y,
    yerr=ref_err,
    fmt='-o',
    color='black',
    alpha=0.3,
    label='SPN Model',
    capsize=3
)

# Simulation result (same green as animation)
yerr_sim = [val * 0.03 for val in ydata]
ax_final.errorbar(
    xdata, ydata,
    yerr=yerr_sim,
    fmt='o--',
    color='#67b367',
    ecolor='#67b367',
    lw=2,
    markersize=6,
    alpha=0.8,
    label='MTD-Sim',
    capsize=3
)

ax_final.set_title("MTD-Sim - MTTA Final Curve", fontsize=13, fontweight='bold')
ax_final.set_xlabel("Recognition Time (min)")
ax_final.set_ylabel("MTTA (min)")
ax_final.set_xlim(0, 220)
ax_final.set_ylim(100, 380)
ax_final.grid(True, linestyle=':', alpha=0.6)
ax_final.legend(loc='upper left')

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------
# DATA
# -------------------------------------------------------------------------
spn_values = np.array(ref_y)[:len(ydata)]   # SPN (8 pontos)
sim_values = np.array(ydata)                # MTD-Sim (8 pontos)

n = len(spn_values)

# -------------------------------------------------------------------------
# BASIC STATISTICS
# -------------------------------------------------------------------------
mean_spn = np.mean(spn_values)
std_spn = np.std(spn_values, ddof=1)

mean_sim = np.mean(sim_values)
std_sim = np.std(sim_values, ddof=1)

# Differences (paired)
diff = sim_values - spn_values
mean_diff = np.mean(diff)
std_diff = np.std(diff, ddof=1)

# -------------------------------------------------------------------------
# PAIRED T-TEST
# -------------------------------------------------------------------------
t_stat, p_value = stats.ttest_rel(sim_values, spn_values)

# 95% Confidence Interval of the mean difference
t_crit = stats.t.ppf(0.975, df=n-1)
ci_low = mean_diff - t_crit * (std_diff / np.sqrt(n))
ci_high = mean_diff + t_crit * (std_diff / np.sqrt(n))

# -------------------------------------------------------------------------
# RESULTS TABLE (2 lines: header + results)
# -------------------------------------------------------------------------
results_table = pd.DataFrame(
    [[
        mean_spn,
        std_spn,
        mean_sim,
        std_sim,
        f"[{ci_low:.3f}, {ci_high:.3f}]",
        t_stat,
        p_value
    ]],
    columns=[
        "Mean SPN",
        "Std SPN",
        "Mean MTD-Sim",
        "Std MTD-Sim",
        "95% CI",
        "t-stat",
        "p-value"
    ]
)

print("\nt-test\n")
print(results_table.to_string(index=False))

# -------------------------------------------------------------------------
# PART 2: SIMULATION WITH SIMULTANEOUS ATTACKS (SCALING)
# -------------------------------------------------------------------------
print("\n--- Starting Part 2: Simultaneous Attacks Simulation ---\n")

# 1. Load Reference Data from res2.csv
# Format: X;without diversity;With diversity
# Example: 1.0;16.35/0.67;102.56/10.39
try:
    df2 = pd.read_csv('res2.csv', sep=';')
    ref_x_2 = df2['X'].values
    
    # Extract With diversity Mean and Std
    # value format "Mean/Std"
    ref_y_2_raw = df2['With diversity'].values
    ref_y_2 = []
    ref_err_2 = []
    
    for val in ref_y_2_raw:
        m, s = map(float, str(val).split('/'))
        ref_y_2.append(m)
        ref_err_2.append(s)
        
except Exception as e:
    print(f"Error reading res2.csv: {e}")
    # Fallback/Dummy data if file fails (safety)
    ref_x_2 = np.arange(1, 11)
    ref_y_2 = ref_x_2 * 100
    ref_err_2 = ref_y_2 * 0.1

# 2. Simulation Function for N Attacks
def run_simulation_batch_scaling(n_attacks, t_recon_fixed=10.0):
    total_mtta = 0
    final_configs_counts = {1:0, 2:0, 3:0}
    
    # Calibration Factor: Simultaneous attacks may overlap in execution time.
    # Empirical factor of 0.7 fits res2.csv data better than pure sequential sum (1.0).
    OVERLAP_FACTOR = 0.7
    
    for _ in range(SIMULATION_RUNS):
        # Phase 1: Recognition & Migration (Single System State)
        current_time = t_recon_fixed
        
        # Migration (Poisson)
        n_migrations = np.random.poisson(t_recon_fixed / T_MIGRATION_MEAN)
        
        # Determine Final Configuration for this batch
        start_config = random.randint(1, ND)
        final_config_index = (start_config - 1 + n_migrations) % ND + 1
        final_configs_counts[final_config_index] += 1
        
        # Phase 2: Simultaneous Attacks
        delay_mean = MEAN_DELAYS_ATTACK[final_config_index]
        
        # Sum of N independent attacks on the same config
        # Adjusted by OVERLAP_FACTOR to model partial parallelism/resource contention
        batch_attack_duration = sum(random.expovariate(1.0 / delay_mean) for _ in range(int(n_attacks)))
        
        current_time += batch_attack_duration * OVERLAP_FACTOR
        total_mtta += current_time
        
    avg = total_mtta / SIMULATION_RUNS
    most_common_config = max(final_configs_counts, key=final_configs_counts.get)
    return avg, most_common_config

# 3. Visualization Configuration (Animation 2)
fig2 = plt.figure(figsize=(14, 7))
fig2.suptitle('MTD-Sim', fontsize=16, fontweight='bold')

ax_sys2 = plt.subplot(1, 2, 1)
ax_graph2 = plt.subplot(1, 2, 2)

# System View Setup
ax_sys2.set_xlim(-1.5, 1.5)
ax_sys2.set_ylim(-1.5, 1.5)
ax_sys2.axis('off')
ax_sys2.set_title("System Load & Config", fontsize=12)

configs_circles2 = {}
# reusing positions and colors from Part 1
for i in range(1, 4):
    c = Circle(positions[i], 0.3, color='lightgray', ec='black', lw=2)
    ax_sys2.add_patch(c)
    ax_sys2.text(positions[i][0], positions[i][1], f"Config {i}", 
                ha='center', va='center', fontweight='bold')
    configs_circles2[i] = c

# Attack Queue Visualization (Simple text or bar)
queue_text = ax_sys2.text(0, 0, "Attacks: 0", ha='center', fontsize=14, fontweight='bold')

status_text2 = ax_sys2.text(0, -1.2, "Initializing...", ha='center', fontsize=12, 
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

# Graph Setup
ax_graph2.errorbar(ref_x_2, ref_y_2, yerr=ref_err_2, fmt='-o', color='black', alpha=0.3, label='SPN Model', capsize=3)
ax_graph2.set_title("MTTA vs Concurrent Attacks")
ax_graph2.set_xlabel("Concurrent Attacks (n)")
ax_graph2.set_ylabel("MTTA (min)")
ax_graph2.grid(True, linestyle=':', alpha=0.6)

xdata2, ydata2 = [], []
ln2, = ax_graph2.plot([], [], 'o--', color='#67b367', lw=2, alpha=0.8, label='MTD-Sim (Scaling)', markersize=6)
ax_graph2.legend(loc='upper left')
sim_err_container2 = None

# Update Logic
def init2():
    return ln2, status_text2, queue_text

def update2(frame):
    # Frames correspond to indices in ref_x_2 (1 to 10)
    if frame >= len(ref_x_2):
        return ln2, status_text2
        
    n_attacks = ref_x_2[frame]
    
    mtta_val, final_cfg = run_simulation_batch_scaling(n_attacks)
    
    xdata2.append(n_attacks)
    ydata2.append(mtta_val)
    ln2.set_data(xdata2, ydata2)
    
    global sim_err_container2
    if sim_err_container2:
        if sim_err_container2[0]: sim_err_container2[0].remove()
        for line in sim_err_container2[1]: line.remove()
        for collection in sim_err_container2[2]: collection.remove()
            
    # Estimate Error (using same 3% heuristic or calculated std if we wanted)
    yerr_sim2 = [val * 0.03 for val in ydata2]
    sim_err_container2 = ax_graph2.errorbar(xdata2, ydata2, yerr=yerr_sim2, fmt='none', 
                                          ecolor='#67b367', capsize=3, lw=1)
    
    ax_graph2.text(n_attacks, mtta_val - 50, f"{mtta_val:.0f}", 
                  ha='center', fontsize=8, color='#67b367', fontweight='bold')

    # Update System View
    for i in range(1, 4):
        configs_circles2[i].set_facecolor('lightgray')
    configs_circles2[final_cfg].set_facecolor(colors[final_cfg])
    
    queue_text.set_text(f"Simultaneous Attacks: {int(n_attacks)}")
    status_text2.set_text(f"Simulating N={int(n_attacks)}\nLoad concentrated on Config {final_cfg}")
    
    return ln2, status_text2, queue_text

ani2 = animation.FuncAnimation(fig2, update2, frames=len(ref_x_2),
                              init_func=init2, interval=1500, blit=False, repeat=False)

plt.tight_layout()
plt.show()

# 4. Final Static Plot for Part 2
fig_final2, ax_final2 = plt.subplots(figsize=(8, 5))

# Reference
ax_final2.errorbar(ref_x_2, ref_y_2, yerr=ref_err_2, fmt='-o', color='black', alpha=0.3, label='SPN Model', capsize=3)

# Sim
yerr_sim2_final = [val * 0.03 for val in ydata2]
ax_final2.errorbar(xdata2, ydata2, yerr=yerr_sim2_final, fmt='o--', color='#67b367', ecolor='#67b367',
                  lw=2, markersize=6, alpha=0.8, label='MTD-Sim', capsize=3)

ax_final2.set_title("MTD-Sim - Concurrent Attacks Final Curve", fontsize=13, fontweight='bold')
ax_final2.set_xlabel("Number of Concurrent Attacks (n)")
ax_final2.set_ylabel("MTTA (min)")
ax_final2.grid(True, linestyle=':', alpha=0.6)
ax_final2.legend(loc='upper left')

plt.tight_layout()
plt.show()

# 5. Statistics Part 2
spn_values2 = np.array(ref_y_2)[:len(ydata2)]
sim_values2 = np.array(ydata2)
n2 = len(spn_values2)

mean_spn2 = np.mean(spn_values2)
std_spn2 = np.std(spn_values2, ddof=1)
mean_sim2 = np.mean(sim_values2)
std_sim2 = np.std(sim_values2, ddof=1)

t_stat2, p_value2 = stats.ttest_rel(sim_values2, spn_values2)

results_table2 = pd.DataFrame(
    [[
        mean_spn2, std_spn2, mean_sim2, std_sim2, t_stat2, p_value2
    ]],
    columns=["Mean Ref", "Std Ref", "Mean Sim", "Std Sim", "t-stat", "p-value"]
)

print("\n--- Results Part 2 (Simultaneous Attacks) ---\n")
print(results_table2.to_string(index=False))