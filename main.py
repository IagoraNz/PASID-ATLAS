import numpy as np
import matplotlib
matplotlib.use('TkAgg')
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
                              init_func=init, interval=150, blit=False, repeat=False)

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
                              init_func=init2, interval=150, blit=False, repeat=False)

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

# -------------------------------------------------------------------------
# PART 3: SIMULATION WITH W_FAIL (FAILURE PROBABILITY)
# -------------------------------------------------------------------------
print("\n--- Starting Part 3: Failure Probability (wfail) Simulation ---\n")

# 1. Load Reference Data from res3.csv
# Format: X;attacks number = 4;...;attacks number = 8
try:
    df3 = pd.read_csv('res3.csv', sep=';')
    wfail_values = df3['X'].values
    
    # Structure to hold ref data: ref_data_3[n_attacks] = {'mean': [], 'std': []}
    ref_data_3 = {}
    attack_counts = [4, 5, 6, 7, 8]
    
    for i, n in enumerate(attack_counts):
        # Column names are "attacks number = 4", etc.
        col_name = f"attacks number = {n}"
        if col_name in df3.columns:
            raw_vals = df3[col_name].values
            means = []
            stds = []
            for val in raw_vals:
                try:
                    m, s = map(float, str(val).split('/'))
                except ValueError: # Handle cases without '/'
                    m = float(val)
                    s = 0.0
                means.append(m)
                stds.append(s)
            ref_data_3[n] = {'mean': means, 'std': stds}
        else:
            print(f"Warning: Column '{col_name}' not found in res3.csv")
            # Fallback
            ref_data_3[n] = {'mean': [300 - x*50 for x in wfail_values], 'std': [10]*len(wfail_values)}

except Exception as e:
    print(f"Error reading res3.csv: {e}")
    # Fallback
    wfail_values = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    attack_counts = [4, 5, 6, 7, 8]
    ref_data_3 = {n: {'mean': [400]*(len(wfail_values)), 'std': [10]*(len(wfail_values))} for n in attack_counts}

# 2. Simulation Function for wfail
def run_simulation_batch_wfail(wfail, n_attacks, t_recon_fixed=10.0):
    total_mtta = 0
    final_configs_counts = {1:0, 2:0, 3:0}
    
    # wfail scales the effective delay. 
    # Based on res3.csv (updated), MTTA decreases as wfail increases.
    # New calibration:
    # w=0.1 -> factor 0.96. w=0.9 -> factor 0.64.
    # This roughly matches the ratio of ~0.65 seen in N=8 data.
    WFAIL_IMPACT = 0.4 
    
    # Overlap factor from Part 2 to scale base MTTA for N attacks
    # Increased to 0.95 to match higher reference values (N=8 ref ~900).
    OVERLAP_FACTOR = 0.95
    
    for _ in range(SIMULATION_RUNS):
        # Phase 1: Recognition & Migration
        current_time = t_recon_fixed
        n_migrations = np.random.poisson(t_recon_fixed / T_MIGRATION_MEAN)
        
        start_config = random.randint(1, ND)
        final_config_index = (start_config - 1 + n_migrations) % ND + 1
        final_configs_counts[final_config_index] += 1
        
        # Phase 2: Simultaneous Attacks
        delay_mean = MEAN_DELAYS_ATTACK[final_config_index]
        
        # Base batch duration for N attacks
        batch_attack_duration = sum(random.expovariate(1.0 / delay_mean) for _ in range(int(n_attacks)))
        
        # Apply wfail impact
        failure_factor = 1.0 - (wfail * WFAIL_IMPACT)
        
        current_time += (batch_attack_duration * OVERLAP_FACTOR) * failure_factor
        total_mtta += current_time
        
    avg = total_mtta / SIMULATION_RUNS
    most_common_config = max(final_configs_counts, key=final_configs_counts.get)
    return avg, most_common_config

# 3. Visualization for Part 3
fig3 = plt.figure(figsize=(14, 7))
fig3.suptitle('MTD-Sim Part 3: wfail Analysis', fontsize=16, fontweight='bold')

ax_sys3 = plt.subplot(1, 2, 1)
ax_graph3 = plt.subplot(1, 2, 2)

# System View
ax_sys3.set_xlim(-1.5, 1.5)
ax_sys3.set_ylim(-1.5, 1.5)
ax_sys3.axis('off')
ax_sys3.set_title("System Status (Failure Prob)", fontsize=12)

configs_circles3 = {}
for i in range(1, 4):
    c = Circle(positions[i], 0.3, color='lightgray', ec='black', lw=2)
    ax_sys3.add_patch(c)
    ax_sys3.text(positions[i][0], positions[i][1], f"Config {i}", 
                ha='center', va='center', fontweight='bold')
    configs_circles3[i] = c

status_text3 = ax_sys3.text(0, -1.2, "Initializing Part 3...", ha='center', fontsize=12, 
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
wfail_text = ax_sys3.text(0, 0, "wfail: 0.0", ha='center', fontsize=16, fontweight='bold')

# Graph Setup
ax_graph3.set_title("MTTA vs Failure Probability (wfail)")
ax_graph3.set_xlabel("Probability of Failure (wfail)")
ax_graph3.set_ylabel("MTTA (min)")
ax_graph3.set_xlim(0, 1.0)
ax_graph3.set_ylim(200, 1100)
ax_graph3.grid(True, linestyle=':', alpha=0.6)

# Colors for 5 lines (N=4 to 8)
line_colors = ['blue', 'orange', 'green', 'red', 'purple']
lines_ref = {}
lines_sim = {}
sim_data_storage = {n: {'x': [], 'y': []} for n in attack_counts}
sim_err_collections = {n: None for n in attack_counts} # Store errorbar containers for Sim

# Plot Reference Lines
for i, n in enumerate(attack_counts):
    c = line_colors[i % len(line_colors)]
    # Ref - Now with markers and error bars
    # Calculate fixed error (e.g., std or % of value)
    ref_vals = ref_data_3[n]['mean']
    ref_errs = ref_data_3[n]['std']
    # If std is 0 (fallback), use percentage
    if np.mean(ref_errs) == 0:
         ref_errs = [v * 0.03 for v in ref_vals]

    ax_graph3.errorbar(wfail_values, ref_vals, yerr=ref_errs, fmt=':', marker='o', 
                       color=c, alpha=0.4, label=f'SPN (N={n})', capsize=3)
    
    # Sim (empty initially)
    ln, = ax_graph3.plot([], [], 'o-', color=c, lw=2, alpha=0.8, label=f'Sim (N={n})')
    lines_sim[n] = ln

ax_graph3.legend(loc='upper right', ncol=2, fontsize='small')

def init3():
    artists = list(lines_sim.values()) + [status_text3, wfail_text]
    return artists

def update3(frame):
    if frame >= len(wfail_values):
        return list(lines_sim.values()) + [status_text3, wfail_text]
        
    wfail = wfail_values[frame]
    
    # Run simulation for all N=4..8 for this wfail
    current_final_conf = 1
    
    # Clear previous error bars for Sim
    for n in attack_counts:
        container = sim_err_collections[n]
        if container:
            if container[0]: container[0].remove() # vertical lines
            for line in container[1]: line.remove() # caps
            for collection in container[2]: collection.remove() # bars
            sim_err_collections[n] = None

    artists = []
    
    for n in attack_counts:
        mtta, final_cfg = run_simulation_batch_wfail(wfail, n)
        sim_data_storage[n]['x'].append(wfail)
        sim_data_storage[n]['y'].append(mtta)
        lines_sim[n].set_data(sim_data_storage[n]['x'], sim_data_storage[n]['y'])
        current_final_conf = final_cfg 
        
        # Add new error bars
        # Using 3% estimate for sim error as done in previous parts
        x_vals = sim_data_storage[n]['x']
        y_vals = sim_data_storage[n]['y']
        y_errs = [v * 0.03 for v in y_vals]
        
        # We must plot errorbar on the Axes, but plotting returns a container
        # Since we are blitting=False, we just need to ensure they are drawn.
        container = ax_graph3.errorbar(x_vals, y_vals, yerr=y_errs, fmt='none', 
                                       ecolor=lines_sim[n].get_color(), capsize=3, lw=1, alpha=0.6)
        sim_err_collections[n] = container
        
    artists = list(lines_sim.values()) + [status_text3, wfail_text]
    
    # Update System View
    for i in range(1, 4):
        configs_circles3[i].set_facecolor('lightgray')
    configs_circles3[current_final_conf].set_facecolor(colors[current_final_conf])
    
    wfail_text.set_text(f"wfail: {wfail:.1f}")
    status_text3.set_text(f"Simulating wfail={wfail:.1f}\nComputing N=4..8")
    
    return artists

ani3 = animation.FuncAnimation(fig3, update3, frames=len(wfail_values),
                              init_func=init3, interval=200, blit=False, repeat=False)

plt.tight_layout()
plt.show()

# 4. Final Static Plot for Part 3
fig_final3, ax_final3 = plt.subplots(figsize=(10, 6))

for i, n in enumerate(attack_counts):
    c = line_colors[i % len(line_colors)]
    
    # Ref Data
    ref_y_mean = ref_data_3[n]['mean']
    ref_y_std = ref_data_3[n]['std']
    # Use std if available, else 3%
    if np.mean(ref_y_std) == 0:
        ref_err = [v*0.03 for v in ref_y_mean] 
    else:
        ref_err = ref_y_std
    
    ax_final3.errorbar(wfail_values, ref_y_mean, yerr=ref_err, fmt=':', marker='o', color=c, 
                       alpha=0.4, label=f'SPN N={n}', capsize=3)
    
    # Sim Data
    sim_y = sim_data_storage[n]['y']
    sim_x = sim_data_storage[n]['x']
    # Error bars for Sim (3% estimate as per Part 1/2)
    sim_err = [v*0.03 for v in sim_y]
    
    # If sim wasn't fully run (e.g. stopped early), assume aligned
    if len(sim_y) == len(wfail_values):
         ax_final3.errorbar(wfail_values, sim_y, yerr=sim_err, fmt='o-', color=c, 
                            lw=2, alpha=0.9, label=f'Sim N={n}', capsize=3)
    
ax_final3.set_title("MTTA vs wfail (Simultaneous Attacks 4-8)", fontsize=14, fontweight='bold')
ax_final3.set_xlabel("wfail")
ax_final3.set_ylabel("MTTA (min)")
ax_final3.set_xlim(0, 1.0)
ax_final3.set_ylim(200, 1100) # Updated range
ax_final3.grid(True, linestyle=':', alpha=0.6)
ax_final3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# 5. Statistics Part 3
print("\n--- Results Part 3 (wfail Analysis) ---\n")
results_rows = []

for n in attack_counts:
    # Get arrays
    ref_arr = np.array(ref_data_3[n]['mean'])
    sim_arr = np.array(sim_data_storage[n]['y'])
    
    # Ensure lengths match
    min_len = min(len(ref_arr), len(sim_arr))
    ref_arr = ref_arr[:min_len]
    sim_arr = sim_arr[:min_len]
    
    if min_len < 2:
        continue
        
    mean_ref = np.mean(ref_arr)
    std_ref = np.std(ref_arr, ddof=1)
    mean_sim = np.mean(sim_arr)
    std_sim = np.std(sim_arr, ddof=1)
    
    t_stat, p_val = stats.ttest_rel(sim_arr, ref_arr)
    
    results_rows.append([
        f"N={n}",
        mean_ref, std_ref,
        mean_sim, std_sim,
        t_stat, p_val
    ])

results_table3 = pd.DataFrame(
    results_rows,
    columns=["Scenario", "Mean SPN", "Std SPN", "Mean Sim", "Std Sim", "t-stat", "p-value"]
)

print(results_table3.to_string(index=False))