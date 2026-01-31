import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle, ConnectionPatch
import random

# ----------------------- MTD-ATLAS: Adaptive Target Layering Analysis Simulator ----------------------- #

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
fig.suptitle('MTD-ATLAS: Adaptive Target Layering Analysis Simulator', fontsize=16, fontweight='bold')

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

ax_graph.errorbar(ref_x, ref_y, yerr=ref_err, fmt='-o', color='black', alpha=0.3, label='Modelo SPN (Ref)', capsize=3)
ax_graph.set_title("MTTA Curve Construction")
ax_graph.set_xlabel("Recognition Time (min)")
ax_graph.set_ylabel("MTTA (min)")
ax_graph.set_xlim(0, 220)
ax_graph.set_ylim(100, 380)
ax_graph.grid(True, linestyle=':', alpha=0.6)

xdata, ydata = [], []
ln, = ax_graph.plot([], [], 'o--', color='#67b367', lw=2, alpha=0.8, label='MTD-ATLAS', markersize=6)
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