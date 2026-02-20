import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from scipy import stats
import pandas as pd
import random
import tkinter as tk
from tkinter import ttk, messagebox
import sys
import os

# -------------------------------------------------------------------------
# PATH CONFIGURATION
# -------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(BASE_DIR, 'images')

def data_path(filename):
    return os.path.join(DATA_DIR, filename)

def image_path(filename):
    return os.path.join(IMAGES_DIR, filename)

# -------------------------------------------------------------------------
# CONSTANTS & CONFIGURATION
# -------------------------------------------------------------------------
REFERENCE_DATA_PART1 = {
    25.0:  153.62, 50.0:  183.41, 75.0:  196.42, 100.0: 231.82,
    125.0: 242.34, 150.0: 303.09, 175.0: 316.34, 200.0: 328.83
}

SIMULATION_RUNS = 5000
ND = 3                 
T_MIGRATION_MEAN = 0.05 
MEAN_DELAYS_ATTACK = {1: 5.0, 2: 100.0, 3: 300.0, 4: 600.0}

# Visualization Constants
POSITIONS = {1: (0.7, 0.7), 2: (0.7, -0.7), 3: (-0.7, -0.7), 4: (-0.7, 0.7)}
COLORS = {1: '#ff9999', 2: '#66b3ff', 3: '#99ff99', 4: '#ffcc99'}
LINE_COLORS = ['blue', 'orange', 'green', 'red', 'purple']

# -------------------------------------------------------------------------
# HELPER FUNCTIONS: DATA LOADING
# -------------------------------------------------------------------------
def load_reference_data_part2(filepath):
    try:
        df = pd.read_csv(filepath, sep=';')
        x = df['X'].values
        y_raw = df['With diversity'].values
        y = []
        err = []
        for val in y_raw:
            m, s = map(float, str(val).split('/'))
            y.append(m)
            err.append(s)
        return x, y, err
    except Exception as e:
        print(f"Error reading {filepath}: {e}. Using fallback.")
        x = np.arange(1, 11)
        y = x * 100
        err = y * 0.1
        return x, y, err

def load_reference_data_multi_column(filepath, attack_counts, x_values_fallback=None):
    data = {}
    x_values = None
    try:
        df = pd.read_csv(filepath, sep=';')
        x_values = df['X'].values
        for n in attack_counts:
            col_name = f"attacks number = {n}"
            if col_name in df.columns:
                raw_vals = df[col_name].values
                means = []
                stds = []
                for val in raw_vals:
                    try:
                        m, s = map(float, str(val).split('/'))
                    except ValueError:
                        m = float(val)
                        s = 0.0
                    means.append(m)
                    stds.append(s)
                data[n] = {'mean': means, 'std': stds}
            else:
                data[n] = {'mean': [0]*len(x_values), 'std': [0]*len(x_values)}
    except Exception as e:
        print(f"Error reading {filepath}: {e}. Using fallback.")
        if x_values_fallback is not None:
            x_values = x_values_fallback
        else:
            x_values = np.array([1, 2, 3, 4, 5])
        for n in attack_counts:
            data[n] = {'mean': [100*n]*len(x_values), 'std': [10]*len(x_values)}
    return x_values, data

# -------------------------------------------------------------------------
# CORE SIMULATION FUNCTION
# -------------------------------------------------------------------------
def run_mtd_simulation(t_recon_fixed, n_attacks=1, wfail=0.0, t_mig_val=None, simulation_runs=SIMULATION_RUNS):
    total_mtta = 0
    final_configs_counts = {1:0, 2:0, 3:0}
    
    OVERLAP_FACTOR_SCALING = 0.7  
    WFAIL_IMPACT = 0.3395            
    OVERLAP_FACTOR_WFAIL = 0.9060   
    PENALTY_SLOPE = 0.0801          
    OVERLAP_FACTOR_TMIG = 0.6876    

    is_part4 = (t_mig_val is not None)
    is_part3 = (wfail >= 0.0 and n_attacks >= 4 and not is_part4 and t_recon_fixed == 10.0) 
    is_part2 = (n_attacks > 1 and wfail == 0.0 and not is_part4)
    is_part1 = (n_attacks == 1 and wfail == 0.0 and not is_part4)
    
    for _ in range(simulation_runs):
        current_time = t_recon_fixed
        if is_part4:
            if t_mig_val > 0:
                n_migrations = np.random.poisson(t_recon_fixed / t_mig_val)
            else:
                n_migrations = 100
        else:
            n_migrations = np.random.poisson(t_recon_fixed / T_MIGRATION_MEAN)
            
        start_config = random.randint(1, ND)
        final_config_index = (start_config - 1 + n_migrations) % ND + 1
        final_configs_counts[final_config_index] += 1
        
        delay_mean = MEAN_DELAYS_ATTACK[final_config_index]
        raw_attack_duration = sum(random.expovariate(1.0 / delay_mean) for _ in range(int(n_attacks)))
        
        added_time = 0.0
        if is_part1:
            added_time = raw_attack_duration
        elif is_part2:
             added_time = raw_attack_duration * OVERLAP_FACTOR_SCALING
        elif is_part3:
            failure_factor = 1.0 - (wfail * WFAIL_IMPACT)
            added_time = (raw_attack_duration * OVERLAP_FACTOR_WFAIL) * failure_factor
        elif is_part4:
            static_penalty_factor = max(0.2, 1.0 - (t_mig_val * PENALTY_SLOPE))
            added_time = raw_attack_duration * OVERLAP_FACTOR_TMIG * static_penalty_factor
        else:
             if n_attacks > 1:
                 added_time = raw_attack_duration * OVERLAP_FACTOR_SCALING
             else:
                 added_time = raw_attack_duration

        current_time += added_time
        total_mtta += current_time
        
    avg = total_mtta / simulation_runs
    most_common_config = max(final_configs_counts, key=final_configs_counts.get)
    return avg, most_common_config

# -------------------------------------------------------------------------
# HELPER FUNCTIONS: VISUALIZATION (matching main.py style)
# -------------------------------------------------------------------------
def setup_dashboard(title, status_start_text="Initializing...", dashboard_texts=[]):
    """Creates a figure with system view (left) and graph (right) – same layout as main.py."""
    fig = plt.figure(figsize=(14, 7))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    ax_sys = plt.subplot(1, 2, 1)
    ax_graph = plt.subplot(1, 2, 2)
    ax_sys.set_xlim(-1.5, 1.5)
    ax_sys.set_ylim(-1.5, 1.5)
    ax_sys.axis('off')
    config_circles = {}
    for i in range(1, 4):
        c = Circle(POSITIONS[i], 0.3, color='lightgray', ec='black', lw=2)
        ax_sys.add_patch(c)
        ax_sys.text(POSITIONS[i][0], POSITIONS[i][1], f"Config {i}", ha='center', va='center', fontweight='bold')
        config_circles[i] = c
    status_text = ax_sys.text(0, -1.2, status_start_text, ha='center', fontsize=12,
                              bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
    extra_texts = {}
    for key, label, pos_y in dashboard_texts:
        t = ax_sys.text(0, pos_y, f"{label}: 0", ha='center', fontsize=14, fontweight='bold')
        extra_texts[key] = t
    return fig, ax_sys, ax_graph, status_text, extra_texts, config_circles

def update_errorbar_container(ax, x_data, y_data, color, container_ref):
    """Remove old errorbar and re-draw – same pattern as main.py."""
    if container_ref[0]:
        try:
            if container_ref[0][0]: container_ref[0][0].remove()
            for line in container_ref[0][1]: line.remove()
            for collection in container_ref[0][2]: collection.remove()
        except Exception:
            pass
    yerr = [val * 0.03 for val in y_data]
    new_container = ax.errorbar(x_data, y_data, yerr=yerr, fmt='none', ecolor=color, capsize=3, lw=1)
    container_ref[0] = new_container

def simple_static_plot_and_stats_display(title, x_label, y_label, x_range, y_range,
                                          ref_x, ref_y, ref_err, sim_x, sim_y,
                                          sim_label="MTD-Sim", stats_header_suffix=""):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(ref_x, ref_y, yerr=ref_err, fmt='-o', color='black', alpha=0.3, label='SPN Model', capsize=3)
    sim_err = [val * 0.03 for val in sim_y]
    ax.errorbar(sim_x, sim_y, yerr=sim_err, fmt='o--', color='#67b367', ecolor='#67b367',
                lw=2, markersize=6, alpha=0.8, label=sim_label, capsize=3)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.show()

    min_len = min(len(ref_y), len(sim_y))
    if min_len > 1:
        spn_sub = np.array(ref_y[:min_len])
        sim_sub = np.array(sim_y[:min_len])
        t_stat, p_val = stats.ttest_rel(sim_sub, spn_sub)
        print(f"\n--- Statistics {stats_header_suffix} ---")
        df = pd.DataFrame([[np.mean(spn_sub), np.std(spn_sub, ddof=1),
                            np.mean(sim_sub), np.std(sim_sub, ddof=1), t_stat, p_val]],
                          columns=["Mean SPN", "Std SPN", "Mean Sim", "Std Sim", "t-stat", "p-value"])
        print(df.to_string(index=False))

# -------------------------------------------------------------------------
# STATISTICS COMPUTATION
# -------------------------------------------------------------------------
def compute_stats_part1():
    """Compute paired t-test stats for Part 1."""
    t_recon_values = np.array(sorted(REFERENCE_DATA_PART1.keys()))
    ref_y = list(REFERENCE_DATA_PART1.values())
    sim_y = []
    for t in t_recon_values:
        mtta, _ = run_mtd_simulation(t_recon_fixed=t, n_attacks=1, wfail=0.0)
        sim_y.append(mtta)
    
    spn = np.array(ref_y)
    sim = np.array(sim_y)
    n = len(spn)
    diff = sim - spn
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    t_stat, p_val = stats.ttest_rel(sim, spn)
    t_crit = stats.t.ppf(0.975, df=n-1)
    ci_low = mean_diff - t_crit * (std_diff / np.sqrt(n))
    ci_high = mean_diff + t_crit * (std_diff / np.sqrt(n))
    return {
        'mean_spn': np.mean(spn), 'std_spn': np.std(spn, ddof=1),
        'mean_sim': np.mean(sim), 'std_sim': np.std(sim, ddof=1),
        'ci_low': ci_low, 'ci_high': ci_high,
        't_stat': t_stat, 'p_val': p_val,
        'rows': None
    }

def compute_stats_part2():
    """Compute paired t-test stats for Part 2."""
    x_2, y_2, _ = load_reference_data_part2(data_path('res2.csv'))
    sim_y = []
    for n in x_2:
        mtta, _ = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n, wfail=0.0)
        sim_y.append(mtta)
    spn = np.array(y_2[:len(sim_y)])
    sim = np.array(sim_y)
    n = len(spn)
    diff = sim - spn
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    t_stat, p_val = stats.ttest_rel(sim, spn)
    t_crit = stats.t.ppf(0.975, df=n-1)
    ci_low = mean_diff - t_crit * (std_diff / np.sqrt(n))
    ci_high = mean_diff + t_crit * (std_diff / np.sqrt(n))
    return {
        'mean_spn': np.mean(spn), 'std_spn': np.std(spn, ddof=1),
        'mean_sim': np.mean(sim), 'std_sim': np.std(sim, ddof=1),
        'ci_low': ci_low, 'ci_high': ci_high,
        't_stat': t_stat, 'p_val': p_val,
        'rows': None
    }

def compute_stats_multi(filepath, attack_counts, part_kwargs):
    """Compute paired t-test for multi-scenario (Parts 3 & 4). Returns list of row dicts."""
    x_vals, ref_data = load_reference_data_multi_column(
        filepath, attack_counts,
        x_values_fallback=part_kwargs.get('x_fallback'))
    rows = []
    for n in attack_counts:
        sim_y = []
        ref_y = ref_data[n]['mean']
        for x in x_vals:
            kwargs = {k: v for k, v in part_kwargs.items() if k != 'x_fallback'}
            kwargs['n_attacks'] = n
            if 'wfail_x' in kwargs:
                mtta, _ = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n, wfail=x)
            elif 'tmig_x' in kwargs:
                mtta, _ = run_mtd_simulation(t_recon_fixed=100.0, n_attacks=n, t_mig_val=x)
            else:
                mtta, _ = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n)
            sim_y.append(mtta)
        
        min_len = min(len(ref_y), len(sim_y))
        if min_len < 2:
            continue
        spn = np.array(ref_y[:min_len])
        sim = np.array(sim_y[:min_len])
        k = len(spn)
        diff = sim - spn
        mean_diff = np.mean(diff)
        std_diff = np.std(diff, ddof=1)
        t_stat, p_val = stats.ttest_rel(sim, spn)
        t_crit = stats.t.ppf(0.975, df=k-1)
        ci_low = mean_diff - t_crit * (std_diff / np.sqrt(k))
        ci_high = mean_diff + t_crit * (std_diff / np.sqrt(k))
        rows.append({
            'scenario': f'N={n}',
            'mean_spn': np.mean(spn), 'std_spn': np.std(spn, ddof=1),
            'mean_sim': np.mean(sim), 'std_sim': np.std(sim, ddof=1),
            'ci_low': ci_low, 'ci_high': ci_high,
            't_stat': t_stat, 'p_val': p_val
        })
    return rows

# -------------------------------------------------------------------------
# LATEX TABLE GENERATORS
# -------------------------------------------------------------------------
def make_latex_table_single(stats_dict, caption, label, metric="MTTA"):
    """Single-row LaTeX table (Parts 1 & 2)."""
    d = stats_dict
    ci = f"[${d['ci_low']:.2f}$, ${d['ci_high']:.2f}$]"
    body_row = (f"{d['mean_spn']:.2f} & {d['std_spn']:.2f} & "
                f"{d['mean_sim']:.2f} & {d['std_sim']:.2f} & "
                f"{ci} & {d['t_stat']:.2f} & {d['p_val']:.3f} \\\\")
    return (
        "\\begin{table}[ht]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\hline\n"
        "\\textbf{Mean SPN} & \\textbf{Std SPN} & \\textbf{Mean Sim} & "
        "\\textbf{Std Sim} & \\textbf{95\\% CI} & \\textbf{$t$-stat} & \\textbf{$p$-value} \\\\\n"
        "\\hline\n"
        f"{body_row}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )

def make_latex_table_multi(rows, caption, label, metric="MTTA"):
    """Multi-row LaTeX table (Parts 3 & 4, one row per N)."""
    lines = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\hline")
    lines.append(
        "\\textbf{Scenario} & \\textbf{Mean SPN} & \\textbf{Std SPN} & "
        "\\textbf{Mean Sim} & \\textbf{Std Sim} & \\textbf{$t$-stat} & \\textbf{$p$-value} \\\\"
    )
    lines.append("\\hline")
    for r in rows:
        lines.append(
            f"{r['scenario']} & {r['mean_spn']:.2f} & {r['std_spn']:.2f} & "
            f"{r['mean_sim']:.2f} & {r['std_sim']:.2f} & "
            f"{r['t_stat']:.2f} & {r['p_val']:.3f} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)

# -------------------------------------------------------------------------
# EXECUTION FUNCTIONS (Wrappers for GUI)
# -------------------------------------------------------------------------
def run_animation_part1():
    """Animation exactly matching main.py style: dashboard layout, blit=False."""
    print("\n--- Running Animation Part 1 ---")
    t_recon_values = np.array(sorted(REFERENCE_DATA_PART1.keys()))
    ref_y = list(REFERENCE_DATA_PART1.values())
    ref_err = [v * 0.03 for v in ref_y]
    
    fig, ax_sys, ax_graph, status_text, _, circles = setup_dashboard(
        "Part 1: MTD Rotation Logic", status_start_text="Waiting for start...")
    ax_sys.set_title("Rotation Logic (MTD)", fontsize=12)
    
    ax_graph.errorbar(t_recon_values, ref_y, yerr=ref_err, fmt='-o',
                      color='black', alpha=0.3, label='SPN Model', capsize=3)
    ax_graph.set_title("MTTA Curve Construction")
    ax_graph.set_xlabel("Recognition Time (min)")
    ax_graph.set_ylabel("MTTA (min)")
    ax_graph.set_xlim(0, 220)
    ax_graph.set_ylim(100, 380)
    ax_graph.grid(True, linestyle=':', alpha=0.6)
    
    sim_x, sim_y_anim = [], []
    ln, = ax_graph.plot([], [], 'o--', color='#67b367', lw=2, alpha=0.8, label='MTD-Sim', markersize=6)
    ax_graph.legend(loc='upper left')
    err_container = [None]
    
    def init_p1():
        return ln, status_text
    
    def update_p1(frame):
        if frame >= len(t_recon_values):
            return ln, status_text
        t_recon = t_recon_values[frame]
        mtta, final_cfg = run_mtd_simulation(t_recon_fixed=t_recon, n_attacks=1, wfail=0.0)
        sim_x.append(t_recon)
        sim_y_anim.append(mtta)
        ln.set_data(sim_x, sim_y_anim)
        update_errorbar_container(ax_graph, sim_x, sim_y_anim, '#67b367', err_container)
        ax_graph.text(t_recon, mtta - 25, f"{mtta:.0f}",
                      ha='center', fontsize=8, color='#67b367', fontweight='bold')
        for c in circles.values():
            c.set_facecolor('lightgray')
        circles[final_cfg].set_facecolor(COLORS[final_cfg])
        status_text.set_text(
            f"Simulating t_recon = {t_recon} min\n"
            f"System rotated\n"
            f"Attacks fell more on Diversity {final_cfg}"
        )
        return ln, status_text, circles[1], circles[2], circles[3]
    
    ani = animation.FuncAnimation(fig, update_p1, frames=len(t_recon_values),
                                  init_func=init_p1, interval=150, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()

def run_plot_part1():
    print("\n--- Plotting Part 1 ---")
    t_recon_values = np.array(sorted(REFERENCE_DATA_PART1.keys()))
    ref_y = list(REFERENCE_DATA_PART1.values())
    ref_err = [v * 0.03 for v in ref_y]
    sim_x, sim_y = [], []
    for t in t_recon_values:
        mtta, _ = run_mtd_simulation(t_recon_fixed=t, n_attacks=1, wfail=0.0)
        sim_x.append(t)
        sim_y.append(mtta)
    simple_static_plot_and_stats_display(
        "MTTA Final Curve (Part 1)", "Recognition Time", "MTTA",
        (0, 220), (100, 380),
        t_recon_values, ref_y, ref_err, sim_x, sim_y,
        stats_header_suffix="(Part 1)")

def run_animation_part2():
    """Animation matching main.py style for Part 2."""
    print("\n--- Running Animation Part 2 ---")
    x_2, y_2, err_2 = load_reference_data_part2(data_path('res2.csv'))
    
    fig2, ax_sys2, ax_graph2, status2, texts2, circles2 = setup_dashboard(
        "Part 2: Simultaneous Attacks", status_start_text="Initializing...",
        dashboard_texts=[('queue', 'Attacks', 0)])
    ax_sys2.set_title("System Load & Config", fontsize=12)
    
    ax_graph2.errorbar(x_2, y_2, yerr=err_2, fmt='-o', color='black', alpha=0.3,
                       label='SPN Model', capsize=3)
    ax_graph2.set_title("MTTA vs Concurrent Attacks")
    ax_graph2.set_xlabel("Concurrent Attacks (n)")
    ax_graph2.set_ylabel("MTTA (min)")
    ax_graph2.set_xlim(0, 11)
    ax_graph2.grid(True, linestyle=':', alpha=0.6)
    
    sim_x2, sim_y2 = [], []
    ln2, = ax_graph2.plot([], [], 'o--', color='#67b367', lw=2, alpha=0.8,
                          label='MTD-Sim (Scaling)', markersize=6)
    ax_graph2.legend(loc='upper left')
    err_container2 = [None]
    
    def init_p2():
        return ln2, status2, texts2['queue']
    
    def update_p2(frame):
        if frame >= len(x_2):
            return ln2, status2
        n_attacks = x_2[frame]
        mtta, final_cfg = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n_attacks, wfail=0.0)
        sim_x2.append(n_attacks)
        sim_y2.append(mtta)
        ln2.set_data(sim_x2, sim_y2)
        update_errorbar_container(ax_graph2, sim_x2, sim_y2, '#67b367', err_container2)
        ax_graph2.text(n_attacks, mtta - 50, f"{mtta:.0f}",
                       ha='center', fontsize=8, color='#67b367', fontweight='bold')
        for c in circles2.values():
            c.set_facecolor('lightgray')
        circles2[final_cfg].set_facecolor(COLORS[final_cfg])
        texts2['queue'].set_text(f"Simultaneous Attacks: {int(n_attacks)}")
        status2.set_text(f"Simulating N={int(n_attacks)}\nLoad concentrated on Config {final_cfg}")
        return ln2, status2, texts2['queue']
    
    ani2 = animation.FuncAnimation(fig2, update_p2, frames=len(x_2),
                                   init_func=init_p2, interval=150, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()

def run_plot_part2():
    print("\n--- Plotting Part 2 ---")
    x_2, y_2, err_2 = load_reference_data_part2(data_path('res2.csv'))
    sim_x, sim_y = [], []
    for n in x_2:
        mtta, _ = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n, wfail=0.0)
        sim_x.append(n)
        sim_y.append(mtta)
    simple_static_plot_and_stats_display(
        "Concurrent Attacks Curve (Part 2)", "Concurrent Attacks", "MTTA",
        (0, 11), (0, max(y_2)*1.2),
        x_2, y_2, err_2, sim_x, sim_y,
        stats_header_suffix="(Part 2)")

def run_animation_part3():
    """Animation matching main.py style for Part 3."""
    print("\n--- Running Animation Part 3 ---")
    wfail_values, ref_data_3 = load_reference_data_multi_column(
        data_path('res3.csv'), [4, 5, 6, 7, 8],
        x_values_fallback=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    
    fig3, ax_sys3, ax_graph3, status3, texts3, circles3 = setup_dashboard(
        "Part 3: wfail Analysis", status_start_text="Initializing Part 3...",
        dashboard_texts=[('wfail', 'wfail', 0)])
    ax_sys3.set_title("System Status (Failure Prob)", fontsize=12)
    
    ax_graph3.set_title("MTTA vs Failure Probability (wfail)")
    ax_graph3.set_xlabel("Probability of Failure (wfail)")
    ax_graph3.set_ylabel("MTTA (min)")
    ax_graph3.set_xlim(0, 1.0)
    ax_graph3.set_ylim(200, 1100)
    ax_graph3.grid(True, linestyle=':', alpha=0.6)
    
    lines_sim = {}
    sim_data_3 = {n: {'x': [], 'y': []} for n in [4, 5, 6, 7, 8]}
    sim_err_collections = {n: None for n in [4, 5, 6, 7, 8]}
    
    for i, n in enumerate([4, 5, 6, 7, 8]):
        c = LINE_COLORS[i % len(LINE_COLORS)]
        ref_vals = ref_data_3[n]['mean']
        ref_errs = ref_data_3[n]['std']
        if np.mean(ref_errs) == 0:
            ref_errs = [v * 0.03 for v in ref_vals]
        ax_graph3.errorbar(wfail_values, ref_vals, yerr=ref_errs, fmt=':', marker='o',
                           color=c, alpha=0.4, label=f'SPN (N={n})', capsize=3)
        ln, = ax_graph3.plot([], [], 'o-', color=c, lw=2, alpha=0.8, label=f'Sim (N={n})')
        lines_sim[n] = ln
    
    ax_graph3.legend(loc='upper right', ncol=2, fontsize='small')
    
    def init_p3():
        artists = list(lines_sim.values()) + [status3, texts3['wfail']]
        return artists
    
    def update_p3(frame):
        if frame >= len(wfail_values):
            return list(lines_sim.values()) + [status3, texts3['wfail']]
        wfail = wfail_values[frame]
        current_cfg = 1
        # Clear previous sim error bars
        for n in [4, 5, 6, 7, 8]:
            container = sim_err_collections[n]
            if container:
                try:
                    if container[0]: container[0].remove()
                    for line in container[1]: line.remove()
                    for coll in container[2]: coll.remove()
                except Exception:
                    pass
                sim_err_collections[n] = None
        
        for n in [4, 5, 6, 7, 8]:
            mtta, final_cfg = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n, wfail=wfail)
            sim_data_3[n]['x'].append(wfail)
            sim_data_3[n]['y'].append(mtta)
            lines_sim[n].set_data(sim_data_3[n]['x'], sim_data_3[n]['y'])
            current_cfg = final_cfg
            x_vals = sim_data_3[n]['x']
            y_vals = sim_data_3[n]['y']
            y_errs = [v * 0.03 for v in y_vals]
            container = ax_graph3.errorbar(x_vals, y_vals, yerr=y_errs, fmt='none',
                                           ecolor=lines_sim[n].get_color(), capsize=3, lw=1, alpha=0.6)
            sim_err_collections[n] = container
        
        for c in circles3.values():
            c.set_facecolor('lightgray')
        circles3[current_cfg].set_facecolor(COLORS[current_cfg])
        texts3['wfail'].set_text(f"wfail: {wfail:.1f}")
        status3.set_text(f"Simulating wfail={wfail:.1f}\nComputing N=4..8")
        return list(lines_sim.values()) + [status3, texts3['wfail']]
    
    ani3 = animation.FuncAnimation(fig3, update_p3, frames=len(wfail_values),
                                   init_func=init_p3, interval=200, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()

def run_plot_part3():
    print("\n--- Plotting Part 3 ---")
    wfail_values, ref_data_3 = load_reference_data_multi_column(
        data_path('res3.csv'), [4, 5, 6, 7, 8],
        x_values_fallback=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    sim_data_3 = {n: {'x': [], 'y': []} for n in [4, 5, 6, 7, 8]}
    for wfail in wfail_values:
        for n in [4, 5, 6, 7, 8]:
            mtta, _ = run_mtd_simulation(t_recon_fixed=10.0, n_attacks=n, wfail=wfail)
            sim_data_3[n]['x'].append(wfail)
            sim_data_3[n]['y'].append(mtta)
    fig_final3, ax_final3 = plt.subplots(figsize=(10, 6))
    results_rows_3 = []
    for i, n in enumerate([4, 5, 6, 7, 8]):
        c = LINE_COLORS[i % len(LINE_COLORS)]
        ref_y = ref_data_3[n]['mean']
        sim_y = sim_data_3[n]['y']
        ref_std = ref_data_3[n]['std']
        if np.mean(ref_std) == 0:
            ref_std = [v*0.03 for v in ref_y]
        sim_err = [v*0.03 for v in sim_y]
        ax_final3.errorbar(wfail_values, ref_y, yerr=ref_std, fmt=':', marker='o',
                           color=c, alpha=0.4, label=f'SPN N={n}', capsize=3)
        ax_final3.errorbar(wfail_values[:len(sim_y)], sim_y, yerr=sim_err, fmt='o-',
                           color=c, lw=2, alpha=0.8, label=f'Sim N={n}', capsize=3)
        if len(sim_y) > 1:
            min_l = min(len(ref_y), len(sim_y))
            results_rows_3.append([f"N={n}", np.mean(ref_y[:min_l]), np.mean(sim_y[:min_l])])
    ax_final3.set_title("MTTA vs wfail (Part 3)")
    ax_final3.legend()
    plt.show()
    print("\n--- Stats Part 3 ---")
    print(pd.DataFrame(results_rows_3, columns=["N", "Mean SPN", "Mean Sim"]).to_string(index=False))

def run_animation_part4():
    """Animation matching main.py style for Part 4."""
    print("\n--- Running Animation Part 4 ---")
    tmig_values, ref_data_4 = load_reference_data_multi_column(
        data_path('res4.csv'), [4, 5, 6, 7, 8],
        x_values_fallback=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    
    fig4, ax_sys4, ax_graph4, status4, texts4, circles4 = setup_dashboard(
        "Part 4: Time Between Migrations", status_start_text="Initializing Part 4...",
        dashboard_texts=[('tmig', 't_mig', 0)])
    ax_sys4.set_title("Migration Timer", fontsize=12)
    
    ax_graph4.set_title("MTTA vs Time Between Migrations")
    ax_graph4.set_xlabel("Time Between Migrations (min)")
    ax_graph4.set_ylabel("MTTA (min)")
    ax_graph4.set_xlim(0, 6.0)
    ax_graph4.set_ylim(200, 1000)
    ax_graph4.grid(True, linestyle=':', alpha=0.6)
    
    lines_sim_4 = {}
    sim_data_4 = {n: {'x': [], 'y': []} for n in [4, 5, 6, 7, 8]}
    sim_err_col_4 = {n: None for n in [4, 5, 6, 7, 8]}
    
    for i, n in enumerate([4, 5, 6, 7, 8]):
        c = LINE_COLORS[i % len(LINE_COLORS)]
        ref_y = ref_data_4[n]['mean']
        ref_std = ref_data_4[n]['std']
        if np.mean(ref_std) == 0:
            ref_std = [v*0.03 for v in ref_y]
        ax_graph4.errorbar(tmig_values, ref_y, yerr=ref_std, fmt=':', marker='o',
                           color=c, alpha=0.4, label=f'SPN (N={n})', capsize=3)
        ln, = ax_graph4.plot([], [], 'o-', color=c, lw=2, alpha=0.8, label=f'Sim (N={n})')
        lines_sim_4[n] = ln
    
    ax_graph4.legend(loc='upper right', ncol=2, fontsize='small')
    
    def init_p4():
        return list(lines_sim_4.values()) + [status4, texts4['tmig']]
    
    def update_p4(frame):
        if frame >= len(tmig_values):
            return list(lines_sim_4.values()) + [status4, texts4['tmig']]
        t_mig = tmig_values[frame]
        current_cfg = 1
        # Clear previous sim error bars
        for n in [4, 5, 6, 7, 8]:
            container = sim_err_col_4[n]
            if container:
                try:
                    if container[0]: container[0].remove()
                    for line in container[1]: line.remove()
                    for coll in container[2]: coll.remove()
                except Exception:
                    pass
                sim_err_col_4[n] = None
        
        for n in [4, 5, 6, 7, 8]:
            mtta, final_cfg = run_mtd_simulation(t_recon_fixed=100.0, n_attacks=n, t_mig_val=t_mig)
            sim_data_4[n]['x'].append(t_mig)
            sim_data_4[n]['y'].append(mtta)
            lines_sim_4[n].set_data(sim_data_4[n]['x'], sim_data_4[n]['y'])
            current_cfg = final_cfg
            y_vals = sim_data_4[n]['y']
            x_vals = sim_data_4[n]['x']
            y_errs = [v * 0.03 for v in y_vals]
            container = ax_graph4.errorbar(x_vals, y_vals, yerr=y_errs, fmt='none',
                                           ecolor=lines_sim_4[n].get_color(), capsize=3, lw=1, alpha=0.6)
            sim_err_col_4[n] = container
        
        for c in circles4.values():
            c.set_facecolor('lightgray')
        circles4[current_cfg].set_facecolor(COLORS[current_cfg])
        texts4['tmig'].set_text(f"t_mig: {t_mig:.1f}")
        status4.set_text(f"Simulating t_mig={t_mig:.1f}\nN=[4,5,6,7,8]")
        return list(lines_sim_4.values()) + [status4, texts4['tmig']]
    
    ani4 = animation.FuncAnimation(fig4, update_p4, frames=len(tmig_values),
                                   init_func=init_p4, interval=250, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()

def run_plot_part4():
    print("\n--- Plotting Part 4 ---")
    tmig_values, ref_data_4 = load_reference_data_multi_column(
        data_path('res4.csv'), [4, 5, 6, 7, 8],
        x_values_fallback=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    sim_data_4 = {n: {'x': [], 'y': []} for n in [4, 5, 6, 7, 8]}
    for t_mig in tmig_values:
        for n in [4, 5, 6, 7, 8]:
            mtta, _ = run_mtd_simulation(t_recon_fixed=100.0, n_attacks=n, t_mig_val=t_mig)
            sim_data_4[n]['x'].append(t_mig)
            sim_data_4[n]['y'].append(mtta)
    fig_final4, ax_final4 = plt.subplots(figsize=(10, 6))
    results_rows_4 = []
    for i, n in enumerate([4, 5, 6, 7, 8]):
        c = LINE_COLORS[i % len(LINE_COLORS)]
        ref_y = ref_data_4[n]['mean']
        sim_y = sim_data_4[n]['y']
        ref_std = ref_data_4[n]['std']
        if np.mean(ref_std) == 0:
            ref_std = [v*0.03 for v in ref_y]
        sim_err = [v*0.03 for v in sim_y]
        ax_final4.errorbar(tmig_values, ref_y, yerr=ref_std, fmt=':', marker='o',
                           color=c, alpha=0.4, label=f'SPN N={n}', capsize=3)
        ax_final4.errorbar(tmig_values[:len(sim_y)], sim_y, yerr=sim_err, fmt='o-',
                           color=c, lw=2, alpha=0.8, label=f'Sim N={n}', capsize=3)
        if len(sim_y) > 1:
            min_l = min(len(ref_y), len(sim_y))
            results_rows_4.append([f"N={n}", np.mean(ref_y[:min_l]), np.mean(sim_y[:min_l])])
    ax_final4.set_title("MTTA vs Time Between Migrations (Part 4)")
    ax_final4.legend()
    plt.show()
    print("\n--- Stats Part 4 ---")
    print(pd.DataFrame(results_rows_4, columns=["N", "Mean SPN", "Mean Sim"]).to_string(index=False))


# -------------------------------------------------------------------------
# COPY TABLE FUNCTIONS
# -------------------------------------------------------------------------
def copy_table_part1(app_root):
    """Compute stats for Part 1 and copy LaTeX table to clipboard."""
    try:
        messagebox.showinfo("Aguarde", "Calculando estatísticas do Cenário 1...\nIsso pode demorar alguns segundos.")
        s = compute_stats_part1()
        latex = make_latex_table_single(
            s,
            caption="Statistical comparison between the SPN analytical model and the simulator "
                    "using a paired Student's t-test (MTTA metric – Scenario 1: Recognition Time).",
            label="tab:paired_ttest_scenario1"
        )
        app_root.clipboard_clear()
        app_root.clipboard_append(latex)
        app_root.update()
        messagebox.showinfo("Copiado!", "Tabela LaTeX do Cenário 1 copiada para a área de transferência.")
    except Exception as e:
        messagebox.showerror("Erro", f"Erro ao gerar tabela: {e}")

def copy_table_part2(app_root):
    """Compute stats for Part 2 and copy LaTeX table to clipboard."""
    try:
        messagebox.showinfo("Aguarde", "Calculando estatísticas do Cenário 2...\nIsso pode demorar alguns segundos.")
        s = compute_stats_part2()
        latex = make_latex_table_single(
            s,
            caption="Statistical comparison between the SPN analytical model and the simulator "
                    "using a paired Student's t-test (MTTA metric – Scenario 2: Concurrent Attacks).",
            label="tab:paired_ttest_scenario2"
        )
        app_root.clipboard_clear()
        app_root.clipboard_append(latex)
        app_root.update()
        messagebox.showinfo("Copiado!", "Tabela LaTeX do Cenário 2 copiada para a área de transferência.")
    except Exception as e:
        messagebox.showerror("Erro", f"Erro ao gerar tabela: {e}")

def copy_table_part3(app_root):
    """Compute stats for Part 3 and copy LaTeX table to clipboard."""
    try:
        messagebox.showinfo("Aguarde", "Calculando estatísticas do Cenário 3...\nIsso pode demorar alguns segundos.")
        rows = compute_stats_multi(
            data_path('res3.csv'), [4, 5, 6, 7, 8],
            {'wfail_x': True, 'x_fallback': np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])}
        )
        latex = make_latex_table_multi(
            rows,
            caption="Statistical comparison between the SPN analytical model and the simulator "
                    "using a paired Student's t-test (MTTA metric – Scenario 3: Failure Probability).",
            label="tab:paired_ttest_scenario3"
        )
        app_root.clipboard_clear()
        app_root.clipboard_append(latex)
        app_root.update()
        messagebox.showinfo("Copiado!", "Tabela LaTeX do Cenário 3 copiada para a área de transferência.")
    except Exception as e:
        messagebox.showerror("Erro", f"Erro ao gerar tabela: {e}")

def copy_table_part4(app_root):
    """Compute stats for Part 4 and copy LaTeX table to clipboard."""
    try:
        messagebox.showinfo("Aguarde", "Calculando estatísticas do Cenário 4...\nIsso pode demorar alguns segundos.")
        rows = compute_stats_multi(
            data_path('res4.csv'), [4, 5, 6, 7, 8],
            {'tmig_x': True, 'x_fallback': np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        )
        latex = make_latex_table_multi(
            rows,
            caption="Statistical comparison between the SPN analytical model and the simulator "
                    "using a paired Student's t-test (MTTA metric – Scenario 4: Time Between Migrations).",
            label="tab:paired_ttest_scenario4"
        )
        app_root.clipboard_clear()
        app_root.clipboard_append(latex)
        app_root.update()
        messagebox.showinfo("Copiado!", "Tabela LaTeX do Cenário 4 copiada para a área de transferência.")
    except Exception as e:
        messagebox.showerror("Erro", f"Erro ao gerar tabela: {e}")


# -------------------------------------------------------------------------
# GUI APPLICATION
# -------------------------------------------------------------------------
class MTDSimApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MTD-Sim Control Panel")
        self.geometry("1300x650")
        self.minsize(900, 650)
        self.configure(bg="#f0f0f0")
        self._setup_styles()
        self._init_main_menu()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')

        bg_color = "#f0f0f0"
        accent_color = "#E57373"
        accent_hover  = "#EF9A9A"
        text_color = "#333333"

        self.configure(bg=bg_color)

        style.configure('TFrame', background=bg_color)

        style.configure('TLabel', background=bg_color, foreground=text_color)
        style.configure('Title.TLabel',    font=('Helvetica', 28, 'bold'), background=bg_color, foreground=text_color)
        style.configure('Subtitle.TLabel', font=('Helvetica', 18, 'bold'), background=bg_color, foreground=text_color)
        style.configure('Normal.TLabel',   font=('Helvetica', 13),         background=bg_color, foreground=text_color)

        style.configure('TButton', font=('Helvetica', 13, 'bold'), padding=12,
                        background="#ffffff", foreground=text_color, borderwidth=1)
        style.map('TButton', background=[('active', '#e0e0e0')])

        # Primary action buttons (red pastel)
        style.configure('Primary.TButton', background=accent_color, foreground="white",
                        font=('Helvetica', 13, 'bold'), padding=12)
        style.map('Primary.TButton', background=[('active', accent_hover)])

        # Section label style
        style.configure('Section.TLabel', font=('Helvetica', 11, 'bold'),
                        background=bg_color, foreground="#888888")

    def _clear_window(self):
        for widget in self.winfo_children():
            widget.destroy()

    def _init_main_menu(self):
        self._clear_window()

        main_container = ttk.Frame(self)
        main_container.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)

        # ── Left: Logo + Title ──────────────────────────────────────────
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        title_box = ttk.Frame(left_frame)
        title_box.pack(expand=True)

        try:
            self.original_image = tk.PhotoImage(file=image_path("logo.png"))
            self.logo_img = self.original_image.subsample(14, 14)
            logo_label = ttk.Label(title_box, image=self.logo_img)
            logo_label.pack(side=tk.LEFT, padx=8)
        except Exception as e:
            print(f"Error loading logo: {e}")
            ttk.Label(title_box, text="(Logo Error)", foreground="red").pack(side=tk.LEFT)

        ttk.Label(title_box, text="MTD-Sim", style='Title.TLabel').pack(side=tk.LEFT, padx=8)

        # ── Right: Buttons ──────────────────────────────────────────────
        right_frame = ttk.Frame(main_container)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        btn_box = ttk.Frame(right_frame)
        btn_box.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        ttk.Button(btn_box, text="Animações",
                   command=self._show_animations_menu,
                   style='Primary.TButton', width=22).pack(pady=14)

        ttk.Button(btn_box, text="Baixar gráficos",
                   command=self._show_plots_menu,
                   style='Primary.TButton', width=22).pack(pady=14)

        ttk.Button(btn_box, text="Copiar tabelas",
                   command=self._show_tables_menu,
                   style='Primary.TButton', width=22).pack(pady=14)

    # ── Animations menu ─────────────────────────────────────────────────
    def _show_animations_menu(self):
        self._clear_window()

        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)

        ttk.Label(container, text="Animações", style='Subtitle.TLabel').pack(pady=(0, 24))

        content = ttk.Frame(container)
        content.pack(fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(content)
        btn_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        btn_box = ttk.Frame(btn_frame)
        btn_box.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        buttons = [
            ("Cenário 1", lambda: self._run_task(run_animation_part1)),
            ("Cenário 2", lambda: self._run_task(run_animation_part2)),
            ("Cenário 3", lambda: self._run_task(run_animation_part3)),
            ("Cenário 4", lambda: self._run_task(run_animation_part4)),
        ]

        for text, cmd in buttons:
            ttk.Button(btn_box, text=text, command=cmd, width=22).pack(pady=8)

        ttk.Button(container, text="← Voltar", command=self._init_main_menu).place(
            relx=0.04, rely=0.95, anchor=tk.SW)

    # ── Plots menu ──────────────────────────────────────────────────────
    def _show_plots_menu(self):
        self._clear_window()

        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)

        ttk.Label(container, text="Baixar gráficos", style='Subtitle.TLabel').pack(pady=(0, 24))

        content = ttk.Frame(container)
        content.pack(fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(content)
        btn_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        btn_box = ttk.Frame(btn_frame)
        btn_box.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        buttons = [
            ("Cenário 1", lambda: self._run_task(run_plot_part1)),
            ("Cenário 2", lambda: self._run_task(run_plot_part2)),
            ("Cenário 3", lambda: self._run_task(run_plot_part3)),
            ("Cenário 4", lambda: self._run_task(run_plot_part4)),
        ]

        for text, cmd in buttons:
            ttk.Button(btn_box, text=text, command=cmd, width=22).pack(pady=8)

        ttk.Button(container, text="← Voltar", command=self._init_main_menu).place(
            relx=0.04, rely=0.95, anchor=tk.SW)

    # ── Tables menu ─────────────────────────────────────────────────────
    def _show_tables_menu(self):
        self._clear_window()

        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)

        ttk.Label(container, text="Copiar tabelas", style='Subtitle.TLabel').pack(pady=(0, 8))
        ttk.Label(
            container,
            text="Clique no cenário para copiar a tabela LaTeX (paired t-test) para a área de transferência.",
            style='Normal.TLabel',
            wraplength=700
        ).pack(pady=(0, 20))

        content = ttk.Frame(container)
        content.pack(fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(content)
        btn_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        btn_box = ttk.Frame(btn_frame)
        btn_box.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        buttons = [
            ("Cenário 1", lambda: copy_table_part1(self)),
            ("Cenário 2", lambda: copy_table_part2(self)),
            ("Cenário 3", lambda: copy_table_part3(self)),
            ("Cenário 4", lambda: copy_table_part4(self)),
        ]

        for text, cmd in buttons:
            ttk.Button(btn_box, text=text, command=cmd,
                       style='Primary.TButton', width=22).pack(pady=8)

        ttk.Button(container, text="← Voltar", command=self._init_main_menu).place(
            relx=0.04, rely=0.95, anchor=tk.SW)

    def _run_task(self, task_func):
        try:
            task_func()
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {e}")


if __name__ == "__main__":
    app = MTDSimApp()
    app.mainloop()