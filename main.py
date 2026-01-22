import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle, ConnectionPatch
import random

# -------------------------------------------------------------------------
# DADOS E CONFIGURAÇÕES (Mantendo sua lógica original)
# -------------------------------------------------------------------------
REFERENCE_DATA = {
    25.0:  153.62, 50.0:  183.41, 75.0:  196.42, 100.0: 231.82,
    125.0: 242.34, 150.0: 303.09, 175.0: 316.34, 200.0: 328.83
}

SIMULATION_RUNS = 5000 # Reduzi um pouco para a animação não ficar muito lenta
ND = 3                 
T_MIGRATION_MEAN = 0.05 
MEAN_DELAYS_ATTACK = {1: 5.0, 2: 100.0, 3: 300.0, 4: 600.0}
T_RECON_VALUES = np.array(sorted(REFERENCE_DATA.keys()))

# -------------------------------------------------------------------------
# FUNÇÃO DE SIMULAÇÃO (Backend)
# -------------------------------------------------------------------------
def run_simulation_batch(t_recon):
    """Roda o lote de simulações para um dado t_recon e retorna a média."""
    total_mtta = 0
    # Para efeito visual da animação, calculamos qual configuração 
    # foi a mais atingida neste lote (apenas estatística visual)
    final_configs_counts = {1:0, 2:0, 3:0}
    
    for _ in range(SIMULATION_RUNS):
        # 1. Reconhecimento
        current_time = t_recon
        start_config = random.randint(1, ND)
        
        # 2. Migração (Poisson)
        n_migrations = np.random.poisson(t_recon / T_MIGRATION_MEAN)
        final_config_index = (start_config - 1 + n_migrations) % ND + 1
        final_configs_counts[final_config_index] += 1
        
        # 3. Ataque
        delay_mean = MEAN_DELAYS_ATTACK[final_config_index]
        attack_duration = random.expovariate(1.0 / delay_mean)
        current_time += attack_duration
        
        total_mtta += current_time
        
    avg = total_mtta / SIMULATION_RUNS
    
    # Descobre a config mais frequente onde o ataque parou (para visualização)
    most_common_config = max(final_configs_counts, key=final_configs_counts.get)
    return avg, most_common_config

# -------------------------------------------------------------------------
# CONFIGURAÇÃO VISUAL DA ANIMAÇÃO
# -------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 7))
fig.suptitle('ATLAS Simulation: Adaptive Target Layering Analysis', fontsize=16, fontweight='bold')

# Layout: Lado Esquerdo (Esquema do Sistema), Lado Direito (Gráfico)
ax_sys = plt.subplot(1, 2, 1)
ax_graph = plt.subplot(1, 2, 2)

# --- CONFIGURAÇÃO DO PAINEL DO SISTEMA (ESQUERDA) ---
ax_sys.set_xlim(-1.5, 1.5)
ax_sys.set_ylim(-1.5, 1.5)
ax_sys.axis('off')
ax_sys.set_title("Lógica de Rotação (MTD)", fontsize=12)

# Desenha as 3 Configurações em círculo
configs_circles = {}
positions = {1: (0, 1), 2: (0.86, -0.5), 3: (-0.86, -0.5)} # Triângulo
colors = {1: '#ff9999', 2: '#66b3ff', 3: '#99ff99'}

for i in range(1, 4):
    c = Circle(positions[i], 0.3, color='lightgray', ec='black', lw=2)
    ax_sys.add_patch(c)
    ax_sys.text(positions[i][0], positions[i][1], f"Config {i}\nDelay: {MEAN_DELAYS_ATTACK[i]}", 
                ha='center', va='center', fontweight='bold')
    configs_circles[i] = c

# Texto de Status
status_text = ax_sys.text(0, -1.2, "Aguardando Início...", ha='center', fontsize=12, 
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

# --- CONFIGURAÇÃO DO GRÁFICO (DIREITA) ---
ref_x = list(REFERENCE_DATA.keys())
ref_y = list(REFERENCE_DATA.values())
ref_err = [v * 0.03 for v in ref_y]

# Plota a referência fixa
ax_graph.errorbar(ref_x, ref_y, yerr=ref_err, fmt='-o', color='black', alpha=0.3, label='Modelo SPN (Ref)')
ax_graph.set_title("Construção da Curva MTTA")
ax_graph.set_xlabel("Recognition Time (min)")
ax_graph.set_ylabel("MTTA (min)")
ax_graph.set_xlim(0, 220)
ax_graph.set_ylim(100, 380)
ax_graph.grid(True, linestyle=':', alpha=0.6)

# Linhas para os dados da simulação (vazias inicialmente)
xdata, ydata = [], []
ln, = ax_graph.plot([], [], 'o--', color='#67b367', lw=2, label='Simulação ATLAS', markersize=8)
ax_graph.legend(loc='upper left')

# -------------------------------------------------------------------------
# LÓGICA DE ATUALIZAÇÃO (FRAMES)
# -------------------------------------------------------------------------
def init():
    return ln, status_text

def update(frame):
    # O frame representa o índice na lista T_RECON_VALUES
    if frame >= len(T_RECON_VALUES):
        return ln, status_text
    
    t_recon = T_RECON_VALUES[frame]
    
    # 1. Roda a simulação matemática para este ponto
    mtta_val, final_cfg = run_simulation_batch(t_recon)
    
    # 2. Atualiza o gráfico
    xdata.append(t_recon)
    ydata.append(mtta_val)
    ln.set_data(xdata, ydata)
    
    # Adiciona texto do valor no gráfico
    ax_graph.text(t_recon, mtta_val - 25, f"{mtta_val:.0f}", 
                  ha='center', fontsize=8, color='#67b367', fontweight='bold')

    # 3. Atualiza a visualização do Sistema (Feedback visual)
    # Reseta cores
    for i in range(1, 4):
        configs_circles[i].set_facecolor('lightgray')
    
    # Ilumina a configuração onde a maioria dos ataques parou
    # Isso simboliza que, dado o tempo t_recon, o sistema "rodou" e parou ali
    configs_circles[final_cfg].set_facecolor(colors[final_cfg])
    
    status_text.set_text(
        f"Simulando t_recon = {t_recon} min\n"
        f"Sistema rotacionou \n"
        f"Ataques cairam mais na Diversity {final_cfg}"
    )

    return ln, status_text, configs_circles[1], configs_circles[2], configs_circles[3]

# Cria a animação
# frames = número de pontos no eixo X
# interval = tempo entre frames em ms (1000ms = 1 segundo)
ani = animation.FuncAnimation(fig, update, frames=len(T_RECON_VALUES),
                              init_func=init, interval=1500, blit=False, repeat=False)

plt.tight_layout()
plt.show()