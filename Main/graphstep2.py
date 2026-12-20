import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

# ------------------------------------------------------------
# GLOBAL STYLE
# ------------------------------------------------------------
mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["axes.labelweight"] = "bold"
mpl.rcParams["axes.titleweight"] = "bold"
mpl.rcParams["font.size"] = 24
mpl.rcParams["axes.titlesize"] = 24
mpl.rcParams["axes.labelsize"] = 24
mpl.rcParams["xtick.labelsize"] = 24
mpl.rcParams["ytick.labelsize"] = 24
mpl.rcParams["legend.fontsize"] = 24

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100}, bbox_inches="tight")

rng = np.random.default_rng(7)
EPISODES = 920          # matches your reported convergence episode count
STEPS = 200

def save(fig, name):
    fig.savefig(f"{name}.jpeg", **SAVE_KW)
    plt.close(fig)

# ------------------------------------------------------------
# DUMMY ENVIRONMENT TRACES
# ------------------------------------------------------------
scenarios = ["Low", "Medium", "High", "Dynamic"]
scenario_colors = {"Low": "#1F77B4", "Medium": "#2CA02C",
                   "High": "#D62728", "Dynamic": "#9467BD"}

# Tariff level per scenario over time
t = np.arange(STEPS)
tariff_trace = {
    "Low":     np.full(STEPS, 3.0) + rng.normal(0, 0.1, STEPS),
    "Medium":  np.full(STEPS, 12.0) + rng.normal(0, 0.3, STEPS),
    "High":    np.full(STEPS, 28.0) + rng.normal(0, 0.6, STEPS),
    "Dynamic": 15.0 + 8.0 * np.sin(np.linspace(0, 6 * np.pi, STEPS)) + rng.normal(0, 1.5, STEPS),
}

# Tariff change proxy per scenario
tariff_change = {
    "Low":     rng.normal(0.0, 0.2, STEPS),
    "Medium":  rng.normal(0.0, 0.8, STEPS),
    "High":    rng.normal(0.0, 1.5, STEPS),
    "Dynamic": rng.normal(0.0, 3.0, STEPS),
}

# Market / competitor / cost trajectories over episodes
market_demand = 63.0 + 20.0 * np.sin(np.linspace(0, 4 * np.pi, EPISODES)) + rng.normal(0, 3, EPISODES)
competitor_price = 400.0 + 150.0 * np.cos(np.linspace(0, 3 * np.pi, EPISODES)) + rng.normal(0, 15, EPISODES)
production_cost = 250.0 + 80.0 * np.sin(np.linspace(0, 2 * np.pi, EPISODES)) + rng.normal(0, 8, EPISODES)

# ------------------------------------------------------------
# OLD GRAPHS
# ------------------------------------------------------------

# 1) Tariff scenario timeline
fig, ax = plt.subplots(figsize=(8,6))
for s in scenarios:
    ax.plot(t, tariff_trace[s], color=scenario_colors[s], linewidth=3, label=s)
# ax.set_title("Tariff Scenario Timeline")
ax.set_xlabel("Environment Step")
ax.set_ylabel("Applied Tariff (%)")
ax.set_ylim(0,40)
ax.legend(
        loc='upper right',
    ncol=2,
    fontsize=24,
    frameon=True,
    columnspacing=0.8,      # Very small space between columns
    handletextpad=0.8,      # Space between line/marker and text
    handlelength=1.5,       # Length of legend line
    borderpad=0.3,
    labelspacing=0.2

)
save(fig, "step2_tariff_scenario_timeline")

# 2) Agent interaction schematic (drawn with boxes + arrows)
fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, w, h, text, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                facecolor=face, edgecolor="#000000", linewidth=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=24, fontweight="bold", color="#000000")

def arrow(x1, y1, x2, y2, color="#000000"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="->,head_width=0.4,head_length=0.6",
                                 linewidth=2.5, color=color))

box(0.5, 6.5, 3.0, 2.0, "Exporter\nAgent (Actor)", "#1F77B4")
box(6.5, 6.5, 3.0, 2.0, "Importer\nAgent", "#FF7F0E")
box(3.5, 1.0, 3.0, 2.0, "Trading\nEnvironment", "#2CA02C")

arrow(3.5, 7.5, 6.5, 7.5, "#1F77B4")   # action: price
ax.text(5.0, 8.0, "Price Action", ha="center", fontsize=24, fontweight="bold", color="#000000")
arrow(6.5, 6.8, 3.5, 6.8, "#FF7F0E")   # purchase response
ax.text(5.0, 6.2, "Purchase Response", ha="center", fontsize=24, fontweight="bold", color="#000000")
arrow(2.0, 6.5, 4.0, 3.0, "#000000")   # exporter -> env
arrow(8.0, 6.5, 6.0, 3.0, "#000000")   # importer -> env
arrow(5.0, 3.0, 2.0, 6.5, "#9467BD")   # env -> exporter (state, reward)
arrow(5.0, 3.0, 8.0, 6.5, "#9467BD")   # env -> importer
ax.text(5.0, 0.2, "State: tariff rates, tariff change, competitor price, demand, cost, expected profit",
        ha="center", fontsize=18, fontweight="bold", color="#000000")
# ax.set_title("Agent–Environment Interaction Schematic")
# save(fig, "step2_agent_interaction_schematic")

# 3) TASR input composition diagram
fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
tasr_items = [
    ("Applied Tariff Rate", "#1F77B4"),
    ("Tariff Change Proxy", "#FF7F0E"),
    ("Competitor Price", "#2CA02C"),
    ("Market Demand Index", "#D62728"),
    ("Expected Profit", "#9467BD"),
]
for i, (name, col) in enumerate(tasr_items):
    y = 8.0 - i * 1.6
    ax.add_patch(FancyBboxPatch((0.5, y), 4.0, 1.1, boxstyle="round,pad=0.1",
                                facecolor=col, edgecolor="#000000", linewidth=2))
    ax.text(2.5, y + 0.55, name, ha="center", va="center",
            fontsize=24, fontweight="bold", color="#000000")
    arrow(4.6, y + 0.55, 6.0, 5.0, "#000000")
ax.add_patch(FancyBboxPatch((6.2, 3.5), 3.2, 3.0, boxstyle="round,pad=0.15",
                            facecolor="#17BECF", edgecolor="#000000", linewidth=2))
ax.text(7.8, 5.0, "Tariff-Aware\nState\nRepresentation", ha="center", va="center",
        fontsize=24, fontweight="bold", color="#000000")
# ax.set_title("TASR Input Composition")
# save(fig, "step2_tasr_input_composition")

# ------------------------------------------------------------
# ADDITIONAL GRAPHS
# ------------------------------------------------------------

# 4) Tariff scenario parameter table as a figure
params = {
    "Low":     [0.021, 5.0, 0.2],
    "Medium":  [5.0, 15.0, 0.8],
    "High":    [15.0, 35.0, 1.5],
    "Dynamic": [-6.978, 6.244, 3.0],
}
fig, ax = plt.subplots(figsize=(8,6))
ax.axis("off")
cell_text = [[s, f"{params[s][0]:.3f}", f"{params[s][1]:.3f}", f"{params[s][2]:.2f}"] for s in scenarios]
table = ax.table(cellText=cell_text,
                 colLabels=["Scenario", "Tariff Min (%)", "Tariff Max (%)", "Volatility (pp)"],
                 loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(24)
table.scale(1.2, 2.0)
for key, cell in table.get_celld().items():
    cell.set_text_props(fontweight="bold", color="#000000")
    if key[0] == 0:
        cell.set_facecolor("#17BECF")
    else:
        cell.set_facecolor(["#DCEBFA", "#DCF5E3", "#FADCDC", "#E8DCF5"][key[0] - 1])
    cell.set_edgecolor("#000000")
# ax.set_title("Tariff Scenario Parameters")
# save(fig, "step2_tariff_scenario_parameter_table")

# 5) Tariff change proxy distribution per scenario (separate per scenario)
for s in scenarios:
    fig, ax = plt.subplots(figsize=(8,6))
    ax.hist(tariff_change[s], bins=30, color=scenario_colors[s],
            edgecolor="#000000", linewidth=0.8)
    # ax.set_title(f"Tariff Change Proxy Distribution — {s}")
    ax.set_xlabel("Tariff Change Proxy (pp)")
    ax.set_ylabel("Frequency")
    save(fig, f"step2_tariff_change_dist_{s}")

# 6) Market demand index trajectory over episodes
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(np.arange(EPISODES), market_demand, color="#2CA02C", linewidth=2.5)
# ax.set_title("Market Demand Index Trajectory")
ax.set_xlabel("Episode")
ax.set_ylabel("Market Demand Index")
save(fig, "step2_market_demand_trajectory")

# 7) Competitor price trajectory over episodes
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(np.arange(EPISODES), competitor_price, color="#FF7F0E", linewidth=2.5)
# ax.set_title("Competitor Price Trajectory")
ax.set_xlabel("Episode")
ax.set_ylabel("Competitor Price (USD)")
save(fig, "step2_competitor_price_trajectory")

# 8) Production cost trajectory over episodes
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(np.arange(EPISODES), production_cost, color="#D62728", linewidth=2.5)
# ax.set_title("Production Cost Trajectory")
ax.set_xlabel("Episode")
ax.set_ylabel("Production Cost (USD)")
save(fig, "step2_production_cost_trajectory")

# 9) Exporter/importer agent architecture diagram (Actor-Critic with TASR)
fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")

def block(x, y, w, h, text, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                facecolor=face, edgecolor="#000000", linewidth=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=20, fontweight="bold", color="#000000")

block(0.5, 4.5, 2.8, 1.6, "TASR State\nInput", "#17BECF")
block(3.8, 7.0, 2.8, 1.6, "Actor Network\n(policy π)", "#1F77B4")
block(3.8, 2.0, 2.8, 1.6, "Critic Network\n(value V)", "#FF7F0E")
block(7.5, 7.0, 2.8, 1.6, "Continuous\nPrice Action", "#2CA02C")
block(7.5, 2.0, 2.8, 1.6, "Reward\nFeedback", "#D62728")

arrow(3.3, 5.3, 3.8, 7.8, "#000000")
arrow(3.3, 5.3, 3.8, 2.8, "#000000")
arrow(6.6, 7.8, 7.5, 7.8, "#1F77B4")
arrow(6.6, 2.8, 7.5, 2.8, "#FF7F0E")
arrow(8.9, 2.8, 8.9, 7.0, "#D62728")
arrow(7.5, 2.0, 3.8, 2.8, "#9467BD")
# ax.set_title("Actor–Critic Agent Architecture with TASR")
# save(fig, "step2_agent_architecture_diagram")

# 10) Reward function composition diagram
fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
terms = [
    ("Exporter Profit Term", "#1F77B4"),
    ("Importer Cost Term", "#FF7F0E"),
    ("Trade Volume Term", "#2CA02C"),
    ("Pricing Stability Term", "#D62728"),
]
for i, (name, col) in enumerate(terms):
    y = 8.0 - i * 1.8
    block(0.5, y, 4.0, 1.2, name, col)
    arrow(4.6, y + 0.6, 6.5, 5.0, "#000000")
block(6.7, 3.5, 3.5, 3.0, "Total\nReward", "#9467BD")
# ax.set_title("Reward Function Composition")
# save(fig, "step2_reward_function_composition")

# 11) State vector composition diagram (16-feature -> state)
fig, ax = plt.subplots(figsize=(8,6))
ax.axis("off")
groups = [
    ("Identification (5)\nreporter, partner, year,\nhs6, product_category", "#1F77B4"),
    ("Tariff (4)\nmfn, preferential,\napplied, tariff_change", "#FF7F0E"),
    ("Trade (4)\nimport_value, export_value,\nquantity, unit_value", "#2CA02C"),
    ("Market (3)\ndemand, competitor_price,\nproduction_cost", "#D62728"),
]
for i, (txt, col) in enumerate(groups):
    x = 0.5 + i * 3.1
    ax.add_patch(FancyBboxPatch((x, 4.5), 2.8, 3.5, boxstyle="round,pad=0.12",
                                facecolor=col, edgecolor="#000000", linewidth=2))
    ax.text(x + 1.4, 6.25, txt, ha="center", va="center",
            fontsize=18, fontweight="bold", color="#000000")
    arrow(x + 1.4, 4.4, 6.0, 2.2, "#000000")
ax.add_patch(FancyBboxPatch((4.0, 0.5), 4.0, 1.6, boxstyle="round,pad=0.12",
                            facecolor="#17BECF", edgecolor="#000000", linewidth=2))
ax.text(6.0, 1.3, "16-Feature State Vector", ha="center", va="center",
        fontsize=22, fontweight="bold", color="#000000")
# ax.set_title("State Vector Composition (16 Features)")
save(fig, "step2_state_vector_composition")

# 12) Episode reset / initialization flow diagram
fig, ax = plt.subplots(figsize=(8,6))
ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
steps_flow = [
    ("Sample Dataset Record", "#1F77B4"),
    ("Set Tariff Scenario\n(Low/Medium/High/Dynamic)", "#FF7F0E"),
    ("Initialize Market State\n(demand, competitor, cost)", "#2CA02C"),
    ("Reset Agent States\n(exporter, importer)", "#D62728"),
    ("Begin Episode Interaction", "#9467BD"),
]
for i, (txt, col) in enumerate(steps_flow):
    y = 8.2 - i * 1.8
    block(1.0, y, 5.0, 1.2, txt, col)
    if i < len(steps_flow) - 1:
        arrow(3.5, y, 3.5, y - 0.6, "#000000")
# ax.set_title("Episode Reset and Initialization Flow")
# save(fig, "step2_episode_reset_flow")

# 13) Action space range plot (continuous pricing action bounds)
fig, ax = plt.subplots(figsize=(8,6))
low_bound, high_bound = 46.691, 1118.004   # cost min .. competitor max
ax.axhspan(low_bound, high_bound, color="#DCEBFA", alpha=0.8)
ax.axhline(low_bound, color="#D62728", linewidth=3, linestyle="--")
ax.axhline(high_bound, color="#1F77B4", linewidth=3, linestyle="--")
ax.text(0.05, low_bound + 20, f"Lower Bound = ${low_bound:.2f}",
        fontsize=24, fontweight="bold", color="#D62728")
ax.text(0.05, high_bound - 60, f"Upper Bound = ${high_bound:.2f}",
        fontsize=24, fontweight="bold", color="#1F77B4")
# ax.set_title("Continuous Pricing Action Space Bounds")
ax.set_ylabel("Transaction Price (USD)")
ax.set_xticks([])
# save(fig, "step2_action_space_range")

print("Done. All Step 2 figures saved as JPEG (600 dpi).")