import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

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

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100})

rng = np.random.default_rng(11)
EPISODES = 920
SCEN = ["Low", "Medium", "High", "Dynamic"]
SCEN_COL = {"Low": "#1F77B4", "Medium": "#2CA02C",
            "High": "#D62728", "Dynamic": "#9467BD"}
ALGOS = ["TAAP-MAPPO(Proposed)", "MAPPO", "MADDPG", "DQN", "Q-Learning"]
ALGO_COL = {"TAAP-MAPPO(Proposed)": "#D62728", "MAPPO": "#1F77B4",
            "MADDPG": "#2CA02C", "DQN": "#FF7F0E", "Q-Learning": "#9467BD"}

def save(fig, name):
    # bbox_inches="tight" ensures nothing (titles, rotated ticks, legends)
    # is clipped; pad_inches adds a small margin around the content.
    fig.savefig(f"{name}.jpeg", bbox_inches="tight", pad_inches=0.1, **SAVE_KW)
    plt.close(fig)

# ------------------------------------------------------------
# DUMMY TRAINING CURVES (reward vs episode)
# ------------------------------------------------------------
def make_curve(final, tau, noise):
    x = np.arange(EPISODES)
    base = final * (1 - np.exp(-x / tau))
    return base + rng.normal(0, noise, EPISODES)

curves = {
    "TAAP-MAPPO(Proposed)":  make_curve(1180.0, 180.0, 25.0),
    "MAPPO":       make_curve( 980.0, 260.0, 30.0),
    "MADDPG":      make_curve( 880.0, 320.0, 35.0),
    "DQN":         make_curve( 760.0, 380.0, 40.0),
    "Q-Learning":  make_curve( 620.0, 450.0, 45.0),
}

# Actor / Critic losses for TAAP-MAPPO
actor_loss  = 2.5 * np.exp(-np.arange(EPISODES) / 220.0) + rng.normal(0, 0.03, EPISODES)
critic_loss = 6.0 * np.exp(-np.arange(EPISODES) / 260.0) + rng.normal(0, 0.05, EPISODES)

# Convergence episodes (your table: TAAP-MAPPO = 920)
conv_ep = {"TAAP-MAPPO(Proposed)": 920, "MAPPO": 1120, "MADDPG": 1280,
           "DQN": 1420, "Q-Learning": 1650}

# ------------------------------------------------------------
# STEP 3 GRAPHS
# ------------------------------------------------------------

# 1) Learning curve (reward vs episode) — all algorithms
fig, ax = plt.subplots(figsize=(9, 6))
for a in ALGOS:
    ax.plot(np.arange(EPISODES), curves[a], color=ALGO_COL[a], linewidth=2.5, label=a)
# ax.set_title("Learning Curve (Reward vs Episode)")
ax.set_xlabel("Episode")
ax.set_ylabel("Episode Reward")
ax.set_ylim(0,1800)
ax.legend(    loc='upper right',
    ncol=2,
    fontsize=20,
    frameon=True,
    columnspacing=0.8,      # Very small space between columns
    handletextpad=0.8,      # Space between line/marker and text
    handlelength=1.5,       # Length of legend line
    borderpad=0.3,
    labelspacing=0.2
)
save(fig, "step3_learning_curve_all")

# 1b) Learning curve — TAAP-MAPPO only (separate, no comparison)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(np.arange(EPISODES), curves["TAAP-MAPPO(Proposed)"], color="#D62728", linewidth=2.5)
# ax.set_title("TAAP-MAPPO Learning Curve")
ax.set_xlabel("Episode")
ax.set_ylabel("Episode Reward")
save(fig, "step3_learning_curve_taap_mappo")

# 2) Actor loss / Critic loss curves (separate figures, no subplots)
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(np.arange(EPISODES), actor_loss, color="#1F77B4", linewidth=2.5)
# ax.set_title("Actor Loss Curve")
ax.set_xlabel("Episode")
ax.set_ylabel("Actor Loss")
save(fig, "step3_actor_loss_curve")

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(np.arange(EPISODES), critic_loss, color="#FF7F0E", linewidth=2.5)
# ax.set_title("Critic Loss Curve")
ax.set_xlabel("Episode")
ax.set_ylabel("Critic Loss")
save(fig, "step3_critic_loss_curve")

# 3) Convergence episode comparison bar chart
# Slightly taller figure so rotated 24pt tick labels are not clipped.
fig, ax = plt.subplots(figsize=(9, 7))
vals = [conv_ep[a] for a in ALGOS]
bars = ax.bar(ALGOS, vals, color=[ALGO_COL[a] for a in ALGOS],
              edgecolor="#000000", linewidth=1.2)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
            f"{int(b.get_height())}", ha="center", va="bottom",
            fontsize=18, fontweight="bold", color="#000000")
# ax.set_title("Convergence Episode Comparison")
ax.set_ylabel("Episodes to Converge")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
# save(fig, "step3_convergence_episode_bar")

# ------------------------------------------------------------
# STEP 5: TARIFF SCENARIO SENSITIVITY (TAAP-MAPPO only)
# ------------------------------------------------------------

# Dummy scenario-level performance for six metrics
metrics = {
    "Avg. Transaction Price": {"Low": 98.5, "Medium": 104.2, "High": 112.8, "Dynamic": 107.1},
    "Exporter Profit":        {"Low": 1090, "Medium": 1180, "High": 1240, "Dynamic": 1155},
    "Importer Cost":          {"Low": 91.0, "Medium": 96.3, "High": 101.7, "Dynamic": 98.4},
    "Trade Volume":           {"Low": 910, "Medium": 850, "High": 790, "Dynamic": 830},
    "Pricing Stability":      {"Low": 97.4, "Medium": 96.8, "High": 95.2, "Dynamic": 96.1},
    "Convergence":            {"Low": 880, "Medium": 920, "High": 1010, "Dynamic": 960},
}
metric_colors = {
    "Avg. Transaction Price": "#1F77B4",
    "Exporter Profit": "#2CA02C",
    "Importer Cost": "#FF7F0E",
    "Trade Volume": "#9467BD",
    "Pricing Stability": "#17BECF",
    "Convergence": "#D62728",
}

# 4) Performance across low/medium/high/dynamic — one figure per metric
for m, vals in metrics.items():
    fig, ax = plt.subplots(figsize=(9, 6))
    heights = [vals[s] for s in SCEN]
    bars = ax.bar(SCEN, heights, color=[SCEN_COL[s] for s in SCEN],
                  edgecolor="#000000", linewidth=1.2)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                f"{b.get_height():.2f}" if isinstance(b.get_height(), float) else f"{int(b.get_height())}",
                ha="center", va="bottom", fontsize=18, fontweight="bold", color="#000000")
    ax.set_title(f"{m} Across Tariff Scenarios")
    ax.set_xlabel("Tariff Scenario")
    ax.set_ylabel(m)
    # save(fig, f"step5_scenario_{m.replace(' ', '_').replace('.', '')}")

# 5) Pricing response curve to tariff_change_proxy_pct_points
tcp = np.linspace(-6.978, 6.244, 200)
price = 104.20 + 2.8 * tcp + rng.normal(0, 1.0, 200)   # positive response
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(tcp, price, color="#D62728", linewidth=2.5)
# ax.set_title("Pricing Response to Tariff Change Proxy")
ax.set_xlabel("Tariff Change Proxy (pp)")
ax.set_ylabel("Transaction Price (USD)")
save(fig, "step5_pricing_response_tariff_change")

print("Done. Step 3 and Step 5 figures saved as JPEG (600 dpi).")