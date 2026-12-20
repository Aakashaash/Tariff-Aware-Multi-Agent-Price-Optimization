import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator

# ------------------------------------------------------------
# GLOBAL STYLE: Times New Roman, bold, 24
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
mpl.rcParams["figure.titlesize"] = 24

SAVE_KW = dict(format="jpeg", dpi=600, pil_kwargs={"quality": 100}, bbox_inches="tight")

# ------------------------------------------------------------
# DUMMY DATA (matches your described dataset structure)
# ------------------------------------------------------------
rng = np.random.default_rng(42)
N = 50000

countries = ["India", "China", "Japan", "Germany", "USA",
             "UK", "France", "South Korea", "Australia", "Brazil"]
hs6 = ["847130", "851713", "854231", "870323", "610910",
       "620342", "100630", "090111", "300490", "940360"]
years = list(range(2015, 2025))

df = pd.DataFrame({
    "reporter_country": rng.choice(countries, N),
    "partner_country": rng.choice(countries, N),
    "year": rng.choice(years, N),
    "hs6_code": rng.choice(hs6, N),
    "mfn_applied_tariff_pct": rng.uniform(0.034, 35.0, N),
    "preferential_tariff_pct": rng.uniform(0.017, 34.991, N),
    "applied_tariff_pct": rng.uniform(0.021, 35.0, N),
    "tariff_change_proxy_pct_points": rng.uniform(-6.978, 6.244, N),
    "import_value_usd": rng.uniform(732.96, 3239032.23, N),
    "export_value_usd": rng.uniform(790.16, 3132105.50, N),
    "import_quantity_units": rng.integers(1, 20993, N),
    "unit_import_value_usd": rng.uniform(79.97, 1185.25, N),
    "market_demand_index_simulated": rng.uniform(27.638, 100.0, N),
    "competitor_price_usd_simulated": rng.uniform(75.753, 1118.004, N),
    "production_cost_usd_simulated": rng.uniform(46.691, 865.772, N),
})

num_cols = ["mfn_applied_tariff_pct", "preferential_tariff_pct", "applied_tariff_pct",
            "tariff_change_proxy_pct_points", "import_value_usd", "export_value_usd",
            "import_quantity_units", "unit_import_value_usd",
            "market_demand_index_simulated", "competitor_price_usd_simulated",
            "production_cost_usd_simulated"]

# Tariff scenario labels (dummy)
df["tariff_scenario"] = pd.cut(df["applied_tariff_pct"],
                               bins=[0, 5, 15, 35],
                               labels=["Low", "Medium", "High"])

# ------------------------------------------------------------
# HELPER
# ------------------------------------------------------------
def save(fig, name):
    fig.savefig(f"{name}.jpeg", **SAVE_KW)
    plt.close(fig)

# ============================================================
# OLD GRAPHS
# ============================================================

# 1) Feature distribution histograms / box plots (separate per feature)
for col in num_cols:
    fig, ax = plt.subplots(figsize=(8,6))
    ax.hist(df[col], bins=40, color="#1F77B4", edgecolor="#000000", linewidth=0.6)
    # ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    save(fig, f"step1_hist_{col}")

    fig, ax = plt.subplots(figsize=(8,6))
    ax.boxplot(df[col].values, patch_artist=True,
               boxprops=dict(facecolor="#0D10D6", color="#000000"),
               medianprops=dict(color="#D62728", linewidth=2),
               whiskerprops=dict(color="#000000"),
               capprops=dict(color="#000000"),
               flierprops=dict(marker="o", markerfacecolor="#FF7F0E",
                               markeredgecolor="#000000", markersize=4))
    # ax.set_title(f"Box Plot of {col}")
    ax.set_ylabel(col)
    save(fig, f"step1_box_{col}")

# 2) Correlation heatmap
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8,6))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(num_cols)))
ax.set_yticks(range(len(num_cols)))
ax.set_xticklabels(num_cols, rotation=90,fontsize=20)
ax.set_yticklabels(num_cols,fontsize=20)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="#000000")
# ax.set_title("Correlation Heatmap of Numeric Features")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
save(fig, "step1_correlation_heatmap")

# 3) Tariff scenario distribution plot
scen_counts = df["tariff_scenario"].value_counts().reindex(
    ["Low", "Medium", "High"]
)

fig, ax = plt.subplots(figsize=(8, 6))

colors = ["#1F77B4", "#FF7F0E", "#D62728"]
markers = ["o", "s", "^"]

x = range(len(scen_counts))

for i, (scenario, count) in enumerate(scen_counts.items()):
    # Lollipop stem
    ax.vlines(
        i, 0, count,
        color=colors[i],
        linewidth=3,
        alpha=0.75
    )

    # Different scatter patterns
    ax.scatter(
        i, count,
        color=colors[i],
        marker=markers[i],
        s=250,
        edgecolor="black",
        linewidth=1.2,
        zorder=3
    )

    # Value labels
    ax.text(
        i, count + max(scen_counts.values) * 0.025,
        f"{int(count)} ",
        ha="center",
        va="bottom",
        fontsize=15,
        fontweight="bold"
    )

ax.set_xticks(list(x))
ax.set_xticklabels(scen_counts.index, fontsize=24)

ax.set_xlabel("Tariff Scenario", fontsize=24)
ax.set_ylabel("Number of Records", fontsize=24)

# Clean styling
# ax.spines["top"].set_visible(False)
# ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_ylim(0, max(scen_counts.values) * 1.15)

plt.tight_layout()
save(fig, "step1_tariff_scenario_lollipop")

# ============================================================
# ADDITIONAL GRAPHS
# ============================================================

# 4) Missing-value / duplicate audit summary figure
audit = pd.DataFrame({
    "Check": ["Missing Values", "Duplicate Rows"],
    "Count": [int(df.isna().sum().sum()), int(df.duplicated().sum())]
})
fig, ax = plt.subplots(figsize=(8,6))
bars = ax.bar(audit["Check"], audit["Count"],
              color=["#2CA02C", "#9467BD"], edgecolor="#000000", linewidth=1.2)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height(),
            f"{int(b.get_height())}", ha="center", va="bottom", fontsize=18, fontweight="bold")
# ax.set_title("Missing-Value and Duplicate Audit")
ax.set_ylabel("Count")
save(fig, "step1_audit_summary")

# 5) Per-country record count
cc = df["reporter_country"].value_counts()

fig, ax = plt.subplots(figsize=(8, 6))

patterns = ['/', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*']
colors = ["#1F77B4"] * len(cc)

bars = ax.bar(
    cc.index,
    cc.values,
    color=colors,
    edgecolor="#000000",
    linewidth=1.0
)

for i, bar in enumerate(bars):
    bar.set_hatch(patterns[i % len(patterns)])

ax.set_xlabel("Reporter Country")
ax.set_ylabel("Number of Records")

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

save(fig, "step1_records_per_country")
# 6) Per-product record count
pc = df["hs6_code"].value_counts()

fig, ax = plt.subplots(figsize=(8, 6))

# Lollipop stems
ax.vlines(
    x=pc.index,
    ymin=0,
    ymax=pc.values,
    color="#FF7F0E",
    linewidth=1.5
)

# Lollipop heads
ax.scatter(
    pc.index,
    pc.values,
    color="#FF7F0E",
    edgecolor="#000000",
    linewidth=0.8,
    s=55,
    zorder=3
)

ax.set_xlabel("HS6 Code")
ax.set_ylabel("Number of Records")

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

save(fig, "step1_records_per_product")

# 7) Per-year record count
yc = df["year"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8,6))
ax.plot(yc.index, yc.values, marker="o", color="#2CA02C", linewidth=3, markersize=10)
# ax.set_title("Records per Year (2015–2024)")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Records")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
save(fig, "step1_records_per_year")

# 8) Tariff rate distribution by product category (violin)
fig, ax = plt.subplots(figsize=(8,6))
data = [df.loc[df["hs6_code"] == h, "applied_tariff_pct"].values for h in hs6]
parts = ax.violinplot(data, showmeans=True, showmedians=True)
for pc_ in parts["bodies"]:
    pc_.set_facecolor("#17BECF")
    pc_.set_edgecolor("#000000")
    pc_.set_alpha(0.8)
ax.set_xticks(range(1, len(hs6) + 1))
ax.set_xticklabels(hs6, rotation=45, ha="right")
# ax.set_title("Applied Tariff Rate Distribution by Product Category")
ax.set_xlabel("HS6 Code")
ax.set_ylabel("Applied Tariff (%)")
save(fig, "step1_tariff_violin_by_product")

# 9) Import value vs import quantity scatter
fig, ax = plt.subplots(figsize=(8,6))
ax.scatter(df["import_quantity_units"].values[:5000],
           df["import_value_usd"].values[:5000],
           s=10, color="#1F77B4", alpha=0.4, edgecolor="none")
# ax.set_title("Import Value vs Import Quantity")
ax.set_xlabel("Import Quantity (Units)")
ax.set_ylabel("Import Value (USD)")
save(fig, "step1_import_value_vs_quantity")

# 10) Unit import value distribution by country
fig, ax = plt.subplots(figsize=(8,6))
data = [df.loc[df["reporter_country"] == c, "unit_import_value_usd"].values for c in countries]
bp = ax.boxplot(data, patch_artist=True,
                boxprops=dict(facecolor="#8C564B", color="#000000"),
                medianprops=dict(color="#D62728", linewidth=2),
                whiskerprops=dict(color="#000000"),
                capprops=dict(color="#000000"))
ax.set_xticks(range(1, len(countries) + 1))
ax.set_xticklabels(countries, rotation=45, ha="right")
# ax.set_title("Unit Import Value Distribution by Country")
ax.set_ylabel("Unit Import Value (USD)")
save(fig, "step1_unit_value_by_country")

# 11) Min-Max normalization before/after
col = "import_value_usd"
before = df[col].values
after = (before - before.min()) / (before.max() - before.min())
fig, ax = plt.subplots(figsize=(8,6))
ax.hist(before, bins=40, alpha=0.6, color="#FF7F0E", edgecolor="#000000", label="Before")
ax.hist(after, bins=40, alpha=0.6, color="#1F77B4", edgecolor="#000000", label="After")
# ax.set_title(f"Min-Max Normalization: {col}")
ax.set_xlabel("Value")
ax.set_ylabel("Frequency")
ax.legend()
# save(fig, "step1_minmax_before_after")

# 12) Categorical encoding mapping diagram (text figure)
fig, ax = plt.subplots(figsize=(8,6))
ax.axis("off")
lines = [
    "Categorical Encoding Mapping",
    "",
    "reporter_country -> integer code 0..9",
    "partner_country  -> integer code 0..9",
    "hs6_code         -> integer code 0..9",
    "product_category -> integer code 0..9",
    "year             -> kept numeric (2015..2024)",
]
for i, t in enumerate(lines):
    ax.text(0.02, 0.95 - i * 0.12, t, fontsize=24, fontweight="bold",
            color="#000000", transform=ax.transAxes)
# ax.set_title("Categorical Encoding Mapping")
# save(fig, "step1_categorical_encoding_map")

# 13) Pairwise scatter matrix of key numeric features (separate figures per pair)
key = ["applied_tariff_pct", "import_value_usd", "unit_import_value_usd",
       "market_demand_index_simulated", "competitor_price_usd_simulated",
       "production_cost_usd_simulated"]
for i in range(len(key)):
    for j in range(i + 1, len(key)):
        fig, ax = plt.subplots(figsize=(8,6))
        ax.scatter(df[key[i]].values[:5000], df[key[j]].values[:5000],
                   s=10, color="#9467BD", alpha=0.4, edgecolor="none")
        # ax.set_title(f"{key[i]} vs {key[j]}")
        ax.set_xlabel(key[i])
        ax.set_ylabel(key[j])
        save(fig, f"step1_scatter_{key[i]}_vs_{key[j]}")

print("Done. All Step 1 figures saved as JPEG (600 dpi).")