
import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors


def plot_plddt_boxplot(df_paths, lengths, title='pLDDT Across Design Cycles for Different Lengths', yaxis_label='pLDDT', color_theme='auto'):
    all_results = {}
    for length, df_path in zip(lengths, df_paths):
        df = pd.read_csv(df_path)
        # Special handling for AF3
        if ('af3' in str(df_path).lower()) or ("AF3" in yaxis_label):
            required = {'iteration', 'cycle', 'plddt', 'iptm'}
            df_cols = [c.lower() for c in df.columns]
            colmap = {}
            for key in required:
                for col in df.columns:
                    if col.lower() == key:
                        colmap[key] = col
                        break
            if 'iteration' not in colmap:
                for col in df.columns:
                    if 'iter' in col.lower():
                        colmap['iteration'] = col
                        break
            if 'cycle' not in colmap:
                for col in df.columns:
                    if 'cycle' in col.lower():
                        colmap['cycle'] = col
                        break
            if 'plddt' not in colmap:
                for col in df.columns:
                    if 'plddt' in col.lower():
                        colmap['plddt'] = col
                        break
            if 'iptm' not in colmap:
                for col in df.columns:
                    if 'iptm' in col.lower():
                        colmap['iptm'] = col
                        break

            # Group data by cycle
            cycles_raw = df[colmap['cycle']].unique()
            try:
                cycles = sorted([int(c) for c in cycles_raw])
            except Exception:
                cycles = sorted(cycles_raw)
            result = {i: [] for i in cycles}
            for _, row in df.iterrows():
                c = row[colmap['cycle']]
                ic = int(c)
                result[ic].append(row[colmap['plddt']])
            # Standardize cycle indices to 0..N-1, and convert pLDDT to [0,1] range (if needed)
            all_cyc = sorted(result.keys())
            normalized = {}
            for i, cyc in enumerate(all_cyc):
                vals = result[cyc]
                # If pLDDT values are over 10, assume [0,100], scale to [0,1]
                vals = [v/100 if v > 10 else v for v in vals]
                normalized[i] = vals
            result = normalized
        else:
            result = {i: [] for i in range(8)}
            for _, row in df.iterrows():
                for i in range(8):
                    try:
                        val = row[f'cycle_{i}_plddt']
                        val = val/100 if val > 10 else val
                        result[i].append(val)
                    except KeyError:
                        pass
        all_results[length] = result

    def _get_ncycles(res):
        if not isinstance(res, dict) or not res:
            return 0
        valid_keys = [k for k in res.keys() if isinstance(k, int)]
        if not valid_keys:
            return 0
        return max(valid_keys) + 1

    n_cycles = max([_get_ncycles(x) for x in all_results.values()])

    plt.figure(figsize=(6,4), dpi=200)
    box_positions = []
    box_data = []

    group_spacing = 3
    box_width = 0.3

    for i, length in enumerate(lengths):
        result = all_results[length]
        for j in range(n_cycles):
            box_positions.append(i * group_spacing + j * box_width)
            if j in result:
                box_data.append(result[j])
            else:
                box_data.append([])

    if color_theme == 'auto':
        is_chai = (
            ("chai" in yaxis_label.lower())
            or any("chai" in str(p).lower() for p in df_paths)
        )
        cmap = "YlGnBu" if is_chai else "RdPu"
    else:
        cmap = color_theme

    
    if hasattr(matplotlib, "colormaps"):
        cmap_obj = matplotlib.colormaps[cmap]
    else:
        cmap_obj = plt.cm.get_cmap(cmap)
    colors = [cmap_obj((j+2)/ (n_cycles+1)) for j in range(n_cycles)]

    bp = plt.boxplot(
        box_data,
        positions=box_positions,
        widths=box_width * 0.8, 
        patch_artist=True,
        boxprops=dict(facecolor='none', color='black', edgecolor='black', linewidth=1.5),
        medianprops=dict(color='black', linewidth=2),
        meanline=False,
        showmeans=False,
        meanprops=dict(linestyle='--', linewidth=2, color='red')
    )

    for patch, color in zip(bp['boxes'], colors * len(lengths)):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.5)

    plt.xlabel('RNA Length')
    plt.ylabel(yaxis_label)

    x_tick_positions = [i * group_spacing + (n_cycles-1)/2 * box_width for i in range(len(lengths))]
    plt.xticks(x_tick_positions, lengths)

    for i in range(len(lengths) - 1):
        line_position = (i + 0.5) * group_spacing + (n_cycles-1)/2 * box_width
        plt.axvline(x=line_position, color='gray', linestyle='-', alpha=0.5, linewidth=1)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[j], alpha=0.7, label=f'Cycle {j}', edgecolor='black', linewidth=1.5) for j in range(n_cycles)]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1), fontsize='small', frameon=False)

    # Find the global limits of box data to auto-set ylims
    all_vals = []
    for data in box_data:
        all_vals.extend(data)
    if all_vals:
        y_min = min(all_vals)
        y_max = max(all_vals)
        # Give a margin above/below for box edges
        margin = (y_max - y_min) * 0.1
        plt.ylim(max(0, y_min - margin), min(1.02, y_max + margin))
    else:
        plt.ylim(0, 1)
    plt.tight_layout()
    # For AF3, display y-axis as [0, 1] with ticks at 0.1 interval
    ax = plt.gca()
    if ("AF3" in yaxis_label) or ("af3" in yaxis_label.lower()):
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    plt.title(title)
    plt.show()


def plot_plddt_rmsd_comparison(df_boltz, df_diffuse, df_chai, df_rf, df_af3):
    # Add method labels to each dataframe
    df_boltz_labeled = df_boltz.copy()
    df_boltz_labeled["method"] = "Boltz-2"

    df_diffuse_labeled = df_diffuse.copy()
    df_diffuse_labeled["method"] = "Boltz-2-400 steps"

    df_chai_labeled = df_chai.copy()
    df_chai_labeled["method"] = "Chai-1"

    df_rf_labeled = df_rf.copy()
    df_rf_labeled["method"] = "RFdiffusion-1"

    df_af3_labeled = df_af3.copy()
    df_af3_labeled["method"] = "AF3"

    # Combine all dataframes
    df_combined = pd.concat(
        [
            df_boltz_labeled,
            df_diffuse_labeled,
            df_chai_labeled,
            df_af3_labeled,
            df_rf_labeled,
        ],
        ignore_index=True,
    )

    # Define custom color palette
    custom_palette = ["salmon", "mediumpurple", "cornflowerblue", "#DC143C", "gray"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5), dpi=300)

    # Plot pLDDT comparison
    df_filtered = df_combined.dropna(subset=["length", "plddt"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="plddt",
        hue="method",
        ax=ax1,
        palette=custom_palette,
        showfliers=False,
    )
    ax1.set_xlabel("Length of Protein", fontsize=12)
    ax1.set_ylabel("pLDDT", fontsize=12)
    ax1.set_ylim(0.3, 1)
    ax1.tick_params(axis="x", rotation=45)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.1, 1.3), ncol=2)

    # Plot RMSD comparison
    df_filtered = df_combined.dropna(subset=["length", "rmsd"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="rmsd",
        hue="method",
        ax=ax2,
        palette=custom_palette,
        showfliers=False,
    )
    ax2.set_xlabel("Length of Protein", fontsize=12)
    ax2.set_ylabel("RMSD", fontsize=12)
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend().set_visible(False)

    # Remove top and right spines
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()

import pandas as pd
import matplotlib.pyplot as plt


def plot_plddt_rmsd_comparison(df_boltz, df_diffuse, df_chai, df_rf):
    # Add method labels to each dataframe
    df_boltz_labeled = df_boltz.copy()
    df_boltz_labeled["method"] = "Boltz-2"

    df_diffuse_labeled = df_diffuse.copy()
    df_diffuse_labeled["method"] = "Boltz-2-400 steps"

    df_chai_labeled = df_chai.copy()
    df_chai_labeled["method"] = "Chai-1"

    df_rf_labeled = df_rf.copy()
    df_rf_labeled["method"] = "RFdiffusion-1"

    # Combine all dataframes
    df_combined = pd.concat(
        [df_boltz_labeled, df_diffuse_labeled, df_chai_labeled, df_rf_labeled],
        ignore_index=True,
    )

    # Define custom color palette
    custom_palette = ["salmon", "mediumpurple", "cornflowerblue", "gray"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5), dpi=300)

    # Plot pLDDT comparison
    df_filtered = df_combined.dropna(subset=["length", "plddt"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="plddt",
        hue="method",
        ax=ax1,
        palette=custom_palette,
        showfliers=False,
    )
    ax1.set_xlabel("Length of Protein", fontsize=12)
    ax1.set_ylabel("pLDDT", fontsize=12)
    ax1.set_ylim(0.3, 1)
    ax1.tick_params(axis="x", rotation=45)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.1, 1.3), ncol=2)

    # Plot RMSD comparison
    df_filtered = df_combined.dropna(subset=["length", "rmsd"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="rmsd",
        hue="method",
        ax=ax2,
        palette=custom_palette,
        showfliers=False,
    )
    ax2.set_xlabel("Length of Protein", fontsize=12)
    ax2.set_ylabel("RMSD", fontsize=12)
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend().set_visible(False)

    # Remove top and right spines
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()


plot_plddt_rmsd_comparison(df_rmsd, df_rmsd_diffuse_400, df_rmsd_chai, df_rmsd_rf)


def plot_all_metrics_comparison(
    df_boltz,
    df_diffuse,
    df_chai,
    df_rfd,
    df_af3,
    df_tm_boltz,
    df_tm_diffuse,
    df_tm_chai,
    df_tm_rfd,
    df_tm_af3,
):
    # Add method labels to each dataframe
    df_boltz_labeled = df_boltz.copy()
    df_boltz_labeled["method"] = "Boltz-2"

    df_diffuse_labeled = df_diffuse.copy()
    df_diffuse_labeled["method"] = "Boltz-2-400 steps"

    df_chai_labeled = df_chai.copy()
    df_chai_labeled["method"] = "Chai-1"

    df_rfd_labeled = df_rfd.copy()
    df_rfd_labeled["method"] = "RFDiffusion"

    df_af3_labeled = df_af3.copy()
    df_af3_labeled["method"] = "AF3"

    # Add method labels to TM score dataframes
    df_tm_boltz_labeled = df_tm_boltz.copy()
    df_tm_boltz_labeled["method"] = "Boltz-2"

    df_tm_diffuse_labeled = df_tm_diffuse.copy()
    df_tm_diffuse_labeled["method"] = "Boltz-2-400 steps"

    df_tm_chai_labeled = df_tm_chai.copy()
    df_tm_chai_labeled["method"] = "Chai-1"

    df_tm_af3_labeled = df_tm_af3.copy()
    df_tm_af3_labeled["method"] = "AF3"

    df_tm_rfd_labeled = df_tm_rfd.copy()
    df_tm_rfd_labeled["method"] = "RFDiffusion"

    print(len(df_tm_af3_labeled))

    # Combine dataframes
    df_combined = pd.concat(
        [
            df_boltz_labeled,
            df_diffuse_labeled,
            df_chai_labeled,
            df_af3_labeled,
            df_rfd_labeled,
        ],
        ignore_index=True,
    )
    df_tm_combined = pd.concat(
        [
            df_tm_boltz_labeled,
            df_tm_diffuse_labeled,
            df_tm_chai_labeled,
            df_tm_af3_labeled,
            df_tm_rfd_labeled,
        ],
        ignore_index=True,
    )

    # Define custom color palette
    print(df_combined["method"].unique())
    custom_palette = ["salmon", "mediumpurple", "cornflowerblue", "#DC143C", "gray"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.5), dpi=300)

    # Plot pLDDT comparison
    df_filtered = df_combined.dropna(subset=["length", "plddt"])
    print(df_filtered["method"].unique())
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="plddt",
        hue="method",
        ax=ax1,
        palette=custom_palette,
        showfliers=False,
    )
    ax1.set_xlabel("Length of Protein", fontsize=12)
    ax1.set_ylabel("Boltz-2 pLDDT", fontsize=12)
    ax1.set_ylim(0.3, 1)
    ax1.tick_params(axis="x", rotation=45)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.1, 1.3), ncol=2)

    # Plot RMSD comparison
    df_filtered = df_combined.dropna(subset=["length", "rmsd"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="rmsd",
        hue="method",
        ax=ax2,
        palette=custom_palette,
        showfliers=False,
    )
    ax2.set_xlabel("Length of Protein", fontsize=12)
    ax2.set_ylabel("RMSD", fontsize=12)
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend().set_visible(False)

    # Plot TM Score comparison
    df_filtered = df_tm_combined.dropna(subset=["length", "tm_score1"])
    sns.boxplot(
        data=df_filtered,
        x="length",
        y="tm_score1",
        hue="method",
        ax=ax3,
        palette=custom_palette,
        showfliers=False,
    )
    ax3.set_xlabel("Length of Protein", fontsize=12)
    ax3.set_ylabel("TM Score", fontsize=12)
    ax3.tick_params(axis="x", rotation=45)
    ax3.legend().set_visible(False)

    # Remove top and right spines
    for ax in [ax1, ax2, ax3]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()




colors = [
    "#feebe2",
    "#fcc5c0",
    "#fa9fb5",
    "#f768a1",
    "#c51b8a",
    "#7a0177",
    "#49006a",  
    "#260042",  
]

box_alpha = 0.7  # Set color alpha to 0.7

# Prepare data for side-by-side box plots
lengths = sorted(df["length"].dropna().unique(), key=lambda x: int(x))
positions = []
box_data = []
labels = []

for i, length in enumerate(lengths):
    # Select tm_score1 for this length
    data = df[df["length"] == length]["tm_score1"].dropna()
    positions.append(i * 2 + 1)
    box_data.append(data)
    labels.append(str(length))

fig, ax = plt.subplots(1, 1, figsize=(4, 3), dpi=300)

# Create box plots with no outliers showing
bp = ax.boxplot(
    box_data, positions=positions, widths=0.8, patch_artist=True, showfliers=False,
)

# Color the boxes with RdPu gradation (last is #7a0177) with alpha=0.7
for i, patch in enumerate(bp["boxes"]):
    color = colors[min(i, len(colors) - 1)]
    rgba = mcolors.to_rgba(color, alpha=box_alpha)
    patch.set_facecolor(rgba)

# Set median lines to black
for median in bp["medians"]:
    median.set_color("black")
    median.set_linewidth(2)

# Set x-axis labels at the center of each length group
ax.set_xticks(positions)
ax.set_xticklabels(labels)
ax.set_xlabel("Length")
ax.set_ylabel("TM-score (Cycle 5 vs AF3)")
ax.set_ylim([0, 1])
# ax.set_title('TM-score1 Distribution by Length')
ax.grid(True, alpha=0.3)

# Remove top and right spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()

