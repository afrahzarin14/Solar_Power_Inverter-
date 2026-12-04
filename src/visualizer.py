
"""
Project 14: Solar PV Inverter Diagnostics
Visualization module: Q10, Q11 and Q12

Q10: Matplotlib diurnal generation and irradiation envelope
Q11: Seaborn efficiency boxplots and temperature regression
Q12: Plotly interactive inverter dashboard
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# SECTION 1: DATA VALIDATION AND PREPARATION
# ============================================================

REQUIRED_COLUMNS = [
    "DATE_TIME",
    "SOURCE_KEY",
    "DC_POWER",
    "AC_POWER",
    "MODULE_TEMPERATURE",
    "IRRADIATION"
]


def validate_columns(data):
    """Check whether all required dataset columns are available."""

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    return True


def copy_dataset(data):
    """Create a copy so that the original dataset remains unchanged."""

    return data.copy()


def convert_timestamps(data):
    """Convert timestamp strings into datetime objects."""

    data["DATE_TIME"] = pd.to_datetime(
        data["DATE_TIME"],
        errors="coerce",
        dayfirst=True
    )

    return data


def convert_measurements(data):
    """Convert power, temperature and irradiation into numbers."""

    numeric_columns = [
        "DC_POWER",
        "AC_POWER",
        "MODULE_TEMPERATURE",
        "IRRADIATION"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


def remove_invalid_rows(data):
    """
    Remove rows with invalid timestamps, missing inverter IDs
    or missing numerical measurements.
    """

    data = data.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    # Remove impossible negative power and irradiation readings.
    data = data[
        (data["DC_POWER"] >= 0) &
        (data["AC_POWER"] >= 0) &
        (data["IRRADIATION"] >= 0)
    ].copy()

    return data


def calculate_efficiency(data):
    """
    Calculate conversion efficiency for every observation vector.

    Efficiency = AC_POWER / DC_POWER

    DC_POWER must be greater than zero to avoid division by zero.
    """

    dc = data["DC_POWER"].to_numpy(dtype=float)
    ac = data["AC_POWER"].to_numpy(dtype=float)

    efficiency = np.divide(
        ac,
        dc,
        out=np.full(len(data), np.nan),
        where=dc > 0
    )

    data["conversion_efficiency"] = efficiency

    return data


def extract_time_features(data):
    """Extract hour and calendar date from each timestamp."""

    data["HOUR"] = data["DATE_TIME"].dt.hour
    data["DATE"] = data["DATE_TIME"].dt.date

    return data


def prepare_data(data):
    """
    Execute all preprocessing transformations in sequence.

    Original dataset X -> cleaned and transformed dataset X'.
    """

    validate_columns(data)

    data = copy_dataset(data)
    data = convert_timestamps(data)
    data = convert_measurements(data)
    data = remove_invalid_rows(data)
    data = calculate_efficiency(data)
    data = extract_time_features(data)

    data = data.sort_values("DATE_TIME").reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid observations remain after cleaning.")

    print(f"Valid observations: {len(data)}")
    print(f"Number of inverters: {data['SOURCE_KEY'].nunique()}")

    return data


# ============================================================
# SECTION 2: GROUPING AND AGGREGATION
# ============================================================

def group_rows_by_hour(data):
    """
    Partition observation vectors into groups based on hour.

    G_h = all rows whose HOUR equals h.
    """

    return data.groupby("HOUR", sort=True)


def calculate_hourly_means(data):
    """
    Calculate mean DC power, AC power and irradiation
    for each hourly group.
    """

    hourly_groups = group_rows_by_hour(data)

    hourly = hourly_groups.agg(
        DC_POWER=("DC_POWER", "mean"),
        AC_POWER=("AC_POWER", "mean"),
        IRRADIATION=("IRRADIATION", "mean")
    ).reset_index()

    return hourly.sort_values("HOUR")


def group_rows_by_inverter(data):
    """
    Partition the complete dataset into individual inverter groups.
    """

    return {
        str(inverter): group.copy()
        for inverter, group in data.groupby("SOURCE_KEY")
    }


# ============================================================
# SECTION 3: Q10 - MATPLOTLIB DIURNAL GENERATION
# ============================================================

def plot_diurnal_generation(data, figures_dir):
    """
    Q10:
    Plot average DC and AC generation across 24 hours.

    Irradiation is displayed using a secondary Y-axis.
    """

    hourly = calculate_hourly_means(data)

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Primary Y-axis: DC and AC power.
    line1 = ax1.plot(
        hourly["HOUR"],
        hourly["DC_POWER"],
        marker="o",
        label="Average DC Power"
    )

    line2 = ax1.plot(
        hourly["HOUR"],
        hourly["AC_POWER"],
        marker="s",
        label="Average AC Power"
    )

    ax1.set_xlabel("Hour of the Day")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title("Solar Inverter Diurnal Generation Analysis")
    ax1.set_xticks(range(24))
    ax1.grid(alpha=0.3)

    # Secondary Y-axis: solar irradiation.
    ax2 = ax1.twinx()

    line3 = ax2.plot(
        hourly["HOUR"],
        hourly["IRRADIATION"],
        color="green",
        linestyle="--",
        marker="^",
        label="Average Irradiation"
    )

    ax2.fill_between(
        hourly["HOUR"],
        hourly["IRRADIATION"],
        alpha=0.15,
        color="green"
    )

    ax2.set_ylabel("Irradiation")

    # Combine legends from both axes.
    lines = line1 + line2 + line3
    labels = [line.get_label() for line in lines]

    ax1.legend(lines, labels, loc="upper left")

    fig.tight_layout()

    output = figures_dir / "primary_envelope.png"

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Q10 generated: {output}")

    return output


# ============================================================
# SECTION 4: Q11 - SEABORN EFFICIENCY BOXPLOTS
# ============================================================

def prepare_efficiency_data(data):
    """Select valid, finite conversion efficiency observations."""

    result = data.dropna(
        subset=["conversion_efficiency"]
    ).copy()

    result = result[
        np.isfinite(result["conversion_efficiency"])
    ]

    result["SOURCE_KEY"] = result["SOURCE_KEY"].astype(str)

    return result


def plot_efficiency_boxplots(data, figures_dir):
    """
    Q11:
    Compare conversion efficiency distributions across inverters.

    Each inverter contributes one efficiency vector.
    """

    efficiency_data = prepare_efficiency_data(data)

    fig, ax = plt.subplots(figsize=(15, 7))

    sns.boxplot(
        data=efficiency_data,
        x="SOURCE_KEY",
        y="conversion_efficiency",
        ax=ax
    )

    ax.set_title("Conversion Efficiency Across Solar Inverters")
    ax.set_xlabel("Inverter ID")
    ax.set_ylabel("Conversion Efficiency")

    plt.xticks(rotation=90)
    plt.tight_layout()

    output = figures_dir / "inverter_efficiency_boxplots.png"

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Q11 boxplot generated: {output}")

    return output


# ============================================================
# SECTION 5: Q11 - TEMPERATURE AND EFFICIENCY REGRESSION
# ============================================================

def select_temperature_efficiency_vectors(data):
    """
    Extract two-dimensional observation vectors:

    (MODULE_TEMPERATURE, conversion_efficiency)
    """

    result = data[
        ["MODULE_TEMPERATURE", "conversion_efficiency"]
    ].replace([np.inf, -np.inf], np.nan).dropna()

    # Limit plotting to 30,000 observations for performance.
    if len(result) > 30000:
        result = result.sample(
            n=30000,
            random_state=42
        )

    return result


def plot_temperature_efficiency_regression(data, figures_dir):
    """
    Plot temperature against conversion efficiency.

    The regression line shows their statistical relationship.
    """

    vectors = select_temperature_efficiency_vectors(data)

    grid = sns.jointplot(
        data=vectors,
        x="MODULE_TEMPERATURE",
        y="conversion_efficiency",
        kind="reg",
        height=8,
        scatter_kws={"alpha": 0.35, "s": 12}
    )

    grid.fig.suptitle(
        "Module Temperature vs Conversion Efficiency",
        y=1.02
    )

    output = figures_dir / "temperature_efficiency_jointplot.png"

    grid.fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(grid.fig)

    print(f"Q11 regression generated: {output}")

    return output


# ============================================================
# SECTION 6: Q12 - INVERTER TIME-SERIES MAPPING
# ============================================================

def create_dashboard_figure():
    """Create a Plotly dashboard with two visualization panels."""

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "AC Power Generation by Inverter",
            "Inverter Conversion Efficiency Heatmap"
        ),
        vertical_spacing=0.15,
        row_heights=[0.60, 0.40]
    )

    return fig


def add_inverter_time_series(fig, inverter_groups):
    """
    Add one interactive AC generation line for each inverter.

    Each inverter group is mapped from timestamp to AC power.
    """

    for inverter, group in inverter_groups.items():

        group = group.sort_values("DATE_TIME")

        custom_data = np.column_stack([
            group["DC_POWER"],
            group["MODULE_TEMPERATURE"],
            group["IRRADIATION"],
            group["conversion_efficiency"]
        ])

        fig.add_trace(
            go.Scatter(
                x=group["DATE_TIME"],
                y=group["AC_POWER"],
                mode="lines",
                name=inverter,
                legendgroup=inverter,
                customdata=custom_data,
                hovertemplate=(
                    "Time: %{x}<br>"
                    "AC Power: %{y:.2f} kW<br>"
                    "DC Power: %{customdata[0]:.2f} kW<br>"
                    "Module Temperature: %{customdata[1]:.2f} °C<br>"
                    "Irradiation: %{customdata[2]:.3f}<br>"
                    "Efficiency: %{customdata[3]:.3f}"
                    "<extra>%{fullData.name}</extra>"
                )
            ),
            row=1,
            col=1
        )


# ============================================================
# SECTION 7: Q12 - EFFICIENCY MATRIX
# ============================================================

def build_inverter_hour_efficiency_matrix(data):
    """
    Convert observation vectors into a two-dimensional matrix.

    Rows    = Inverter IDs
    Columns = Hours
    Values  = Mean conversion efficiency

    M[s,h] = mean efficiency for inverter s during hour h.
    """

    matrix = data.pivot_table(
        index="SOURCE_KEY",
        columns="HOUR",
        values="conversion_efficiency",
        aggfunc="mean"
    )

    # Keep all 24 hour positions, even when some are missing.
    matrix = matrix.reindex(columns=range(24))

    return matrix


def add_efficiency_heatmap(fig, matrix):
    """Represent the inverter-hour matrix as an interactive heatmap."""

    fig.add_trace(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=matrix.columns.tolist(),
            y=matrix.index.astype(str).tolist(),
            colorscale="Viridis",
            colorbar=dict(title="Efficiency"),
            hovertemplate=(
                "Inverter: %{y}<br>"
                "Hour: %{x}<br>"
                "Mean Efficiency: %{z:.3f}"
                "<extra></extra>"
            )
        ),
        row=2,
        col=1
    )


# ============================================================
# SECTION 8: Q12 - DASHBOARD EXPORT
# ============================================================

def export_dashboard(fig, report_dir):
    """Configure interactivity and export standalone HTML."""

    fig.update_layout(
        title="Solar PV Inverter Interactive Diagnostics Dashboard",
        height=1000,
        template="plotly_white",
        hovermode="x unified",
        legend_title="Select Inverters",
        margin=dict(l=80, r=80, t=100, b=80)
    )

    # Interactive time slider for the generation chart.
    fig.update_xaxes(
        title_text="Date and Time",
        rangeslider_visible=True,
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="AC Power (kW)",
        row=1,
        col=1
    )

    fig.update_xaxes(
        title_text="Hour of the Day",
        row=2,
        col=1
    )

    fig.update_yaxes(
        title_text="Inverter ID",
        row=2,
        col=1
    )

    output = report_dir / "interactive_dashboard.html"

    fig.write_html(
        str(output),
        include_plotlyjs=True,
        full_html=True
    )

    print(f"Q12 dashboard generated: {output}")

    return output


# ============================================================
# SECTION 9: MAIN VISUALIZATION PIPELINE
# ============================================================

def generate_visualizations(data, report_dir="reports"):
    """
    Execute all visualization transformations.

    Q10: Matplotlib
    Q11: Seaborn
    Q12: Plotly
    """

    report_dir = Path(report_dir)

    figures_dir = report_dir / "figures"

    # Create directories if they do not exist.
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\nPreparing dataset...")

    prepared = prepare_data(data)

    print("\nGenerating Q10...")
    q10 = plot_diurnal_generation(
        prepared, figures_dir
    )

    print("\nGenerating Q11...")
    q11_box = plot_efficiency_boxplots(
        prepared, figures_dir
    )

    q11_regression = plot_temperature_efficiency_regression(
        prepared, figures_dir
    )

    print("\nGenerating Q12...")

    inverter_groups = group_rows_by_inverter(prepared)

    fig = create_dashboard_figure()

    add_inverter_time_series(
        fig, inverter_groups
    )

    matrix = build_inverter_hour_efficiency_matrix(prepared)

    add_efficiency_heatmap(
        fig, matrix
    )

    q12 = export_dashboard(
        fig, report_dir
    )

    print("\n===================================")
    print("ALL VISUALIZATIONS GENERATED")
    print("===================================")

    return {
        "Q10": q10,
        "Q11_boxplot": q11_box,
        "Q11_regression": q11_regression,
        "Q12_dashboard": q12
    }
