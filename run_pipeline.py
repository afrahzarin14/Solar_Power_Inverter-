
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion import (
    process_solar_data,
    complete_q2,
    SolarInverterDiagnostics,
)
from src.visualizer import generate_visualizations
from src.analyzer import (
    calculate_raw_ratio,
    detect_high_temprature,
    classify_possible_faults,
    evaluate_dc_model,
    summarize_daily_yield,
    audit_missing_intervals,
    find_underperforming_inverters,
    create_solar_pivot,
    rank_top_inverters,
)


def main():
    parser = argparse.ArgumentParser(
        description="Solar inverter data cleaning and analysis pipeline"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--weather", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--dc-scale-factor", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print("\nSTEP 1: Cleaning solar data")

    state = process_solar_data(
        args.input, args.weather, output_dir
    )
    complete_q2(state, output_dir)

    clean_path = output_dir / "clean_solar_power.csv"
    data = pd.read_csv(clean_path)

    print("\nSTEP 2: Loading inverter diagnostics")

    diagnostics = SolarInverterDiagnostics(
        dc_scale_factor=args.dc_scale_factor
    )
    diagnostics.load_from_csv(clean_path)
    faults = diagnostics.detect_inverter_faults()
    print("Q3 diagnostic summary:", diagnostics.summary_report())

    print("\nSTEP 3: Running NumPy analysis")

    dc = data["DC_POWER"].to_numpy(dtype=float)
    ac = data["AC_POWER"].to_numpy(dtype=float)
    sunlight = data["IRRADIATION"].to_numpy(dtype=float)
    temperature = data["MODULE_TEMPERATURE"].to_numpy(dtype=float)

    ratios = calculate_raw_ratio(dc, ac)
    valid_ratios = ratios[np.isfinite(ratios)]

    median_ratio = (
        float(np.median(valid_ratios))
        if len(valid_ratios) else float("nan")
    )
    high_temperature = detect_high_temprature(temperature)

    thermal, trips = classify_possible_faults(
        dc, ac, sunlight, temperature,
        dc_scale_factor=args.dc_scale_factor
    )

    coefficients, r2 = evaluate_dc_model(
        sunlight, temperature, dc
    )

    print("Q4 median raw AC/DC ratio:", round(median_ratio, 4))
    print("Q5 high-temperature readings:", int(high_temperature.sum()))
    print("Q5 possible thermal flags:", int(thermal.sum()))
    print("Q5 possible zero-output flags:", int(trips.sum()))
    print("Q6 regression R-squared:", round(float(r2), 4))

    print("\nSTEP 4: Running Pandas analysis")

    daily = summarize_daily_yield(data)
    missing = audit_missing_intervals(data)
    performance = find_underperforming_inverters(data)
    pivot = create_solar_pivot(data)
    ranking = rank_top_inverters(data)

    daily.to_csv(report_dir / "daily_yield.csv", index=False)
    missing.to_csv(report_dir / "missing_intervals.csv", index=False)
    performance.to_csv(
        report_dir / "inverter_performance.csv", index=False
    )
    pivot.to_csv(report_dir / "irradiation_temperature_pivot.csv")
    ranking.to_csv(report_dir / "top_five_inverters.csv", index=False)

    with open(report_dir / "analysis_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Clean records: {len(data)}\n")
        f.write(f"Inverters: {data['SOURCE_KEY'].nunique()}\n")
        f.write(f"Q1-Q2 audit entries: {len(state['faults'])}\n")
        f.write(f"Q3 readings below threshold: {len(faults)}\n")
        f.write(f"DC scale factor (assumed): {args.dc_scale_factor}\n")
        f.write(f"Q4 median raw AC/DC ratio: {median_ratio:.4f}\n")
        f.write(f"Q5 high-temperature readings: {int(high_temperature.sum())}\n")
        f.write(f"Q5 possible thermal flags: {int(thermal.sum())}\n")
        f.write(f"Q5 possible zero-output flags: {int(trips.sum())}\n")
        f.write(f"Q6 irradiation coefficient: {coefficients[0]:.4f}\n")
        f.write(f"Q6 temperature coefficient: {coefficients[1]:.4f}\n")
        f.write(f"Q6 intercept: {coefficients[2]:.4f}\n")
        f.write(f"Q6 R-squared: {float(r2):.4f}\n")
        f.write(f"Q7 missing intervals: {int(missing['MISSING_INTERVALS'].sum())}\n")

    print("\nSTEP 5: Generating Q10-Q12 visualizations")
    visualization_files = generate_visualizations(
        data,
        report_dir=report_dir
    )
    print("\nSTEP 6: Analysis and visualization files saved to", report_dir)
    for question, output_path in visualization_files.items():
        print(f"{question}: {output_path}")
    print("Q1-Q12 pipeline completed successfully.")


if __name__ == "__main__":
    main()