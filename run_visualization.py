"""
Run Q10, Q11 and Q12 visualizations using the cleaned dataset.

Run from the repository root:
    python run_visualization.py
"""

from pathlib import Path
import pandas as pd

from src.visualizer import generate_visualizations


def main():
    project_dir = Path(__file__).resolve().parent
    input_file = project_dir / "data" / "processed" / "clean_solar_power.csv"
    report_dir = project_dir / "reports"

    if not input_file.exists():
        print(f"Cleaned dataset not found: {input_file}")
        print("First run run_pipeline.py to clean the raw data.")
        return 1

    print(f"Reading cleaned dataset: {input_file}")
    data = pd.read_csv(input_file)

    if data.empty:
        print("The cleaned dataset is empty. Cannot create visualizations.")
        return 1

    outputs = generate_visualizations(data, report_dir=report_dir)

    print("\nVisualization files created:")
    for question, path in outputs.items():
        print(f"{question}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
