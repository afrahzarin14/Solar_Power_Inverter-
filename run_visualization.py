
"""
Standalone runner for Q10, Q11 and Q12 visualizations.
"""

from pathlib import Path
import pandas as pd

from src.visualizer import generate_visualizations


def main():
    # 1. Define input and output paths
    input_file = Path("data/processed/clean_solar_power.csv")
    output_dir = Path("reports")

    # 2. Check whether the cleaned dataset exists
    if not input_file.exists():
        print(f"ERROR: Dataset not found: {input_file}")
        print("Please make sure your cleaned CSV file is available.")
        return

    try:
        # 3. Load the cleaned solar power dataset
        print("Loading cleaned solar power dataset...")
        df = pd.read_csv(input_file)

        if df.empty:
            print("ERROR: The dataset is empty.")
            return

        print(f"Dataset loaded successfully: {len(df)} rows")

        # 4. Create the output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # 5. Generate Q10, Q11 and Q12 visualizations
        print("Generating visualizations...")

        generate_visualizations(
            df,
            output_dir=str(output_dir)
        )

        print("\nAll visualizations generated successfully!")
        print("Check the reports/figures/ folder.")
        print("Check reports/interactive_dashboard.html")

    except Exception as error:
        print(f"ERROR while generating visualizations: {error}")


if __name__ == "__main__":
    main()

