import numpy as np
import pandas as pd
# Q4 - Calculate raw AC/DC power ratio
def calculate_raw_ratio(dc_power, ac_power):
    dc = np.asarray(dc_power, dtype=float)
    ac = np.asarray(ac_power, dtype=float)
    if dc.shape != ac.shape:
        raise ValueError("DC and AC arrays must have the same shape")

    ratio = np.divide(
        ac,
        dc,
        out=np.full(dc.shape,np.nan),
        where=(dc > 0)& np.isfinite(dc) & np.isfinite(ac)
    )
    return ratio

# Q5- Detect high module tempratures
def detect_high_temprature(module_temperature):
    temperatures = np.asarray(module_temperature, dtype=float)
    high_temp = np.isfinite(temperatures) & (temperatures > 45)
    return high_temp
# Q5 - Seprate possible thermal derating from zero-output faults
def classify_possible_faults(dc_power, ac_power, irradiation, module_temperature, dc_scale_factor=1.0):
    dc = np.asarray(dc_power, dtype=float)
    ac = np.asarray(ac_power, dtype=float)
    sunlight = np.asarray(irradiation, dtype=float)
    temp = np.asarray(module_temperature, dtype=float)
    if not np.isfinite(dc_scale_factor) or dc_scale_factor <= 0:
        raise ValueError("DC scale factor must be positive and finite")
    
    if not (dc.shape == ac.shape == sunlight.shape == temp.shape):
        raise ValueError("all input arrays must have the same shape")
    valid = (
        np.isfinite(dc) & np.isfinite(ac)
        & np.isfinite(sunlight) & np.isfinite(temp)
    )
    daylight = valid & (sunlight > 0) & (dc > 0)
    ratio = calculate_raw_ratio(dc, ac) * dc_scale_factor
    possible_thermal = (daylight & (temp > 45) & (ac > 0) & (ratio < 0.88))
    possible_trip = daylight & (ac == 0)
    return possible_thermal, possible_trip

# Q6 - Model DC power using least squares
def fit_dc_power(irradiation, module_temperature, dc_power):
    sunlight = np.asarray(irradiation, dtype=float)
    temperature = np.asarray(module_temperature, dtype=float)
    dc = np.asarray(dc_power, dtype=float)
    if not (sunlight.shape == temperature.shape == dc.shape):
        raise ValueError("Input arrays must have the same shape")
    if sunlight.shape != temperature.shape or sunlight.shape != dc.shape:
        raise ValueError("Input arrays must have the same shape")
    valid = np.isfinite(sunlight) & np.isfinite(temperature) & np.isfinite(dc)
    if np.sum(valid) < 3:
        raise ValueError("At least 3 valid readings are required")

    X = np.column_stack((
        sunlight[valid],
        temperature[valid],
        np.ones(np.sum(valid))
    ))

    coefficients, _, _, _ = np.linalg.lstsq(X, dc[valid], rcond=None)
    return coefficients

# Q6 - evalute the fitted DC power model
def evaluate_dc_model(irradiation, module_temperature, dc_power):
    sunlight = np.asarray(irradiation, dtype=float)
    temp = np.asarray(module_temperature, dtype=float)
    dc = np.asarray(dc_power, dtype=float)
    valid = np.isfinite(sunlight) & np.isfinite(temp) & np.isfinite(dc)
    coefficients = fit_dc_power(
        sunlight[valid], temp[valid], dc[valid]
    )
    X = np.column_stack((sunlight[valid], temp[valid], np.ones(np.sum(valid))))
    predicted = X @ coefficients
    actual = dc[valid]
    ss_res = np.sum((actual - predicted)**2)
    ss_total = np.sum((actual - np.mean(actual))**2)
    r2 = 1 - ss_res / ss_total if ss_total > 0 else np.nan
    return coefficients, r2

#Q7 - Calculate each inverter's daily yield
def summarize_daily_yield(records):
    df = pd.DataFrame(records).copy()
    df["DATE_TIME"] = pd.to_datetime(
        df["DATE_TIME"], format="ISO8601")
    df["DATE"] = df["DATE_TIME"].dt.date
    daily = df.groupby(
        ["PLANT_ID", "SOURCE_KEY", "DATE"],
        as_index=False
    )["DAILY_YIELD"].max()
    return daily

#Q7 - Audit missing 15-minute readings
def audit_missing_intervals(records):
    df = pd.DataFrame(records).copy()
    df["DATE_TIME"] = pd.to_datetime(
        df["DATE_TIME"], format="ISO8601"
    )
    df["DATE"] = df["DATE_TIME"].dt.date
    results = []

    for (plant, inverter, day), group in df.groupby(
        ["PLANT_ID", "SOURCE_KEY", "DATE"]
    ):
        times = group["DATE_TIME"].drop_duplicates().sort_values()
        expected = pd.date_range(
            start=times.min(),
            end=times.max(),
            freq="15min"
        )

        recorded = pd.Series(1, index=times)
        missing = recorded.reindex(expected).isna().sum()

        results.append({
            "PLANT_ID": plant,
            "SOURCE_KEY": inverter,
            "DATE": day,
            "MISSING_INTERVALS": int(missing)
        })
    return pd.DataFrame(results)

# Q7 - Identify consistently underperforming inverters
def find_underperforming_inverters(records):
    daily = summarize_daily_yield(records)
    daily["PLANT_MEDIAN"] = daily.groupby(
        ["PLANT_ID", "DATE"]
    )["DAILY_YIELD"].transform("median")
    
    daily["BELOW_MEDIAN"] = (
        daily["DAILY_YIELD"] < daily["PLANT_MEDIAN"]
    )
    result = daily.groupby(
        ["PLANT_ID", "SOURCE_KEY"], as_index=False
    ).agg(
        DAYS=("DATE", "nunique"),
        DAYS_BELOW_MEDIAN=("BELOW_MEDIAN", "sum")
    )
    result["UNDERPERFORMING"] = (
        (result["DAYS"] >= 2) &
        (result["DAYS_BELOW_MEDIAN"] == result["DAYS"])
    )
    return result

# Q8 - Categorize irradiation and module temperature
def categorize_solar_conditions(records):
    df = pd.DataFrame(records).copy()
    # Keep daylight readings
    df = df[df["IRRADIATION"] > 0].copy()
    # Divide irradiation into threee groups
    df["IRRADIATION_LEVEL"] = pd.cut(
        df["IRRADIATION"],
        bins=[0, 0.3, 0.7, float("inf")],
        labels=["Low", "Moderate", "Peak"]
    )
    # Divide module temperature into three groups
    df["TEMPERATURE_LEVEL"] = pd.cut(
        df["MODULE_TEMPERATURE"],
        bins=[-float("inf"), 25, 40, float("inf")],
        labels=["Cool", "Warm", "Hot"]
    )
    return df

# Q8 - Create irradiation-temperature pivot table
def create_solar_pivot(records):
    df = categorize_solar_conditions(records)

    pivot = df.pivot_table(
        index="IRRADIATION_LEVEL",
        columns="TEMPERATURE_LEVEL",
        values="AC_POWER",
        observed=False,
        margins=True
    )
    return pivot

# Q9 - Reshape daily inverter AC power data
def reshape_daily_ac_power(records):
    df = pd.DataFrame(records).copy()
    df["DATE_TIME"] = pd.to_datetime(
        df["DATE_TIME"], format="ISO8601"
    )
    df["DATE"] = df["DATE_TIME"].dt.date
    # Calculate mean AC power for each inverter per day
    daily = df.groupby(
        ["PLANT_ID", "DATE", "SOURCE_KEY"],
        as_index=False
    )["AC_POWER"].mean()
    # Create wide format
    wide = daily.pivot(
        index=["PLANT_ID", "DATE"],
        columns="SOURCE_KEY",
        values="AC_POWER"
    ).reset_index()
    # Convert wide format to long format
    long = pd.melt(
        wide,
        id_vars=["PLANT_ID", "DATE"],
        var_name="SOURCE_KEY",
        value_name="MEAN_AC_POWER"
    )
    return long.dropna(subset=["MEAN_AC_POWER"])

# Q9 - Rank the highest-performing inverters
def rank_top_inverters(records, top_n=5):
    long = reshape_daily_ac_power(records)
    summary = long.groupby(
        ["PLANT_ID", "SOURCE_KEY"], as_index=False
    ).agg(
        DAYS=("DATE", "nunique"),
        AVG_AC_POWER=("MEAN_AC_POWER", "mean")
    )
    results = []

    for plant, group in summary.groupby("PLANT_ID"):
        eligible = group[group["DAYS"] >= 2]
        top = eligible.nlargest(top_n, "AVG_AC_POWER")
        results.append(top)
    return pd.concat(results, ignore_index=True)

if __name__ == "__main__":
    #Q4 test- Test using measurements with known results
    dc_test = np.array([100, 120, 0, 80])
    ac_test = np.array([95, 110, 0, 72])
    expected = np.array([0.95, 110 / 120, np.nan, 0.90])
    actual = calculate_raw_ratio(dc_test, ac_test)
    print("Calculated ratios:", actual)
    print(
        "Q4 Verification passed:",
        np.allclose(actual, expected, equal_nan=True)
    )

    # Q4 - Verify daylight average with known sample values
    irradiation_test = np.array([0.5, 0.6, 0.0, 0.8])
    daylight_ratios = np.where(irradiation_test > 0, actual, np.nan)
    daylight_avg = np.nanmean(daylight_ratios)
    benchmark = np.mean([0.95, 110/120, 0.90])
    assert np.allclose(daylight_avg, benchmark)
    print("Q4 daylight average verification: PASSED")

    # Q5 test
    temp_test =np.array([35, 45, 46, 51, np.nan])
    result = detect_high_temprature(temp_test)
    print("Hight temperature mask:", result)
    print(
        "Q5 verification passed:",
        np.array_equal(
            result,
            [False, False, True, True, False]
        )
    )

    # Q6 test
    sunlight_test = np.array([1, 2, 3, 4, 5])
    temperature_test = np.array([30, 33, 31, 36, 34])
    dc_test_q6 = 10 * sunlight_test - 2 * temperature_test + 100

    coefficients = fit_dc_power(
        sunlight_test,
        temperature_test,
        dc_test_q6
    )
    print("Q6 coefficients:", np.round(coefficients, 2))
    print(
        "Q6 verification passed:",
        np.allclose(coefficients, [10, -2, 100])
    )

    #Q7 test
    sample = [
        {"DATE_TIME": "2020-05-15 09:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "DAILY_YIELD": 4},
        {"DATE_TIME": "2020-05-15 09:15", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "DAILY_YIELD": 9},
        {"DATE_TIME": "2020-05-15 09:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "DAILY_YIELD": 3},
        {"DATE_TIME": "2020-05-15 09:15", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "DAILY_YIELD": 7},
    ]
    print("\nQ7 daily yield summary:")
    print(summarize_daily_yield(sample).to_string(index=False))

    #Q7 missing-interval test
    gap_sample = [
        {"DATE_TIME": "2020-05-15 09:00",
         "PLANT_ID": "A", "SOURCE_KEY": "INV1"},
        {"DATE_TIME": "2020-05-15 09:30",
         "PLANT_ID": "A", "SOURCE_KEY": "INV1"}
    ]
    gap_result = audit_missing_intervals(gap_sample)
    print("\nQ7 missing-interval audit:")
    print(gap_result.to_string(index=False))
    print(
        "Q7 missing-interval test passed:",
        gap_result["MISSING_INTERVALS"].iloc[0] == 1
    )

    #Q7 underperforming inverter test
    performance_sample = [
        {"DATE_TIME": "2020-05-15 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "DAILY_YIELD": 12},
        {"DATE_TIME": "2020-05-15 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "DAILY_YIELD": 10},
        {"DATE_TIME": "2020-05-15 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV3", "DAILY_YIELD": 4},

        {"DATE_TIME": "2020-05-16 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "DAILY_YIELD": 13},
        {"DATE_TIME": "2020-05-16 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "DAILY_YIELD": 11},
        {"DATE_TIME": "2020-05-16 16:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV3", "DAILY_YIELD": 5},
    ]
    
    performance_result = find_underperforming_inverters(
        performance_sample
    )
    print("\nQ7 underperforming inverter summary:")
    print(performance_result.to_string(index=False))

    #Q8 test
    q8_sample = [
        {"IRRADIATION": 0.15, "MODULE_TEMPERATURE": 20, "AC_POWER": 10},
        {"IRRADIATION": 0.50, "MODULE_TEMPERATURE": 32, "AC_POWER": 40},
        {"IRRADIATION": 0.90, "MODULE_TEMPERATURE": 46, "AC_POWER": 75}
    ]
    q8_result = categorize_solar_conditions(q8_sample)
    print("\nQ8nsolar categories:")
    print(q8_result[
        ["IRRADIATION_LEVEL", "TEMPERATURE_LEVEL"]
    ].to_string(index=False))
    print(
        "Q8 category test passed:",
        q8_result["IRRADIATION_LEVEL"].astype(str).tolist()
        == ["Low", "Moderate", "Peak"]
    )

    #Q8 pivot table test
    q8_pivot_sample = [
        {"IRRADIATION": i, "MODULE_TEMPERATURE": t, "AC_POWER": p}
        for i, t, p in [
            (0.15, 20, 10),
            (0.15, 32, 15),
            (0.15, 46, 20),
            (0.50, 20, 30),
            (0.50, 32, 35),
            (0.50, 46, 40),
            (0.90, 20, 60),
            (0.90, 32, 65),
            (0.90, 46, 70)
        ]
    ]

    pivot_result = create_solar_pivot(q8_pivot_sample)
    print("\nQ8 irradiation-temperature pivot table:")
    print(pivot_result.round(2))
    print(
        "Q8 pivot test passed:",
        np.isclose(pivot_result.loc["Moderate", "Warm"], 35)
    )

    #Q9 test
    q9_sample = [
        {"DATE_TIME": "2020-05-15 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "AC_POWER": 12},
        {"DATE_TIME": "2020-05-15 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "AC_POWER": 8},
        {"DATE_TIME": "2020-05-15 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV3", "AC_POWER": 5},
        {"DATE_TIME": "2020-05-16 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV1", "AC_POWER": 15},
        {"DATE_TIME": "2020-05-16 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV2", "AC_POWER": 9},
        {"DATE_TIME": "2020-05-16 12:00", "PLANT_ID": "A",
         "SOURCE_KEY": "INV3", "AC_POWER": 4}
    ]
    q9_result = reshape_daily_ac_power(q9_sample)
    print("\nQ9 reshape inverter data:")
    print(q9_result.to_string(index=False))
    print(
        "Q9 reshape test passed:",
        len(q9_result) == 6
    )

    #Q9 - Test inverter ranking
    ranking = rank_top_inverters(q9_sample)
    print("\nQ9 inverter ranking:")
    print(ranking.to_string(index=False))
    print(
        "Q9 ranking test passed:",
        ranking.iloc[0]["SOURCE_KEY"] == "INV1"
        and len(ranking) == 3
    )