import numpy as np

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

# Q6 - Model DC power using least squares
def fit_dc_power(irradiation, module_temperature, dc_power):
    sunlight = np.asarray(irradiation, dtype=float)
    temperature = np.asarray(module_temperature, dtype=float)
    dc = np.asarray(dc_power, dtype=float)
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