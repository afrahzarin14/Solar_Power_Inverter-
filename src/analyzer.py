import numpy as np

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

if __name__ == "__main__":
    # Test using measurements with known results
    dc_test = np.array([100, 120, 0, 80])
    ac_test = np.array([95, 110, 0, 72])
    expected = np.array([0.95, 110 / 120, np.nan, 0.90])
    actual = calculate_raw_ratio(dc_test, ac_test)
    print("Calculated ratios:", actual)
    print(
        "Verification passed:",
        np.allclose(actual, expected, equal_nan=True)
    )