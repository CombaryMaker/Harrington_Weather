# Heat index and wind chill, National Weather Service formulas, used the same way for station reports, NOAA MOS and NOAA HRRR.
import numpy as np
def rel_hum(tf, tdf):
    """Relative humidity (%) from temperature and dew point in deg F (Magnus form)."""
    t = (np.asarray(tf, np.float64) - 32) / 1.8; td = (np.asarray(tdf, np.float64) - 32) / 1.8
    return np.clip(100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t)), 0, 100)
def heat_index(tf, tdf):
    """NWS heat index (deg F): simple formula, then the Rothfusz regression with its two adjustments when 80 F or more."""
    T = np.asarray(tf, np.float64); R = rel_hum(T, tdf)
    simple = 0.5 * (T + 61.0 + (T - 68.0) * 1.2 + R * 0.094)
    hi = (-42.379 + 2.04901523 * T + 10.14333127 * R - 0.22475541 * T * R - 0.00683783 * T * T - 0.05481717 * R * R
          + 0.00122874 * T * T * R + 0.00085282 * T * R * R - 0.00000199 * T * T * R * R)
    with np.errstate(invalid='ignore'):
        lo = (R < 13) & (T >= 80) & (T <= 112)
        hi = np.where(lo, hi - ((13 - R) / 4) * np.sqrt(np.clip((17 - np.abs(T - 95)) / 17, 0, None)), hi)
        up = (R > 85) & (T >= 80) & (T <= 87)
        hi = np.where(up, hi + ((R - 85) / 10) * ((87 - T) / 5), hi)
        out = np.where((simple + T) / 2 >= 80, hi, simple)
    return np.where(np.isnan(T) | np.isnan(np.asarray(tdf, np.float64)), np.nan, out)
def wind_chill(tf, mph):
    """NWS wind chill (deg F), 2001 formula; the temperature itself above 50 F or at 3 mph or less."""
    T = np.asarray(tf, np.float64); V = np.asarray(mph, np.float64)
    with np.errstate(invalid='ignore'):
        v16 = np.power(np.clip(V, 0.01, None), 0.16)
        wc = 35.74 + 0.6215 * T - 35.75 * v16 + 0.4275 * T * v16
        out = np.where((T <= 50) & (V > 3), wc, T)
    return np.where(np.isnan(T) | np.isnan(V), np.nan, out)
if __name__ == '__main__':
    # spot checks against the NWS charts: 90 F / 70% RH -> 106 ; 96 F / 65% -> 121 ; 0 F / 15 mph -> -19 ; 30 F / 10 mph -> 21
    def td(t, rh):
        tc = (t - 32) / 1.8; g = np.log(rh / 100) + 17.625 * tc / (243.04 + tc); return (243.04 * g / (17.625 - g)) * 1.8 + 32
    print(round(float(heat_index(90, td(90, 70))), 1), round(float(heat_index(96, td(96, 65))), 1),
          round(float(wind_chill(0, 15)), 1), round(float(wind_chill(30, 10)), 1), round(float(heat_index(75, 60)), 1))
