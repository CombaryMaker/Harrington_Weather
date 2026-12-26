SAVED FORECASTS OF 25 DECEMBER 2026, WITH WHAT HAPPENED
Harrington Weather. Michael Hugh Harrington. Patent Pending. AI-assisted. Measured values only.
Run:  python score.py   (needs numpy and pandas).  EXPECTED-SCORES.txt is what it should print.
Station places are in ../stations.csv.  What counts as each event is in ../README.txt.  Day 1 is the day the forecast is made.

snow_day6 ... snow_day13, heavy_rain_day9 ... heavy_rain_day14     one row per station per evening, 2019 to 2025
   happened            1 = it happened, 0 = it did not
   long_term_average   chance from past years for that place and time of year (the zero line for accuracy)
   ours                our chance; each year was forecast from earlier years only
   ecmwf_retuned       ECMWF's 50-member ensemble turned into a chance and re-tuned on the same earlier years
   Snow rows are only evenings for which the public archive had ECMWF's temperature. Heavy rain is October to April only.
   2019-2024 are the years on which designs were compared. 2025 was scored once by the frozen design
   (snow 10 days, heavy rain 10 and 14 days had one earlier look each with an older design).

<event>_day<K>_touch_up                                            one row per station per day, 2022 to 2025
   ours_before         our forecast before the 25 December touch-up
   ours_now            the forecast now in the scorecard (equal to ours_before where the touch-up was rejected)
   opponent            the opponent named for that race in ../../race_results/2026-12-25/TOUCH-UP-ALL-RACES.csv
                       (NOAA's National Blend, or ECMWF's ensemble re-tuned)
   The touch-up kept a change only if 2025 did not get worse, so the 2025 gains of adopted races read slightly too well.

The most independent check is the outcome itself: airport reports are public at the Iowa Environmental Mesonet.
