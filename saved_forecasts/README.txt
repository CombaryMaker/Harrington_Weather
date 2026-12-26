SAVED FORECASTS FOR EVERY TEST DAY, STATION AND CATEGORY, WITH WHAT HAPPENED
Harrington Weather. Michael Hugh Harrington. Patent Pending. AI-assisted. Measured values only.

These files let anyone score the forecasts without rebuilding them.  Run:  python score.py   (needs numpy and pandas).
EXPECTED-SCORES.txt is what it should print.  stations.csv has the place of each airport station.

FILES     <category>_day<K>.csv.gz : one row per station per day, 2022 to 2025.  Names ending in _2025 hold 2025 only.
          Hail and wind are for areas of 2.5 by 2.5 degrees (area_lat, area_lon = centre), not stations.
COLUMNS   happened                     1 = it happened, 0 = it did not
          long_term_average            chance from past years for that place and month (the zero line for accuracy)
          ours                         our chance, 0 to 1, made only from earlier years' learning and data out in time
          noaa_blend_retuned           NOAA's National Blend of Models, re-tuned on earlier years so its chances fit this event
          noaa_blend_as_issued         the Blend's own chance, where it issues one that fits the event
          ecmwf_retuned                ECMWF's 50-member ensemble (rain and temperature), re-tuned on earlier years
          ecmwf_temperature_available  snow only. 0 = the public archive had no ECMWF temperature that day: do not score ECMWF there
          ours_yes, noaa_blend_yes     yes/no calls; the cut-offs were fixed on earlier data
          Empty cell = that forecast was not available.  Files hold only days on which the forecast and enough station reports exist.

WHAT COUNTS AS THE EVENT   ("date" is the U.S. day; the hours are UTC)
  heavy rain      half an inch or more, 00 to 06 UTC (the evening of "date")
  snow            snow reported, with 0.10 inch or more of melted precipitation, 00 to 06 UTC
  freezing rain   freezing rain or freezing drizzle reported, 00 to 06 UTC
  dangerous cold  wind chill of 0 F or lower, 06 to 12 UTC (the night after "date")
  dense fog       visibility below half a mile, 06 to 12 UTC
  thunderstorms   thunder reported, 18 to 00 UTC;   heat: heat index 100 F or more;   humidity: dew point 70 F or more (same hours)
  hail, wind      hail of 1 inch or more / severe wind reported in the area, 12 to 12 UTC

DAY COUNT   The day the forecast is made is day 1.  See ../race_results/HOW-DAYS-ARE-COUNTED.txt

KNOWN LIMITS, SAID UP FRONT
  - The Blend issues no hail or severe-wind forecast. Its column there was built from its thunder chance, gusts and storm energy.
  - ECMWF's public archives used here hold its rain and temperature only.
  - 2022-2024 are the years on which versions were compared. Some versions were looked at on 2025 more than once.
  - The race against NOAA's Storm Prediction Center for hail and wind is in ../race_results/hail and ../race_results/wind.
  - Forecasts for 6 to 14 days (snow, heavy rain, thunderstorms) and the 25 December versions of days 1 to 5 are in the
    folder 2026-12-25, with their own README and score script. Their scores are in ../race_results/2026-12-25.
  - The most independent check is the outcome itself: airport reports are public at the Iowa Environmental Mesonet (IEM ASOS archive),
    hail and wind reports at NOAA's Storm Prediction Center.
