Harrington Weather - race results (Patent Pending)
Design and methods: Michael Hugh Harrington (Harrington's Sets, cascades, multi-line, multi-size Complexity).

WHAT THIS FOLDER IS
The result tables and reports of the five races behind the app's Harrington forecasts, as they came out of the race runs
on 15-16 December 2026. Every file except this one is copied unchanged from the 16 December 2026 package
(MHarrington_Weather_Software_2026-12-16). They are here so the blind years 2019-2024 can be read next to the code.
Measured values only.

OVERALL RECORD
Five of the six finished races are wins against NOAA's guidance: hail one inch and larger, dense fog, severe
thunderstorm wind, heavy rain and snow. The one exception: tornado, which is not a standalone win (it adds value when
combined with the Storm Prediction Center's outlook). Hurricane work was stopped. The app uses NOAA's forecasts for
tornadoes and hurricanes; their tables are in the package and not in this folder.

FILES
fog/   fog_rt.csv                  dense fog, from race/fog/fog_rt.py
       DecemberFogReport.txt       the test, the opponents and the reading
rain/  rain_rt.csv                 heavy rain, from race/rain/rain_rt.py
       DecemberRainReport.txt
snow/  snow_rt.csv                 snow (0.10 inch melted), from race/snow/snow_rt.py (THR=0.10 TAG=snow)
       heavysnow_rt.csv            heavy snow (0.25 inch melted), same script (THR=0.25 TAG=heavysnow)
       snow_race_log.txt, heavysnow_race_log.txt   what the two race runs printed (row counts, each data line's score)
       DecemberSnowReport.txt
hail/  hail_rt_noyday.csv          hail, from race/hail/hail_rt_noyday.py
       NOTES-hail-realtime-noyday-2026-12-15.txt   notes for that run
       DecemberHailReport.txt      the hail report. Its first section is that run. The sections after it describe the
                                   earlier hail rounds, including the independent audit; those rounds' scripts and
                                   tables are in the package and not in this repository.
wind/  wind_rt.csv                 severe wind, from race/wind/wind_rt.py
       DecemberWindReport.txt

HOW TO READ THE TABLES
Years: learn 2015-2016, settings and thresholds 2017-2018, blind 2019-2024, final test 2025.
Rows marked BLIND 2019-2024 are the six blind years scored together. Rows marked FINAL 2025 are the final test year.
Inputs: only data that was out before NOAA's own forecast was issued. No reanalysis and no later observations.
NOAA rows: "raw" is NOAA's product exactly as issued; "rescaled" is the same product calibrated on 2017-2018, the same
years ours used for settings. "NOAA + ours" is the two combined.
Columns: AUC (ranking), Brier skill against climatology (accuracy), CSI (warning score), hit rate, false alarm ratio,
hits, false alarms, misses.
Hail and wind tables: AREA rows are 2.5-degree areas and FINE rows are 0.5-degree squares. "1in" and "2in" are hail
sizes; "any" is any severe wind and "sig" is 65 kt and above. Wind has no "sig" rows for 2025 because SPC's preliminary
2025 reports mostly give no speed.

WHERE NOAA LEADS IN THESE TABLES (the main cases; each report gives its own)
Hail two inches and larger: on 2.5-degree areas in the blind years SPC's raw hatching has the higher warning score
 (0.228 against 0.224). On 0.5-degree squares SPC leads accuracy in both periods and the warning score in the blind years.
Severe wind: SPC leads significant wind (65 kt and above) and the 0.5-degree squares (see severe_fine/ for the newer test). On 2.5-degree areas the 2025
 warning score is a tie (0.391).
Heavy snow (0.25 inch melted): the warning score is a tie in the blind years (0.218 against 0.217) and NOAA's is higher
 in 2025 (0.237 against 0.195).
Hit rate: SPC catches more areas for one-inch hail and for severe wind.
Heavy rain: in 2025 MOS rescaled has a slightly lower false-alarm ratio (0.617 against 0.623).

NEWER TEST, 25 DECEMBER 2026 (folder severe_fine/)
Hail and wind on SPC's own terms (a report within 25 miles, points 24 miles apart), 2025 and January to November 2026: ours is ahead of
SPC's 13 UTC outlook for 2-inch hail, any severe wind and 1-inch hail. It is not ahead for wind of 65 kt and above. The three wins are in the app since 25 December 2026.

THE FIVE RACES OF 22 DECEMBER 2026 (folder five/)
Afternoon thunderstorms, freezing rain, dangerous heat, high humidity and dangerous cold, raced the same way (learn
2015-2016, settings 2017-2018, blind 2019-2024, final 2025) against NOAA GFS MOS and NOAA HRRR at 384 airport stations.
In the blind years ours is ahead of NOAA's best on AUC, Brier skill and CSI in all five. In 2025 it is ahead on 13 of
the 15 scores; the two exceptions are the freezing-rain CSI (98.3% of NOAA's best) and the cold AUC (99.9%).
These five races were run once, on 22 December 2026, and have not been run a second time from a fresh download.
five/  <target>_rt.csv             thunder, ice (freezing rain), humid, cold: from race/five/race5.py
       <target>_hrrronly_rt.csv    the same without the station-report line (HRRR only)
       humid75_rt.csv              humidity at a dew point of 75 F or more
       heat_rt.csv                 heat, version 1 (race5.py)
       heat2_rt.csv                heat, version 2 (race/five/heat2.py): the forecast the app uses
       heat2_false_alarms.csv      false alarms of each heat forecast at the same catch rate
       heat2_choice.json           the choice of the version 2 design, made on the settings years only
       *_race_log.txt              what the race runs printed
       NOTES-five-new-races-2026-12-22.txt   the test, the opponents, the results and where NOAA leads
Heat was scored on the blind years and on 2025 twice: version 1 first, then version 2, whose additions were chosen on
the settings years only.

HOW THIS RELATES TO THE FROZEN MODELS
The frozen models in models/ were fitted again from the same race scripts on 2015-2018 and scored on 2025 only.
models/FREEZE_CHECK.txt sets those 2025 scores against the FINAL 2025 rows here. The blind years 2019-2024 were not
downloaded again for the freeze, so the BLIND rows in this folder are the original race runs' and have not been rerun
in this repository.

Data: all public NOAA data; the sources are listed in the main README.txt.
License: Harrington Weather Prediction and Analysis Public Field-of-Use License, see LICENSE.txt.
