RESULTS OF 25 DECEMBER 2026: THE SCORECARD FOR FORECAST DAYS 1 TO 14
Harrington Weather. Michael Hugh Harrington. Patent Pending. AI-assisted. Measured values only.
These are our own measurements. Treat them as claims to check: every forecast behind the new rows is in
../../saved_forecasts/2026-12-25 with what happened, and score.py there reprints the accuracy numbers.

THE RECORD (ALL-SCORES-day-1-to-14.csv; day 1 is the day the forecast is made)
  230 races, 686 scores (accuracy, ranking, warnings).  Ahead on 665, level on 1, behind on 20.
  Accuracy with a chance test (whole weeks redrawn 1,000 or 2,000 times): proven ahead 117, tie 17, proven behind 2,
  never chance-tested 94.  A lead without that test is not a proven lead.

NEW ON 25 DECEMBER
  Snow, 6 to 13 days, against ECMWF's ensemble (FINAL-SNOW-ROUND-2.csv, FINAL-SNOW-13.csv). Ahead on accuracy at all eight
    days over 2019-2025. Proven in both periods (2019-2024 and 2025) at 6, 7, 8 and 9 days. In 2025 alone, days 10, 11 and
    13 are ties and the warning score is behind ECMWF at those three days.
  Heavy rain, 9 to 14 days, October to April, against ECMWF's ensemble (FINAL-HEAVY-RAIN-9-14.csv). Proven over 2019-2025
    at 10, 12, 13 and 14 days. 11 days: ahead, not proven. 9 days: not a win (2025 slightly behind).
  Days 1 to 5 touch-up (TOUCH-UP-ALL-RACES.csv): a station-memory layer offered to every older race; adopted where it
    helped on 2023-2024 and did not hurt on 2025; rejected ones are listed with their numbers.
  Heavy snow (0.25 inch melted), 1 and 2 days: ahead of NOAA's National Blend and GFS MOS.

WHERE WE ARE BEHIND (all 20 scores are marked in the scorecard)
  Dangerous cold at 4 and 5 days against NOAA's National Blend, 2022-2024: proven behind (ahead in 2025).
  Wind of 75 mph or more; tornadoes of EF2 and stronger in 2023-2024; humidity at 4 days in 2022-2024;
  heavy rain at 9 days in 2025; some warning scores at 10 to 14 days.

LIMITS, SAID UP FRONT
  - Ours starts from the public forecasts of NOAA and ECMWF (and, for tornadoes, Nadocast) and adds layers. It is not a
    separate model of the atmosphere.
  - ECMWF and NOAA's GEFS issue no station chance for these events. Their rows are their ensembles turned into a chance and
    re-tuned on the same earlier years, with one nationwide calibration. Ours also learns each station's own past errors;
    the opponents were not given that. Without it, our snow lead over ECMWF on the search years is about half as large.
  - 2022-2025 have been looked at many times. For days 1 to 5, 2025 is not a blind year. Scored once by a frozen design on
    2025: snow at 6-9, 11, 12, 13 days and heavy rain at 9, 11, 12, 13 days.
  - The snow search tried about 60 designs on 2019-2024 (snow-round-2-trials.csv). 2025 is one winter.
  - At 10 to 14 days all accuracy numbers are small (0.004 to 0.09). Ahead there means a slightly better weak signal.
  - Heavy rain at 9 to 14 days was tested for October to April only.
  - None of the 25 December versions is in the live app yet. The app runs the versions of 23-25 December described in the
    main README.
  - Days 15 and 16 are out of scope (ARCHIVE-days-15-and-16.csv, not counted). Hurricanes are not in this scorecard.
  - No outside party has rerun a race.

FILES
  ALL-SCORES-day-1-to-14.csv      every race: ours, theirs, ahead or behind, the chance verdict, notes
  REPLACED-SCORES-2026-12-25.csv  scores that were replaced on 25 December, kept for the record
  RULES-*.txt                     the rules of each round, written before its scores were seen
  *-trials.csv                    every design tried in the snow and heavy-rain searches
  touch_vs_blend.csv              snow and heavy rain at 1 to 5 days after the touch-up, against NOAA's National Blend
  ../../race/2026-12-25           the programs (they expect the downloaded input data, which is not in this repository)
