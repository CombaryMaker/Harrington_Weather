Harrington Weather (Patent Pending)
Free weather map app by Michael Hugh Harrington, built on Harrington's Sets, cascades, multi-line and multi-size Complexity.

App: https://combarymaker.github.io/Harrington_Weather/

WHAT IT SHOWS
A free street map (OpenFreeMap, with highways and interstates), NOAA radar refreshed every 5 minutes, NOAA satellite cloud
cover, and weather categories that can each be switched on or off and between Harrington and NOAA. Each category has its own
colour family, light for minor and dark for severe.

Harrington forecasts are used where they beat NOAA's own guidance in blind tests (2019-2024, final test 2025):
dense fog, snow, heavy rain, severe thunderstorm wind and hail one inch and larger, and, added on 22 December 2026,
afternoon thunderstorms, dangerous heat (heat index of 100 F or more) and high humidity (dew point of 70 F or more),
each from May to September, and freezing rain and dangerous cold (wind chill of 0 F or lower), each from October to
April. Each forecast is issued only in the months it was raced in. Since 25 December 2026 tornadoes too: ours uses the Storm
Prediction Center's early outlook (06 UTC) as one input and was ahead of the Center's 13 UTC outlook in 2025 and in January to
November 2026 (race/tornado, race_results/tornado). From the same day hail (1 inch, 2 inches) and severe wind are forecast
the same way on the small cells, within 25 miles (pipeline/severe_live.py, race/severe_fine, race_results/severe_fine); the
first versions, by 2.5-degree regions, are made only when the new inputs cannot be had. Hurricanes use NOAA's forecasts (National Hurricane Center); fire weather uses NOAA's alerts. Until a Harrington forecast is
published, and outside its months, the app shows NOAA for that category and says so. NOAA issues no forecast of a dew
point of 70 F or more, so the humidity layer shows the Harrington forecast or nothing. Active National Weather Service
warnings (for tornadoes the watches too) stay on the map in either mode.

RESEARCH RESULTS OF 25 DECEMBER 2026 (not in the app yet)
The scorecard for forecast days 1 to 14 is in race_results/2026-12-25: 230 races, 686 scores, ahead on 665, level on 1,
behind on 20; with a chance test on accuracy, 117 proven ahead, 17 ties, 2 proven behind, 94 never chance-tested. New that
day: snow at 6 to 13 days and heavy rain at 9 to 14 days against ECMWF's ensemble, and a station-memory layer for days 1 to
5. Every forecast behind the new rows is in saved_forecasts/2026-12-25, with a script that reprints the scores. The limits
are listed in race_results/2026-12-25/README.txt. These are our own measurements; no outside party has rerun them.

This app is not made or endorsed by NOAA. For warnings that affect your safety, follow your local National Weather Service office.

THE CITY WATCH LOG (added 22 December 2026)
Log page: https://combarymaker.github.io/Harrington_Weather/watch.html      The log itself: data/watch/log.csv
A public record for eight cities (Seattle, Dallas-Fort Worth, New York, Chicago, Madison, Atlanta, Denver, Salt Lake
City). Each city is covered by every one of the 384 forecast stations within 100 miles of it for which NOAA issues
its own station forecast (GFS MOS): 25 stations in all (data/watch/cities.json). Two more within 100 miles of Salt
Lake City, Eagle View and Dugway, have no NOAA station forecast; they were logged on the first night only and their
rows stay in the log. Every evening the Harrington forecasts for those stations are written to the log before
their window starts. NOAA's GFS MOS forecast of the same night comes out about two hours after ours; the next morning
it is added beside ours, as issued, together with what the station reported. The log page shows the last two nights
and can open the whole log; anyone can download the file.
  - In the log now: the five night forecasts (dense fog, snow, heavy rain, dangerous cold, freezing rain).
    Not in the log yet: hail, severe wind, the three summer forecasts, and NOAA's HRRR model as a second NOAA column.
  - Our yes/no is the chance against a cut-off fixed in advance (pipeline/watch_cuts.json): the cut-off each frozen
    model's own freeze run chose on 2017-2018. NOAA's yes/no and the outcome use the same rules as the races.
  - Nothing already written can be changed: the publish job refuses a log in which a published forecast, NOAA call or
    outcome differs, a row is missing, or a new forecast was made after its window started. The file's history on
    GitHub therefore shows when every line was added.
  - Checked on 22 December 2026 (models/FREEZE_CHECK.txt, last section): the cut-offs, NOAA's calls and the outcome
    rules against the race data of 2025.

HOW THE HARRINGTON FORECAST IS MADE
race/       The race scripts exactly as raced against NOAA (not edited). All ten are frozen:
            fog, heavy rain and snow (HRRR 18 UTC run), hail and severe wind (HRRR 11 UTC run), and in race/five/
            thunderstorms, heat and humidity (HRRR 12 UTC run) and freezing rain and cold (HRRR 18 UTC run). These five
            also read the station's own reports made up to 12 UTC; heat is version 2 of the heat race (heat2.py).
pipeline/   patch.py records the models when a race script trains, and replays them for new days; freeze.py trains once
            on the race's learn and settings years; live.py (fog, rain, snow) and live_storm.py (hail, wind) make the
            day's forecasts. For the five newer forecasts the same is done by patch5.py, freeze5.py and freeze_heat.py,
            obs5.py (the station reports), live5.py and live_heat.py. plan.py decides which forecasts are due;
            build_hexes.py turns them into hex cells;
            watch.py keeps the city watch log (watch_pages.py checks it and builds the two small files its page reads);
            validate_data.py checks the forecast file before it is published; requirements.txt pins every Python package (made from requirements.in, with hashes).
watch.html, watch.js, watch.css        The city watch log page.
app.js, app.css, index.html, vendor/   The app. vendor/ holds the MapLibre map library (BSD licence, see vendor/MAPLIBRE-LICENSE.txt).
models/     The frozen models, their SHA-256 and their freeze logs. Each freeze also checks that the live code gives the same forecasts
            as the race model on 2025 days.
.github/workflows/train.yml, train_storm.yml, storm_inputs.yml   one-time freezes and input downloads (run by hand).
.github/workflows/morning.yml   starts the morning forecast on time when GitHub skips its scheduled start
.github/workflows/forecast.yml  daily forecasts: hail, wind and tornadoes (pipeline/torn_live.py) after NOAA's HRRR 11 UTC run (about 12:30 UTC);
                                thunderstorms, heat and humidity after the 12 UTC run (about 13:15 UTC), May to
                                September; fog, rain, snow, freezing rain and cold after the 18 UTC run (about
                                19:30 UTC), the last three October to April.
models/FREEZE_CHECK.txt         each frozen model's 2025 scores set against the race's own.
race_results/                   the races' own result tables and reports: blind years 2019-2024 and final test 2025
                                (see race_results/README.txt).

DATA SOURCES (all public)
NOAA HRRR (AWS open data), ASOS station reports and NOAA GFS MOS via the Iowa Environmental Mesonet, NOAA MRMS radar,
NOAA GOES satellite (nowCOAST), NWS watches/warnings/advisories, SPC Day 1 outlooks, NHC forecast cones.
Map data (c) OpenStreetMap contributors, OpenFreeMap, OpenMapTiles.

SECURITY
See SECURITY.md. In short: strict Content-Security-Policy and no third-party script hosts in the app; pinned and
hash-checked dependencies, least-privilege jobs and checked outputs in the pipeline; no accounts, tracking or secrets.

LICENSE
Harrington Weather Prediction and Analysis Public Field-of-Use License, see LICENSE.txt.
