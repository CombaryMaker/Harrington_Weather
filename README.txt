Harrington Weather (Patent Pending)
Free weather map app by Michael Hugh Harrington, built on Harrington's Sets, cascades, multi-line and multi-size Complexity.

App: https://combarymaker.github.io/Harrington_Weather/

WHAT IT SHOWS
A free street map (OpenFreeMap, with highways and interstates), NOAA radar refreshed every 5 minutes, NOAA satellite cloud
cover, and weather categories that can each be switched on or off and between Harrington and NOAA. Each category has its own
colour family, light for minor and dark for severe.

Harrington forecasts are used where they beat NOAA's own guidance in blind tests (2019-2024, final test 2025):
dense fog, snow, heavy rain, severe thunderstorm wind and hail one inch and larger. Tornadoes and hurricanes use NOAA's
forecasts (Storm Prediction Center, National Hurricane Center); heat, cold and fire weather use NOAA's alerts. Until a
Harrington forecast is published, the app shows NOAA for that category and says so.

This app is not made or endorsed by NOAA. For warnings that affect your safety, follow your local National Weather Service office.

HOW THE HARRINGTON FORECAST IS MADE
race/       The race scripts exactly as raced against NOAA (not edited). Fog, rain and snow are frozen and live.
            Hail and wind: scripts and the one-time HRRR input download are here; their freeze is the next step.
pipeline/   patch.py records the models when a race script trains, and replays them for new days; freeze.py trains once
            on the race's learn and settings years; live.py makes tonight's forecast; build_hexes.py turns it into hex cells;
            validate_data.py checks the forecast file before it is published; requirements.txt pins every Python package (made from requirements.in, with hashes).
app.js, app.css, index.html, vendor/   The app. vendor/ holds the MapLibre map library (BSD licence, see vendor/MAPLIBRE-LICENSE.txt).
models/     The frozen models, their SHA-256 and their freeze logs. Each freeze also checks that the live code gives the same forecasts
            as the race model on 2025 days.
.github/workflows/train.yml     one-time freeze per category (run by hand).
.github/workflows/forecast.yml  daily forecast after NOAA's HRRR 18 UTC run (about 19:30 UTC).

DATA SOURCES (all public)
NOAA HRRR (AWS open data), ASOS station reports and NOAA GFS MOS via the Iowa Environmental Mesonet, NOAA MRMS radar,
NOAA GOES satellite (nowCOAST), NWS watches/warnings/advisories, SPC Day 1 outlooks, NHC forecast cones.
Map data (c) OpenStreetMap contributors, OpenFreeMap, OpenMapTiles.

SECURITY
See SECURITY.md. In short: strict Content-Security-Policy and no third-party script hosts in the app; pinned and
hash-checked dependencies, least-privilege jobs and checked outputs in the pipeline; no accounts, tracking or secrets.

LICENSE
Harrington Weather Prediction and Analysis Public Field-of-Use License, see LICENSE.txt.
