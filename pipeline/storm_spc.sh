#!/bin/bash
# Harrington Weather - downloads the Storm Prediction Center data the hail and wind races used, and grids the outlooks.
# Same sources and file names as the races (see race/hail/spc_grid.py and race/wind/spc_grid_wind.py):
#   SPC severe weather database: 1955-2024_hail.csv and 1955-2024_wind.csv (truth 2015-2024 and 2005-2014 climatology)
#   SPC preliminary daily filtered reports for 2025 (truth for the final test year)
#   SPC Day 1 outlooks issued 13 UTC for the settings years 2017-2018 and for 2025 (the opponent; also decides which
#   days are scored). The blind years 2019-2024 are not downloaded for freezing.
# Usage: storm_spc.sh <work folder>     -> fills <work>/hail and <work>/wind
set -euo pipefail
W=$(mkdir -p "$1" && cd "$1" && pwd); R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$W/hail/rpts2025" "$W/wind/rpts2025" "$W/hail/spc_zip"
db() {  # $1 = hail or wind
  cd "$W/$1"
  if [ ! -f "1955-2024_$1.csv" ]; then
    curl -s -f --retry 5 -m 300 -o db.zip "https://www.spc.noaa.gov/wcm/data/1955-2024_$1.csv.zip"
    unzip -o -q db.zip "1955-2024_$1.csv" && rm db.zip
  fi
}
reports() {  # $1 = hail or wind: 2025 daily preliminary filtered reports, repeated until none is missing
  cd "$W/$1"
  for pass in 1 2 3 4 5 6; do
    python3 -c "
import datetime as d, os
x = d.date(2025, 1, 1)
while x <= d.date(2025, 12, 31):
    f = f'rpts2025/{x:%Y%m%d}.csv'
    if not os.path.exists(f) or os.path.getsize(f) == 0: print(f'https://www.spc.noaa.gov/climo/reports/{x:%y%m%d}_rpts_filtered_$1.csv {f}')
    x += d.timedelta(1)" > todo.txt
    [ -s todo.txt ] || break
    echo "$1 reports, pass $pass: $(wc -l < todo.txt) to download"
    xargs -P 3 -L 1 sh -c 'curl -s -f --retry 3 -m 120 -o "$1" "$0" || rm -f "$1"' < todo.txt
    sleep 5
  done
  rm -f todo.txt; echo "$1 report days for 2025: $(ls rpts2025 | wc -l) of 365"
}
db hail; db wind; reports hail; reports wind
cd "$W/hail"
[ -f feats12.npz ] || python3 "$R/pipeline/make_feats12.py"
# the outlook gridding scripts read the 2.5-degree grid from layers12/*.npz (in the races: the reanalysis files)
mkdir -p layers12 && python3 -c "import numpy as np; F = np.load('feats12.npz'); np.savez('layers12/grid.npz', lat=F['lat'], lon=F['lon'])"
for pass in 1 2 3; do
  python3 "$R/race/hail/spc_grid.py" download 2017 2018 | tail -n 1
  python3 "$R/race/hail/spc_grid.py" download 2025 2025 | tail -n 1
done
find spc_zip -name '*.zip' -size -200c -delete
python3 "$R/race/hail/spc_grid.py" grid 2017 2024 | tail -n 1
python3 "$R/race/hail/spc_grid.py" grid 2025 2025 | tail -n 1
cd "$W/wind"
ln -sfn ../hail/spc_zip spc_zip; ln -sfn ../hail/layers12 layers12
python3 "$R/race/wind/spc_grid_wind.py" grid 2017 2024 | tail -n 1
python3 "$R/race/wind/spc_grid_wind.py" grid 2025 2025 | tail -n 1
echo "SPC data ready: outlook files $(ls "$W/hail/spc_zip" | wc -l)"
