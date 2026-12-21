#!/bin/bash
# Harrington Weather - computes the Harrington forecasts that are due now and writes the app's data files to incoming/.
# Run from the repository folder (the forecast job does). Each category that cannot be forecast (inputs not complete,
# no frozen model yet) is skipped, and the app shows NOAA for it.
set -uo pipefail
R=$(pwd); PY=${PYTHON:-python}
$PY pipeline/plan.py data models > plan.txt
echo "forecasts due:"; cat plan.txt
rm -rf out work_fc && mkdir -p out
while read -r cat day <&3; do
  case "$cat" in
    fog|rain|snow)
      w="work_fc/$cat"; mkdir -p "$w" && cp "race/$cat/stations.csv" "$w/"
      ( cd "$w" && DAYS="$day" $PY "$R/pipeline/run_race_tool.py" hrrr "$cat" 2000 2000 \
          && $PY "$R/pipeline/live.py" "$cat" "$day" "$R/models/$cat.joblib" "$R/out/${cat}_$day.csv" ) || echo "$cat: no forecast made" ;;
    hail|wind)
      h="work_fc/storm_$day/hail"; mkdir -p "$h" "work_fc/storm_$day/wind"
      if [ ! -f "$h/fetched" ]; then   # the HRRR 11 UTC inputs are shared by hail and wind
        ( cd "$h" && $PY "$R/pipeline/run_race_tool.py" grid "$R/models/$cat.joblib" \
            && for s in hrrr_days.py hrrr_fine.py hrrr_rt.py; do DAYS="$day" $PY "$R/pipeline/run_race_tool.py" storm "$s" 2000 2000 | tail -n 1; done )
        touch "$h/fetched"
      fi
      ( cd "work_fc/storm_$day/$cat" && $PY "$R/pipeline/live_storm.py" "$cat" "$day" "$R/models/$cat.joblib" "$R/out/${cat}_$day.csv" ) || echo "$cat: no forecast made" ;;
  esac
done 3< plan.txt
$PY pipeline/build_hexes.py out incoming "$(date -u +%Y-%m-%dT%H:%MZ)" data
rm -rf plan.txt work_fc
