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
          && $PY "$R/pipeline/live.py" "$cat" "$day" "$R/models/$cat.joblib" "$R/out/${cat}_$day.csv" ) || echo "$cat: no forecast made"
      # snow and heavy rain, since 23 Dec 2026: with the ladder (our two- and three-day forecasts for the same evening, issued before).
      # If their inputs cannot be had, the forecast just made without the ladder stays.
      if [ "$cat" != fog ] && [ -f "out/${cat}_$day.csv" ]; then
        cp race/days/hrrr_points.npz "$w/"
        ( cd "$w" && $PY "$R/pipeline/fetch_ahead.py" 1 "$day" ) && $PY pipeline/ladder_live.py "$w" models "${cat}1" "$day" "out/ladder_$cat.tmp" \
          && mv "out/ladder_$cat.tmp" "out/${cat}_$day.csv" && echo "$cat" >> out/ladder.txt || echo "$cat: made without the ladder"
        # and, since 23 Dec 2026, with ECMWF's ensemble as a second starting point; if it cannot be had, the ladder forecast stays
        timeout 300 $PY pipeline/world_live.py fetch 1 "$day" work_fc/ens && $PY pipeline/world_live.py "$w" models "${cat}1" "$day" work_fc/ens "out/world_$cat.tmp" \
          && mv "out/world_$cat.tmp" "out/${cat}_$day.csv" && echo "$cat" >> out/world.txt || echo "$cat: made without ECMWF"
        # and, since 24 Dec 2026, with the ingredients a forecaster looks at (snow and heavy rain) and the multi-gradient analysis (heavy rain);
        # if their inputs cannot be had, the forecast just made stays
        if grep -qx "$cat" out/world.txt 2>/dev/null && [ -f "models/ingr_${cat}1.joblib" ]; then
          timeout 200 $PY pipeline/ingr_live.py fetch "$w" "$day" ingr && { [ "$cat" != rain ] || timeout 200 $PY pipeline/ingr_live.py fetch "$w" "$day" multi; } \
            && timeout 300 $PY pipeline/ingr_live.py "$w" models "$cat" "$day" work_fc/ens "out/ingr_$cat.tmp" && mv "out/ingr_$cat.tmp" "out/${cat}_$day.csv" && echo "$cat" >> out/ingr.txt || echo "$cat: made without the ingredients"
        fi
      fi ;;
    hail|wind)
      # since 25 Dec 2026: hail (1 inch, 2 inches) and severe wind within 25 miles on the small cells (race/severe_fine, version B); one run makes both.
      # If its inputs cannot be had, the forecast by 2.5-degree regions below is made instead, and the app says "somewhere in this region".
      mkdir -p out/fine
      if [ ! -f "out/severe_$day.done" ] && [ ! -f "out/severe_$day.no" ]; then
        timeout 900 $PY pipeline/severe_live.py "$day" models/severe.joblib race/cells/stations.csv out && touch "out/severe_$day.done" || { rm -f out/{hail,wind}_"$day".csv out/fine/{hail,wind,sighail}_"$day".csv; touch "out/severe_$day.no"; echo "hail and wind: made by regions"; }
      fi
      [ ! -f "out/severe_$day.done" ] || continue
      h="work_fc/storm_$day/hail"; mkdir -p "$h" "work_fc/storm_$day/wind"
      if [ ! -f "$h/fetched" ]; then   # the HRRR 11 UTC inputs are shared by hail and wind
        ( cd "$h" && $PY "$R/pipeline/run_race_tool.py" grid "$R/models/$cat.joblib" \
            && for s in hrrr_days.py hrrr_fine.py hrrr_rt.py; do DAYS="$day" $PY "$R/pipeline/run_race_tool.py" storm "$s" 2000 2000 | tail -n 1; done )
        touch "$h/fetched"
      fi
      ( cd "work_fc/storm_$day/$cat" && $PY "$R/pipeline/live_storm.py" "$cat" "$day" "$R/models/$cat.joblib" "$R/out/${cat}_$day.csv" ) || echo "$cat: no forecast made" ;;
    tornado)                                      # since 25 Dec 2026: HRRR runs of 00, 06 and 11 UTC and SPC's early outlook (race/tornado, version L)
      mkdir -p out/fine
      timeout 900 $PY pipeline/torn_live.py "$day" models/tornado.joblib race/cells/stations.csv out/tornado.tmp out/fine/tornado.tmp \
        && mv out/tornado.tmp "out/tornado_$day.csv" && mv out/fine/tornado.tmp "out/fine/tornado_$day.csv" || echo "tornado: no forecast made" ;;
    thunder|humid|cold|ice)
      case "$cat" in thunder|humid) set5=pm ;; *) set5=night ;; esac
      w="work_fc/five_${set5}_$day"; mkdir -p "$w" && cp race/five/stations.csv "$w/"
      if [ ! -f "$w/fetched" ]; then   # the HRRR inputs and the station reports are shared by the forecasts of one set
        ( cd "$w" && DAYS="$day" $PY "$R/pipeline/run_race_tool.py" five "$set5" | tail -n 1; $PY "$R/pipeline/obs5.py" "$day" )
        touch "$w/fetched"
      fi
      ( cd "$w" && KEEP=1 $PY "$R/pipeline/live5.py" "$cat" "$day" "$R/models/$cat.joblib" "$R/out/${cat}_$day.csv" ) || echo "$cat: no forecast made"
      # dangerous cold, since 23 Dec 2026: with the stations around and the station memory (how far the HRRR was off here in the last weeks).
      # If its inputs cannot be had, the forecast just made stays.
      if [ "$cat" = cold ] && [ -f "out/cold_$day.csv" ] && [ -f models/cold_mem.joblib ]; then
        ( cd "$w" && DAYS="$($PY "$R/pipeline/mem5.py" window "$day")" timeout 420 $PY "$R/pipeline/run_race_tool.py" five nightmem | tail -n 1 \
            && NBACK=90 timeout 480 $PY "$R/pipeline/obs5.py" "$day" && $PY "$R/pipeline/mem5.py" cold "$day" "$R/models/cold_mem.joblib" "$R/out/cold_mem.tmp" ) \
          && mv out/cold_mem.tmp "out/cold_$day.csv" && echo cold >> out/ladder.txt || echo "cold: made without the station memory"
        # and, since 24 Dec 2026, with tilted fronts, the ingredients, the multi-gradient analysis and biomes; if their inputs cannot be had, the forecast just made stays
        cp race/days/hrrr_points.npz "$w/"
        if grep -qx cold out/ladder.txt 2>/dev/null && [ -f models/cold_full.joblib ]; then
          ( cd "$w" && DAYS="$day" timeout 300 $PY "$R/race/front/front.py" 0 1 | tail -n 1 && timeout 200 $PY "$R/pipeline/ingr_live.py" fetch . "$day" ingr && timeout 200 $PY "$R/pipeline/ingr_live.py" fetch . "$day" multi \
              && $PY "$R/pipeline/station_full_live.py" cold "$day" "$R/models/cold_full.joblib" "$R/out/cold_full.tmp" ) \
            && mv out/cold_full.tmp "out/cold_$day.csv" && echo cold >> out/ingr.txt || echo "cold: made without fronts, ingredients, gradients and biomes"
        fi
      fi
      # freezing rain, since 23 Dec 2026: with tilted fronts (where the front sits at each height and how it leans). If its inputs cannot be had, the forecast stays.
      if [ "$cat" = ice ] && [ -f "out/ice_$day.csv" ] && [ -f models/ice_front.joblib ]; then
        ( cd "$w" && DAYS="$day" timeout 300 $PY "$R/race/front/front.py" 0 1 | tail -n 1 && $PY "$R/pipeline/front_live.py" ice "$day" "$R/models/ice_front.joblib" "$R/out/ice_front.tmp" ) \
          && mv out/ice_front.tmp "out/ice_$day.csv" && echo ice >> out/ladder.txt || echo "ice: made without the tilted fronts"
        # and, since 24 Dec 2026, with the ingredients a forecaster looks at; if their inputs cannot be had, the forecast with the fronts stays
        cp race/days/hrrr_points.npz "$w/"
        if grep -qx ice out/ladder.txt 2>/dev/null && [ -f models/ice_ingr.joblib ]; then
          ( cd "$w" && timeout 200 $PY "$R/pipeline/ingr_live.py" fetch . "$day" ingr && $PY "$R/pipeline/station_ingr_live.py" ice "$day" "$R/models/ice_ingr.joblib" "$R/out/ice_ingr.tmp" ) \
            && mv out/ice_ingr.tmp "out/ice_$day.csv" && echo ice >> out/ingr.txt || echo "ice: made without the ingredients"
        fi
      fi ;;
    heat)
      # heat (version 2 of the heat race) also reads the week before the forecast day, the two earlier HRRR runs and this
      # morning's station reports; its work folder is the one of thunderstorms and humidity
      w="work_fc/five_pm_$day"; mkdir -p "$w" && cp race/five/stations.csv "$w/"
      ( cd "$w" && days=$($PY "$R/pipeline/live_heat.py" window "$day") \
          && DAYS="$days" $PY "$R/pipeline/run_race_tool.py" five pm | tail -n 1 \
          && for s in pm2 lag09 lag06; do DAYS="$day" $PY "$R/pipeline/run_race_tool.py" five "$s" | tail -n 1; done \
          && NBACK=8 MORNING=1 $PY "$R/pipeline/obs5.py" "$day" \
          && $PY "$R/pipeline/live_heat.py" "$day" "$R/models/heat.joblib" "$R/out/heat_$day.csv" ) || echo "heat: no forecast made" ;;
  esac
done 3< plan.txt
RUN=$(date -u +%Y-%m-%dT%H:%MZ)
$PY pipeline/build_hexes.py out incoming "$RUN" data
# The city watch log: adds the forecasts just made for the eight watch cities, and fills in NOAA's forecast and what
# happened for the nights that are over. A problem here never stops the forecasts themselves.
timeout 1500 $PY pipeline/watch.py run out data incoming "$RUN" || echo "watch: the log was not updated in this run"
# Two to five days ahead (snow and heavy rain): own files, so a problem here never touches tonight's forecasts.
$PY pipeline/ahead.py plan data models > plan_ahead.txt || : > plan_ahead.txt
echo "two- to five-day forecasts due:"; cat plan_ahead.txt
mkdir -p out/ahead out/fine
while read -r key day <&3; do
  lead=${key: -1}; w="work_fc/ahead"; mkdir -p "$w"; cp race/days/stations.csv race/days/hrrr_points.npz "$w/"
  if [ ! -f "$w/fetched_${lead}_$day" ]; then   # snow and rain of one evening share the download
    ( cd "$w" && $PY "$R/pipeline/fetch_ahead.py" "$lead" "$day" ) && touch "$w/fetched_${lead}_$day"
  fi
  $PY pipeline/ladder_live.py "$w" models "$key" "$day" "out/ahead/${key}_$day.csv" || { echo "$key: no forecast made"; continue; }
  # ECMWF's ensemble as a second starting point; if it cannot be had, the forecast just made stays
  # two days ahead, since 24 Dec 2026: the ingredients (and for heavy rain the multi-gradient groups) from the HRRR run of the day before the evening
  d2() { [ "$lead" != 2 ] || { timeout 300 $PY pipeline/ingr_live.py fetch "$1" "$day" ingr_d2 && { [ "${key%2}" != rain ] || timeout 300 $PY pipeline/ingr_live.py fetch "$1" "$day" multi_d2; }; } || echo "$key: without the two-day measures"; }
  d2 "$w"
  timeout 300 $PY pipeline/world_live.py fetch "$lead" "$day" work_fc/ens && $PY pipeline/world_live.py "$w" models "$key" "$day" work_fc/ens "out/world_$key.tmp" \
    && mv "out/world_$key.tmp" "out/ahead/${key}_$day.csv" && touch "work_fc/ens/$key" || echo "$key: made without ECMWF"
  if [ "$lead" -le 3 ]; then                    # the smaller map cells, for two and three days
    c="work_fc/ahead_cells"; mkdir -p "$c" && cp race/cells/* "$c/"
    if [ ! -f "$c/fetched_${lead}_$day" ]; then ( cd "$c" && $PY "$R/pipeline/fetch_ahead.py" "$lead" "$day" ) && touch "$c/fetched_${lead}_$day"; fi
    if [ -f "work_fc/ens/$key" ]; then d2 "$c"; $PY pipeline/world_live.py "$c" models "$key" "$day" work_fc/ens "out/fine/${key}_$day.csv" "$w" || echo "$key: no small cells"
    else $PY pipeline/ladder_live.py "$c" models "$key" "$day" "out/fine/${key}_$day.csv" "$w" || echo "$key: no small cells"; fi
  fi
done 3< plan_ahead.txt
$PY pipeline/ahead.py build out/ahead incoming "$RUN" data || echo "the two- and three-day files were not written in this run"
# The smaller map cells for tonight's snow and heavy rain: same models and inputs, more places. Extra only: a problem here leaves
# the forecasts above as they are, and the app then shows the large cells at every zoom.
for f in out/rain_*.csv out/snow_*.csv; do
  [ -f "$f" ] || continue
  b=$(basename "$f" .csv); key=${b%%_*}; day=${b#*_}; w="work_fc/cells_$key"; mkdir -p "$w" && cp race/cells/* "$w/"
  ( cd "$w" && cp hrrr_points.npz fog_points.npz && DAYS="$day" $PY "$R/pipeline/run_race_tool.py" hrrr "$key" 2000 2000 | tail -n 1 \
      && $PY "$R/pipeline/live.py" "$key" "$day" "$R/models/$key.joblib" "$R/out/fine/$b.csv" | tail -n 1 ) || echo "$key: no small cells"
  [ -f "out/fine/$b.csv" ] && ( cd "$w" && $PY "$R/pipeline/fetch_ahead.py" 1 "$day" ) && $PY pipeline/ladder_live.py "$w" models "${key}1" "$day" "out/fine/$key.tmp" "work_fc/$key" \
    && mv "out/fine/$key.tmp" "out/fine/$b.csv" || echo "$key: small cells made without the ladder"
  if [ -f "out/fine/$b.csv" ] && grep -qx "$key" out/world.txt 2>/dev/null; then
    $PY pipeline/world_live.py "$w" models "${key}1" "$day" work_fc/ens "out/fine/$key.tmp" && mv "out/fine/$key.tmp" "out/fine/$b.csv" || rm -f "out/fine/$b.csv"   # never small cells that disagree with the large ones
  fi
  if [ -f "out/fine/$b.csv" ] && grep -qx "$key" out/ingr.txt 2>/dev/null; then
    timeout 200 $PY pipeline/ingr_live.py fetch "$w" "$day" ingr && { [ "$key" != rain ] || timeout 300 $PY pipeline/ingr_live.py fetch "$w" "$day" multi; } \
      && timeout 300 $PY pipeline/ingr_live.py "$w" models "$key" "$day" work_fc/ens "out/fine/$key.tmp" && mv "out/fine/$key.tmp" "out/fine/$b.csv" || rm -f "out/fine/$b.csv"
  fi
done
$PY pipeline/fine.py out/fine incoming "$RUN" data || echo "the small cells were not written in this run"
# NOAA's chance of rain (NOAA's own forecast, for the map)
$PY pipeline/noaa_pop.py run incoming || echo "NOAA's chance of rain was not updated in this run"
rm -rf plan.txt plan_ahead.txt work_fc
