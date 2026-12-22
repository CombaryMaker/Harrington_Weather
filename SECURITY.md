# Security

Harrington Weather (Patent Pending) is a free public weather map. It has no accounts, stores no personal data, and has no server of its own: the app is a static page, and the daily forecast is computed by a scheduled job in this repository.

## Reporting a problem

Please report a suspected security problem privately, using the "Report a vulnerability" button on this repository's Security tab. Please do not open a public issue for it.

## What is in place

App page
- A Content-Security-Policy allows only this site's own scripts and styles, and lets the page fetch data only from the map host (OpenFreeMap) and the NOAA hosts it uses. There is no inline script and no third-party script host; the map library (MapLibre) is served from this repository.
- All text that comes from outside (NOAA alerts, forecast files) is written as plain text, never as HTML, and outside data is checked before it is drawn.
- No cookies, no tracking, no account. Location is used only on the device, and only if the user taps the locate button.
- A Harrington forecast is shown only while its forecast window is current; after that the app shows NOAA.

Forecast pipeline
- GitHub Actions are pinned to exact commits. Python packages are pinned to exact versions with hash checking.
- Least privilege: jobs that download data or run outside packages can only read the repository. Only a small publish job can write, and it runs no outside code; it checks the new forecast file (allowed fields, value ranges, size, location) before committing it.
- The city watch log (data/watch/log.csv) is append-only in effect: the publish job, using only the Python standard library, refuses a new log in which a published forecast, NOAA call or outcome was changed, a published row is missing, a forecast is dated after its window started, or a station is outside the fixed list. The log page (watch.html) has the same strict Content-Security-Policy as the app and writes all log text with textContent.
- Workflows run only on a schedule or when started by hand by the repository owner. They do not run on pull requests.
- Each frozen model is stored with its SHA-256, and the forecast code refuses to load a model that does not match.
- No secrets are stored in this repository; none are needed.

## For maintainers

Model files (`models/*.joblib`) are Python pickles. Never accept a model file, or a change to `.github/workflows/`, from a pull request by someone you do not know.
