# astro-ml-lab

Stellar machine-learning lab:
- supernova progenitor risk and live transient classification
- star phase-change prediction and +1 Myr evolution simulation
- protostar tracking
- property prediction for newly observed stars

Data comes from ESA Gaia, NASA (Exoplanet Archive, MAST), ZTF/ALeRCE, TNS and others.

| Part | Language | Folder |
|---|---|---|
| Data, ML, REST API | Python | `python/` |
| Stellar evolution engine | C++ (pybind11) | `cpp/` |
| Desktop app | Java (JavaFX) | `java/` |

See [PLAN.md](PLAN.md) for the full plan and milestones.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e "python[dev]" pybind11
.\.venv\Scripts\python -m astroml.mist          # MIST evolution tracks, ~660 MB download, 90 MB kept
```
Build the C++ engine: in VS Code, press **Ctrl+Shift+B**, which runs the "build engine (C++)" task. It configures, builds, runs ctest, and puts `stellar_engine.*.pyd` into `python/astroml/`.

Tests: `cd python; ..\.venv\Scripts\python -m pytest`

## Fill the local database
```powershell
.\.venv\Scripts\python -m astroml.ingest nearby 20      # Gaia stars within 20 pc
.\.venv\Scripts\python -m astroml.ingest exoplanets
.\.venv\Scripts\python -m astroml.ingest simbad "Proxima Cen" "Vega"
```

## Desktop app (JavaFX)
1. Start the API: Terminal → Run Task → **run API**.
2. Start the app: Terminal → Run Task → **run app (JavaFX)**, or run `cd java; .\gradlew run`.

- **Left:** cached stars, nearest first. **Within (pc)** + **Show** filters the list; **Download from Gaia** fetches more stars.
- **Find:** looks up any star name with SIMBAD (for example Vega, Barnard's star, Wolf 1061) and opens it.
- **HR diagram:** temperature vs luminosity, colored by temperature. Click a dot to select that star.
- **3D map:** drag to rotate, scroll to zoom, click a star to select it. The Sun is gold at the center.
- **Right:** star details, life stage, planets, and the evolution simulation (+1 Myr up to end of life) with play/pause and a time slider. The path is drawn on the HR diagram.

Java tests: `cd java; .\gradlew test`

## Local API (for the JavaFX app)
In VS Code: Terminal → Run Task → **run API**. Or run `.\.venv\Scripts\python -m astroml.api`.
It listens on http://127.0.0.1:8000 (this PC only); the interactive docs are at http://127.0.0.1:8000/docs.

| Endpoint | What |
|---|---|
| `GET /health` | row counts |
| `GET /stars?max_pc&limit&with_params` | cached stars, nearest first, with x/y/z in pc for the 3D map |
| `GET /stars/{id}` | one star + planets + SIMBAD name + current evolutionary state |
| `GET /stars/{id}/simulate?span_yr&steps` | +1 Myr (default) evolution of that star |
| `GET /simulate?mass&feh&age_yr&span_yr&steps` | evolution of any hypothetical star |
| `POST /fetch/nearby?max_pc` · `/fetch/cone?ra&dec&radius_deg` · `/fetch/name?name` | pull new data from Gaia/SIMBAD into the cache |

Gaia ids are sent as **strings**: they're 19 digits, which doesn't fit exactly in a JSON number.

## Secrets
Copy `.env.example` to `.env` and fill in your keys. `.env` is gitignored.
