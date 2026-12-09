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

## Run it (everyday)
Setup below is already done on this PC. Open the `StellarProject` folder in VS Code.

| I want to... | Do this |
|---|---|
| Use the app and simulations | Terminal → Run Task → **run API** (leave it running), then Run Task → **run app (JavaFX)**. Pick a star; the simulation is on the right. |
| Rebuild the C++ engine after editing `cpp/` | Stop the API (Ctrl+C in its terminal), then **Ctrl+Shift+B** |
| Debug the C++ engine | Set a breakpoint, Run and Debug → **C++: engine tests** → F5 |
| Run Python code | Open the file, Run and Debug → **Python: current file** → F5 |
| List planets in their star's habitable zone | `.\.venv\Scripts\python -m amateurastro.habitability` |
| Fetch, classify and age protostars within 500 pc | `.\.venv\Scripts\python -m amateurastro.protostars` |
| Train the mass model (still in progress) | `.\.venv\Scripts\python -m amateurastro.masses fetch`, then `train`, then `apply` |

The app does not call C++ directly: **app → API (Python) → engine (C++)**. So the API must be running, and the engine needs no separate start.

The Gaia archive often answers `Error 500` to `masses fetch`; `train` and `apply` only work after a fetch succeeds.

## Use it as a Python library
```powershell
pip install "git+https://github.com/awesomedudeworld13/astro-ml-lab"   # builds the C++ engine (needs a C++ compiler); later: pip install amateurastro
```
```python
import amateurastro as amast
amast.star("Proxima Cen")          # by name: SIMBAD + Gaia DR3 (needs internet)
amast.star(teff=5772, lum=1.0)     # by numbers (any key of pipeline.characterize)
```
Extras: `[xp]` (spectrum model, torch), `[server]` (REST API), `[transients]`, `[all]`. Data lives in `~/.amateurastro` (or `$AMATEURASTRO_HOME`). Tracks and models download on first use from the `data-v1` GitHub release, which needs the repo to be public.

## Setup (new PC only)
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]" pybind11 -Cwheel.cmake=false   # skip CMake: Ctrl+Shift+B builds the engine
.\.venv\Scripts\python -m amateurastro.mist          # MIST evolution tracks, ~660 MB download, 90 MB kept
```
Build the C++ engine: in VS Code, press **Ctrl+Shift+B**, which runs the "build engine (C++)" task. It configures, builds, runs ctest, and puts `stellar_engine.*.pyd` into `python/amateurastro/`.

Tests: `cd python; ..\.venv\Scripts\python -m pytest`

## Fill the local database
```powershell
.\.venv\Scripts\python -m amateurastro.ingest nearby 20      # Gaia stars within 20 pc
.\.venv\Scripts\python -m amateurastro.ingest exoplanets
.\.venv\Scripts\python -m amateurastro.ingest simbad "Proxima Cen" "Vega"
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
In VS Code: Terminal → Run Task → **run API**. Or run `.\.venv\Scripts\python -m amateurastro.api`.
It listens on http://127.0.0.1:8000 (this PC only); the interactive docs are at http://127.0.0.1:8000/docs.

| Endpoint | What |
|---|---|
| `GET /health` | row counts |
| `GET /stars?max_pc&limit&with_params` | cached stars, nearest first, with x/y/z in pc for the 3D map |
| `GET /stars/{id}` | one star + planets + SIMBAD name + current evolutionary state |
| `GET /stars/{id}/simulate?span_yr&steps` | +1 Myr (default) evolution of that star |
| `GET /simulate?mass&feh&age_yr&span_yr&steps` | evolution of any hypothetical star |
| `GET /stars/count` · `/planets/count` · `/objects/count` | row count of one table |
| `GET /risk?limit` | supernova candidates, soonest first |
| `GET /transients?days&limit` | recent supernova-like transients with their predicted type |
| `POST /characterize?span_yr&steps` | any star from whatever is known about it (below) |
| `POST /fetch/nearby?max_pc` · `/fetch/cone?ra&dec&radius_deg` · `/fetch/name?name` | pull new data from Gaia/SIMBAD into the cache |

### Characterize any star
POST whatever you know about a star as JSON (every field is optional). You get back its temperature, luminosity, radius, mass, life stage and, with `span_yr`, its future. Each value has a lo/hi range and the method it came from.
- **Brightness and distance:** `phot_g_mean_mag`, `bp_rp`, `parallax` (mas), `distance_pc`
- **Measured properties:** `teff`, `logg`, `mh`, `lum`, `mass`
- **Spectrum:** `xp_coefficients` (Gaia XP, 55 BP + 55 RP)
- **Errors:** `teff_err`, `parallax_error`, `phot_g_mean_mag_error`; these give lo/hi error bars on luminosity and radius
- **Young stars:** `young`, `j_m` (2MASS J), `ks_m`, `w1mpro`..`w4mpro`. A disk in the infrared marks a star as young, and then pre-main-sequence tracks are used.

Example, the young star BP Tau (gives about 2.7 Myr and 0.86 solar masses):
```json
{"bp_rp": 1.636, "j_m": 9.098, "parallax": 7.85, "young": true}
```

Gaia ids are sent as **strings**: they're 19 digits, which doesn't fit exactly in a JSON number.

## Secrets
Copy `.env.example` to `.env` and fill in your keys. `.env` is gitignored.
