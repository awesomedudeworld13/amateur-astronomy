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

## Secrets
Copy `.env.example` to `.env` and fill in your keys. `.env` is gitignored.
