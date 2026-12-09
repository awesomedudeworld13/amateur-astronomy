# External dependencies

Everything amateurastro talks to outside your computer, what it reads there, and what breaks when that thing changes.
`python/tests/test_contracts.py` checks each of these every night (`.github/workflows/live.yml`). When a test there fails, find its row below.

## Star archives (queried at run time)

| Service | Used by | What we rely on | If it changes or goes down |
|---|---|---|---|
| **ESA Gaia archive, TAP** (`gea.esac.esa.int`, via `astroquery.gaia`) | `star("name")`, `ingest`, `masses`, `protostars` | `gaiadr3.gaia_source`: source_id, ra, dec, parallax, pmra, pmdec, radial_velocity, phot_g_mean_mag, bp_rp. `gaiadr3.astrophysical_parameters`: teff/logg/mh_gspphot, radius/lum/mass/age/evolstage_flame, ag_gspphot, `flags_gspspec`, and `<element>_gspspec` plus `_nlines` for each element in `describe.ELEMENTS` | A renamed column is an ADQL error, which `star()` reports as "Gaia unavailable". Maintenance downtime is common: the error says so. Big multi-join async queries return HTTP 500, so we query in shells. `test_gaia_source_columns`, `test_gaia_extras_columns` |
| **Gaia 2MASS cross-match** | `ingest.extras`, `masses`, `protostars` | The chain `tmass_psc_xsc_best_neighbour` → `tmass_psc_xsc_join` → `gaiadr1.tmass_original_valid ON designation = original_psc_source_id`; columns j_m, ks_m, ph_qual | A LEFT join through this chain returns 500 at any size, so the code uses INNER joins and merges in pandas. High proper-motion stars (Proxima, Barnard's) have no match. |
| **Gaia AllWISE cross-match** | `protostars` | `gaiadr3.allwise_best_neighbour`; W1-W4 | Protostar IR classes are lost. |
| **Gaia DataLink** (`Gaia.load_data`, `XP_CONTINUOUS`) | `xp.xp_continuous` (XP spectra → composition) | CSV with bp/rp coefficient strings | Down for hours at a time (all of 2026-12-07). `star()` then simply has no XP-based composition. `test_gaia_xp_datalink` |
| **Gaia bulk XP files** (`cdn.gea.esac.esa.int`, `gaia-dr4.eu-1.cdn77-storage.com`) | `xp fetch_bulk` (training only) | File naming by HEALPix level 8 | Only matters for retraining. |
| **Gaia login** (`GAIA_USER`/`GAIA_PASSWORD` in `.env`) | `ingest.gaia()` | Optional | Falls back to anonymous access. Sessions expire, so `xp` logs in again on 401. |
| **SIMBAD** (`ingest.SIMBAD_SERVERS`: CDS first, then the Harvard mirror) | `star("name")`, `/fetch/name`, `risk` names | votable fields `otype`, `sp_type`, `ids` (the Gaia DR3 id is parsed out of `ids`) | CDS returned 404 for days in 2026-12, so add or reorder mirrors in `SIMBAD_SERVERS`. If the `ids` format changes, names stop finding Gaia stars. `test_simbad_fields` |
| **VizieR** (`vizier.cfa.harvard.edu`) | `risk` (Hipparcos `I/239/hip_main`), `xp` training (APOGEE `III/286`) | HIP, RAICRS, DEICRS, Vmag, Plx, e_Plx, B-V, SpType | The supernova-risk list can't be refreshed. The stored copy keeps working. `test_hipparcos_on_vizier` |
| **NASA Exoplanet Archive** (`pscomppars`) | `ingest exoplanets` | Columns in `ingest.PLANET_COLS`, including `gaia_dr3_id` | The planet list can't be refreshed. `test_exoplanets` |
| **ZTF Bright Transient Survey** (`sites.astro.caltech.edu/ztf/bts/explorer.php?format=csv`) | `transients` training | CSV with ZTFID, type, redshift | Only matters for retraining. `test_ztf_bts_csv` |
| **ALeRCE** (`alerce` package) | `transients poll`, `/transients` | `query_objects`: oid, meanra, meandec, class, probability. `query_detections`: mjd, fid, magpsf, sigmapsf, isdiffpos | The live transients tab stops updating. The package already warns its ZTF backend default will change to "multisurvey". `test_alerce_detections` |

## Files we download once

| What | Where | Checked how |
|---|---|---|
| **MIST stellar tracks** (`mist.URL`, mist.science) | Only `python -m amateurastro.mist` (a rebuild). Users get our shrunk copy from `data-v1`. | `test_mist_tarballs_reachable` |
| **Models and shrunk tracks** | GitHub release `data-v1` | `db.ASSETS` pins a sha256 per file: a changed or truncated file is refused, and an outdated local copy is fetched again. **Never replace a file in a release: upload under a new name or a new release, and update `ASSETS`.** live.yml's `downloads` job fetches every entry. |
| **Desktop app jars** (win, mac, mac-aarch64, linux) | GitHub release `app-v1` | Same sha256 pinning. Rebuild with `gradlew fatJar -Pfx=<platform>`. |

The repo must stay public, or every new user's first `star()` fails to download its models.

## Software we build or run on

| Thing | Pinned where | What breaks |
|---|---|---|
| **Python** 3.11 to 3.14 | `pyproject.toml` `requires-python`, the CI matrix | `contextlib.chdir` needs 3.11. |
| **astroquery** ≥ 0.4.12 | pyproject | Its logger: never call `logging.getLogger("astroquery")` before astroquery is imported (it crashes every query); use `astroquery.log`. The Gaia and SIMBAD APIs change between versions. |
| **lightgbm** | pyproject | On macOS it needs `brew install libomp`, or importing it fails with "Library not loaded: libomp.dylib". The transients model also needs scikit-learn (`pip install amateurastro[transients]`). |
| **torch** (optional) | `xp` extra | Models load with `weights_only=True`, so a newer torch reading an older file is fine. |
| **pybind11 + a C++17 compiler** | `pyproject` build-system, `cpp/CMakeLists.txt` | Without pybind11, CMake stops with an error. Wheels are built by cibuildwheel, so users without a compiler get a prebuilt one. |
| **Java 25 + JavaFX 27** | `java/build.gradle` | `amast.app()` checks for Java ≥ 25 and points to adoptium.net otherwise. Needs `--enable-native-access=ALL-UNNAMED`. |
| **GitHub Actions** runners and actions | `.github/workflows/*.yml` | macOS runners are sometimes scarce, so Mac wheels publish in their own job (`publish-mac`, skip-existing). |
| **PyPI trusted publishing** | PyPI project settings ↔ `wheels.yml` environment `pypi` | Renaming the repo, the workflow file or the environment breaks publishing ("invalid-publisher"). Update the publisher on PyPI first. |
