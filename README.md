# amateurastro

Give it whatever you know about a star (a name, or a few numbers) and it estimates the rest: temperature, luminosity, radius, mass, age, composition, where the star is in its life, and what happens to it next.

```python
import amateurastro as amast

r = amast.star("Proxima Cen")      # look a star up by name
print(amast.summary(r))
```
```
Temperature: 2,829 K  [from: Gaia DR3]
Surface gravity (log g): 5.14  [from: Gaia DR3]
Metals [M/H]: -0.181 (0 = same as the Sun)  [from: Gaia DR3]
Distance: 1.3 parsecs  [from: Gaia parallax]
Luminosity: 0.00214 x the Sun  [from: brightness + distance]
Radius: 0.193 x the Sun  [from: temperature + luminosity]
Mass: 0.12 x the Sun, likely 0.113 to 0.126  [from: machine-learning model (brightness + color)]
Life stage: main sequence, about 5 billion years old
Next: the end of its hydrogen (it never becomes a red giant: it heats up, then fades to a white dwarf) in about 2.21 trillion years
Spectral type: M6V (main-sequence dwarf)  [from: temperature + gravity]
Catalogued type: M5.5Ve  [from: SIMBAD, measured from its spectrum]
Color: red (#ffb362)
Brightness: magnitude 11.3; to see it: a small telescope (100-150 mm)
Constellation: Centaurus
Emission: Its catalogued type M5.5Ve has an 'e': emission lines seen, usually hydrogen (H-alpha at 656.3 nm).
Lines to look for:
  - titanium oxide (TiO) molecular bands, deeper in cooler stars: edges at 476.1, 495.4, 516.7, 544.8, 615.9 and 705.4 nm
  - vanadium oxide (VO) bands in the coolest (M7 and later)
  - neutral calcium (Ca I) at 422.7 nm, sodium D (Na I) at 589.0 and 589.6 nm, potassium (K I) at 766.5 and 769.9 nm
  - hydrogen, almost gone
Note: Age unknown; assumed 5 Gyr (doesn't change the life stage of a star this light).
```

Every function, input and output is explained in the **[function guide](https://github.com/awesomedudeworld13/amateur-astronomy/blob/main/GUIDE.md)**.

## Getting started (step by step)

**1. Install it.** You need Python 3.11 or newer ([python.org](https://www.python.org/downloads/)). Then, in a terminal (PowerShell on Windows, Terminal on macOS):

```
pip install amateurastro
```

**2. Open Python.** Type `python` in the terminal and press Enter. You'll see a `>>>` prompt. (Or put the lines below in a file like `mystar.py` and run `python mystar.py`.)

**3. Ask about a star by name:**

```python
import amateurastro as amast
r = amast.star("Tau Ceti")
print(amast.summary(r))
```

The first time, it downloads about 110 MB of star models into a folder called `.amateurastro` in your home folder. That happens once; after that it's quick. Looking a star up by name needs internet.

**4. Or give it numbers you know.** Every input is optional; give whatever you have:

```python
r = amast.star(teff=5772, lum=1.0)               # temperature (K) and brightness (x the Sun): the Sun
r = amast.star(phot_g_mean_mag=8.0, bp_rp=1.0, parallax=50.0)   # Gaia magnitude, color, parallax
print(amast.summary(r))
```

**5. Use a single number in your own code.** Each result is a Python dictionary. For example, the mass:

```python
m = r["params"]["mass"]
print(m["value"], m["lo"], m["hi"])   # best guess, and the likely range
```

`r["params"]` holds every estimate (`teff`, `lum`, `radius`, `mass`, `age_myr`, ...), and `r["notes"]` holds the plain-language notes.
If something couldn't be worked out from what you gave, it's simply missing, and `r["params"]["mass"]` stops with `KeyError: 'mass'`. The notes say why. To check first:

```python
if "mass" in r["params"]:
    print(r["params"]["mass"]["value"])
else:
    print(r["notes"])
```

**6. Open the desktop app** (needs Java 25+, free from [adoptium.net](https://adoptium.net)):

```python
amast.app()
```

**Inputs you can give** (all optional; everyday names like `temperature=`, `luminosity=`, `distance=` and `metallicity=` work too, and a typo gets a "did you mean" hint):

| Input | Meaning |
|---|---|
| `teff` | surface temperature in kelvin (the Sun: 5772) |
| `lum` | luminosity, in units of the Sun's |
| `mass` | mass, in units of the Sun's (if you already know it) |
| `logg`, `mh` | surface gravity (log g) and metals [M/H] (0 = like the Sun) |
| `phot_g_mean_mag`, `bp_rp` | Gaia G magnitude and BP-RP color |
| `parallax` or `distance_pc` | parallax in milliarcseconds, or distance in parsecs |
| `ks_m`, `j_m` | 2MASS infrared magnitudes (Ks gives very good masses for red dwarfs) |
| `a_g` | dust dimming in magnitudes (looked up automatically for named stars beyond 100 pc) |
| `young=True` | the star is known to be very young (in a star-forming region) |
| `teff_err`, `parallax_error`, `phot_g_mean_mag_error` | your measurement errors, for the ranges |

**If something goes wrong:**

- *"SIMBAD doesn't know ..."*: try another name for the star (e.g. "HD 10700" for Tau Ceti), or give numbers instead.
- *"no Gaia DR3 counterpart (too bright for Gaia?)"*: very bright stars like Vega and Betelgeuse aren't in Gaia. Look up their temperature and luminosity and pass those in.
- *"Not enough data for a mass"* or `KeyError: 'mass'`: it needs at least a temperature plus a luminosity (or a magnitude and a distance).
- Network errors: the star archives are sometimes down. Wait a bit and try again.

## Install from source

```
pip install "git+https://github.com/awesomedudeworld13/amateur-astronomy"
```

This compiles a small C++ engine, so you need a C++ compiler (Visual Studio Build Tools on Windows, Xcode tools on macOS, gcc on Linux). `pip install amateurastro` doesn't need one: it gets a ready-made version for Windows, macOS and Linux. Optional extras: `[xp]` for the Gaia spectrum model (pulls in PyTorch), `[server]` for the REST API, `[transients]` for the live supernova classifier, or `[all]`.

The stellar tracks and trained models download on first use into `~/.amateurastro` (set `AMATEURASTRO_HOME` to put them somewhere else).

## What's inside

| Part | What it does |
|---|---|
| `star()` / `characterize()` | The main chain: whatever you know → Teff → luminosity → radius → mass and life stage → simulated future |
| C++ engine (`cpp/`) | Interpolates the MIST stellar evolution tracks: a star's state at any age, its future, and the mass and age that best fit an HR-diagram position |
| Mass model | LightGBM, mass from Gaia brightness and colors alone (for stars without a temperature) |
| XP spectrum model | PyTorch network, temperature, gravity and chemistry from a Gaia XP spectrum |
| Protostars | Finds young stars with dusty disks within 500 pc from their infrared colors and estimates their ages |
| Supernova risk | Ranks massive nearby stars by how soon they could reach core collapse |
| Live transients | Classifies new supernovas from ZTF light curves (Ia, II, Ib/c, superluminous, other) |
| Habitable zone | Lists known exoplanets that orbit where liquid water is possible |

## How accurate is it?

Measured on stars the models never saw during training:

| What | Result |
|---|---|
| Mass from HR position, vs 324 eclipsing-binary stars with measured masses | median error 5.1%; masses below 0.6 M☉ run ~11% low |
| Mass model vs its labels | 0.3% with 2MASS Ks, 1.5% with Gaia colors only |
| XP spectrum model | Teff ±44 K, [M/H] ±0.05 dex for typical stars; weaker below 3500 K and above 7000 K |
| Supernova type, full light curve | 87% correct (macro-F1 0.57); first 10 days only: macro-F1 0.40 |
| Protostar ages | regions come out in the right order (ρ Oph 1.8 < Taurus 2.5 < Upper Sco 3.5 Myr), but groups older than ~3 Myr come out ~2x too young |

Known gaps: no dust correction for distant stars, no luminosity without a distance, and main-sequence ages are very uncertain (a star barely changes for most of its life). Stars too bright for Gaia (Vega, Betelgeuse) need their numbers passed in directly.

## Desktop app and API

There is also a desktop app with an HR diagram, a 3D map of nearby stars, life-simulation playback, a supernova-risk tab and a live-transients tab. **Open it from Python:**

```python
import amateurastro as amast
amast.app()
```

The first time, this downloads the app (~10 MB). It also starts the local server the app talks to, inside your Python session, then opens the window. Close the window to get your Python prompt back.

- **It needs Java 25 or newer**, free from [adoptium.net](https://adoptium.net) (choose "Temurin 25"). After installing, open a new terminal so Python can find it. Without it, `amast.app()` tells you what's missing.
- The console may say `Unsupported JavaFX configuration`. That's harmless.
- The live-transients tab also needs `pip install "amateurastro[transients]"`.
- If something else is using port 8000, use `amast.app(port=8001)`.

**From a source checkout** (to work on the app itself): run `python -m amateurastro.api` in one terminal (the server, docs at http://127.0.0.1:8000/docs) and `cd java; ./gradlew run` in another.

The server is a REST API you can also use directly:

| Endpoint | What |
|---|---|
| `POST /characterize?span_yr&steps` | any star from whatever is known about it (same inputs as `star()`) |
| `GET /stars?max_pc&limit` · `GET /stars/{id}` | cached stars, one star with its planets and life stage |
| `GET /stars/{id}/simulate` · `GET /simulate?mass&feh&age_yr` | evolve a cached or hypothetical star |
| `GET /risk` · `GET /transients` | supernova candidates, recent transients with predicted types |
| `POST /fetch/nearby` · `/fetch/cone` · `/fetch/name` | pull new stars from Gaia/SIMBAD into the local cache |

Gaia source ids are sent as strings: they're 19 digits, which doesn't fit exactly in a JSON number.

Errors: `422` means the input can't be right (a negative temperature, NaN, a star outside the models), and the
`detail` says which input. `503` means Gaia, SIMBAD or a download isn't answering; try again later. The server
only answers programs on your own computer: requests from other websites open in your browser get `403`.

### Inputs `star()` and `/characterize` understand

All optional:

- brightness and distance: `phot_g_mean_mag`, `bp_rp`, `parallax` (mas), `distance_pc`
- measured properties: `teff`, `logg`, `mh`, `lum`, `mass`
- spectrum: `xp_coefficients` (Gaia XP, 55 BP + 55 RP)
- errors: `teff_err`, `parallax_error`, `phot_g_mean_mag_error`
- young stars: `young`, `j_m` (2MASS J), `ks_m`, `w1mpro`..`w4mpro`
- spectral type and position: `sp_type` (e.g. "K3V", from your own spectroscope), `ra`, `dec` (degrees)

## Development

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]" -Cwheel.cmake=false
cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release    # builds the engine into python/amateurastro/
ctest --test-dir cpp/build -C Release
.venv/Scripts/python -m ruff check python                             # lint (rules in pyproject.toml)
cd python && ../.venv/Scripts/python -m pytest -m "not live"         # "live" tests need internet
cd ../java && ./gradlew test                                          # app tests
```

CI (`.github/workflows/ci.yml`) runs all of these on every push, plus the C++ tests under AddressSanitizer
and UBSan; a release is only built when they pass.

Retraining (needs internet; the Gaia archive is often flaky, so the downloads retry and resume):

```
python -m amateurastro.mist                       # MIST tracks
python -m amateurastro.masses fetch|train|apply
python -m amateurastro.xp fetch_bulk|fetch_rare|train
python -m amateurastro.transients fetch|train|poll
python -m amateurastro.protostars
```

Optional `.env` (see `.env.example`): a free Gaia archive account gets bigger query limits.

## Data and credits

This builds on public data and published models. Please cite them if you use the results:

- **Gaia DR3** (ESA): astrometry, photometry, XP spectra. Gaia Collaboration, Vallenari et al. 2023
- **MIST** stellar evolution tracks: Choi et al. 2016, Dotter 2016
- **APOGEE DR17** (SDSS): training labels for the spectrum model. Abdurro'uf et al. 2022
- **2MASS** and **WISE**: infrared photometry
- **M-dwarf masses**: Mann et al. 2019. **Eclipsing binaries**: DEBCat (Southworth 2015)
- **Bolometric corrections and colors**: Pecaut & Mamajek 2013
- **ZTF Bright Transient Survey** labels and **ALeRCE** light curves
- **SIMBAD** (CDS) and the **NASA Exoplanet Archive**
- **Habitable zone**: Kopparapu et al. 2014
