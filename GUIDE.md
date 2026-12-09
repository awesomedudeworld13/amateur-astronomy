# amateurastro: function guide

Everything you can call, what to give it, and what you get back. For installing, see the [README](README.md).

```python
import amateurastro as amast
```

The library has three functions:

| Function | What it does |
|---|---|
| [`amast.star()`](#amaststar) | Works out everything it can about a star, from a name or from numbers you give it. **Start here.** |
| [`amast.summary()`](#amastsummary) | Turns a result into readable text. |
| [`amast.characterize()`](#amastcharacterize) | Same as `star()`, but takes a dictionary and never goes online. |

---

## `amast.star()`

```python
r = amast.star(name=None, **inputs)
```

Give it a star's name, some numbers, or both. It fills in whatever it can (temperature, luminosity, radius, mass, life stage, future) and tells you where each answer came from.

**By name:** it looks the star up online, in SIMBAD for the name and then Gaia DR3 for the measurements. This needs an internet connection.

```python
r = amast.star("Proxima Cen")
r = amast.star("HD 10700")          # any name SIMBAD knows: HD, HIP, Gaia DR3 ..., common names
```

**By numbers:** this works offline, after the first-use download.

```python
r = amast.star(temperature=5772, luminosity=1.0)              # the Sun
r = amast.star(teff=3000, magnitude=10, distance=80)          # a red dwarf
r = amast.star(phot_g_mean_mag=8.0, bp_rp=1.0, parallax=50.0) # straight from a Gaia table
```

**Both:** your numbers replace the catalogue's.

```python
r = amast.star("Tau Ceti", mh=-0.5)  # use my metallicity instead of Gaia's
```

### Inputs

Every input is optional, but you need enough of them to get anywhere (see [what it needs](#what-it-needs-for-each-answer)). Where a row has two names, either one works.

| Input | Everyday name | What it is | Units / example |
|---|---|---|---|
| `teff` | `temperature` | surface temperature | kelvin; the Sun is 5772 |
| `lum` | `luminosity` | total light given off | times the Sun's; the Sun is 1 |
| `mass` | | mass, if you already know it | times the Sun's |
| `logg` | `gravity` | surface gravity (log g) | the Sun is 4.44; giants ~2, dwarfs ~4.5-5 |
| `mh` | `metallicity`, `feh` | metal content [M/H] | 0 = like the Sun; -1 = a tenth of the Sun's |
| `phot_g_mean_mag` | `magnitude` | brightness as seen from Earth, in Gaia's G band | magnitudes; bigger = fainter |
| `bp_rp` | `color`, `colour` | Gaia BP-RP color | ~0 for white stars, ~0.8 the Sun, 2-4 red dwarfs |
| `parallax` | | Gaia parallax | milliarcseconds (distance in pc = 1000 / parallax) |
| `distance_pc` | `distance` | distance | parsecs (1 pc = 3.26 light years) |
| `ks_m`, `j_m` | | 2MASS infrared magnitudes | Ks gives very good red dwarf masses |
| `w1mpro` ... `w4mpro` | | WISE infrared magnitudes | used to spot young stars with dusty disks |
| `a_g` | | dimming by dust | magnitudes in G (looked up for named stars beyond 100 pc) |
| `young` | | the star is known to be very young | `young=True` (in a star-forming region) |
| `teff_err` | | uncertainty in temperature | kelvin |
| `parallax_error` | | uncertainty in parallax | milliarcseconds |
| `phot_g_mean_mag_error` | | uncertainty in G magnitude | magnitudes |
| `xp_coefficients` | | a Gaia XP spectrum (110 numbers) | needs the `[xp]` extra |

The three `_err`/`_error` inputs only widen the "likely" ranges. Leave them out if you don't know them.

### What it needs for each answer

| To get | Give at least |
|---|---|
| luminosity | `lum`, or `teff` + `magnitude` + (`distance` or `parallax`) |
| radius | `teff` + luminosity |
| mass | `mass`, or `teff` + luminosity, or `magnitude` + `color` + `parallax` (the machine-learning model), or `ks_m` + distance for a red dwarf |
| life stage and future | a mass, plus `teff` + luminosity for the age (without them, a light star gets an assumed age of 5 billion years) |

If it can't work something out, that answer is missing from the result, and a note says why.

### Mistakes it catches

```python
amast.star(temprature=5000)
# TypeError: unknown input 'temprature' (did you mean 'temperature'?). Valid inputs: ...
amast.star(teff="hot")
# TypeError: teff should be a number, got 'hot'
amast.star()
# TypeError: give a star name, e.g. star("Tau Ceti"), or numbers, e.g. star(teff=5772, lum=1.0)
```

Numbers typed as text, like `teff="5772"`, are accepted.

---

## `amast.summary()`

```python
text = amast.summary(r)
```

Takes a result from `star()` or `characterize()` and returns it as plain text, one line per answer. Print it to see it:

```python
print(amast.summary(amast.star(temperature=5772, luminosity=1.0)))
```
```
Temperature: 5,772 K  [from: your input]
Luminosity: 1 x the Sun  [from: your input]
Radius: 1 x the Sun  [from: temperature + luminosity]
Mass: 0.953 x the Sun, likely 0.866 to 1.04  [from: stellar evolution models (MIST)]
Life stage: main sequence, about 7.21 billion years old
Next: red giant branch in about 4.7 billion years
```

- **"likely X to Y"** is the range the true value probably falls in (about a 2-in-3 chance).
- **[from: ...]** says how each number was found (see [where answers come from](#where-answers-come-from)).
- **Note:** lines explain anything assumed, skipped or unusual.

---

## `amast.characterize()`

```python
r = amast.characterize({"teff": 5772, "lum": 1.0})
```

The engine behind `star()`. It takes one dictionary using the short input names (`teff`, `lum`, `distance_pc`, ...); the everyday names don't work here. It never goes online and doesn't check for typos: an unknown key is silently ignored. Use `star()` unless you're feeding it rows from your own table, for example:

```python
import pandas as pd
table = pd.read_csv("my_stars.csv")      # columns named teff, lum, ...
results = [amast.characterize(row.dropna().to_dict()) for _, row in table.iterrows()]
```

---

## The result

`star()` and `characterize()` both return a Python dictionary:

| Key | What's in it |
|---|---|
| `r["params"]` | every answer, by name (below) |
| `r["state"]` | the star's life stage and future (below), or `None` if there wasn't enough to go on |
| `r["feh"]` | the metal content the evolution models used (0 = like the Sun) |
| `r["notes"]` | a list of plain-language notes |
| `r["inputs"]` | what was used as input (`star()` only), including what it looked up |

### `r["params"]`

Each answer is a small dictionary:

```python
m = r["params"]["mass"]
m["value"]    # best guess, e.g. 0.953
m["lo"]       # low end of the likely range (None if there's no range)
m["hi"]       # high end
m["method"]   # how it was found, e.g. "fit_mass (MIST tracks)"
```

The possible answers:

| Name | What it is | Units |
|---|---|---|
| `teff` | surface temperature | kelvin |
| `lum` | luminosity | times the Sun's |
| `radius` | radius | times the Sun's |
| `mass` | mass | times the Sun's |
| `age_myr` | age (young stars only) | millions of years |
| `distance_pc` | distance | parsecs |
| `logg` | surface gravity | log g |
| `mh` | metals [M/H] | 0 = like the Sun |
| `fe_h`, `alpham`, `c_fe`, `n_fe`, `mg_fe`, `si_fe`, `ca_fe` | detailed chemistry, only from an XP spectrum | relative to the Sun |
| `ir_slope` | infrared slope (young stars with disks) | |

**Not every answer is always there.** Check before you use one, or Python stops with `KeyError`:

```python
if "mass" in r["params"]:
    print(r["params"]["mass"]["value"])
else:
    print(r["notes"])     # says what was missing
```

### `r["state"]`

The star's state on its evolution track, from the MIST stellar models:

| Attribute | What it is | Units |
|---|---|---|
| `.age` | age | years |
| `.mass` | current mass (big stars lose some over time) | times the Sun's |
| `.phase` | life stage, as a number (below) | |
| `.next_phase` | the stage it moves to next | |
| `.next_phase_in` | how long until then | years |
| `.lifetime` | total time from birth to the end of its track | years |
| `.alive` | still shining as a normal star? | True / False |
| `.logL`, `.logTeff`, `.logR` | luminosity, temperature, radius as log10 | log of Sun units / kelvin |

```python
s = r["state"]
print(s.age / 1e9, "billion years old")
print(10 ** s.logL, "times the Sun's luminosity")
```

**Life stage numbers** (`amast.pipeline.PHASES` turns them into words):

| Number | Stage | In plain words |
|---|---|---|
| -1 | pre-main sequence | still forming and shrinking; not burning hydrogen yet |
| 0 | main sequence | burning hydrogen in its core, like the Sun now (most of a star's life) |
| 2 | red giant branch | core out of hydrogen; the star swells up and cools |
| 3 | core helium burning | burning helium in its core |
| 4 | early AGB | swelling again after the core's helium runs out |
| 5 | thermally pulsing AGB | puffing off its outer layers in pulses |
| 6 | post-AGB | outer layers gone; the hot core is exposed (on its way to a white dwarf) |
| 9 | Wolf-Rayet | a very massive star stripped down to a hot core |
| -99 | end of track | the models stop here |

### Where answers come from

The `[from: ...]` part of `summary()`, and `method` in `r["params"]`:

| `method` | Shown as | Meaning |
|---|---|---|
| `given` | your input | you gave it |
| `Gaia DR3` | Gaia DR3 | measured by the Gaia space telescope |
| `parallax` | Gaia parallax | distance from Gaia's parallax |
| `G + distance + BC_G` | brightness + distance | luminosity from how bright it looks and how far away it is |
| `Stefan-Boltzmann` | temperature + luminosity | radius: a star's size follows from its temperature and total light |
| `fit_mass (MIST tracks)` | stellar evolution models (MIST) | the mass whose evolution track passes closest to the star's temperature and luminosity |
| `ml_photometry` | machine-learning model (brightness + color) | mass from Gaia brightness, color and parallax, trained on red dwarf masses |
| `Mann 2019 (M_Ks)` | infrared brightness (Mann et al. 2019) | red dwarf mass from 2MASS Ks brightness; very accurate (about 3%) |
| `xp_mlp` | Gaia spectrum model | from a Gaia XP spectrum |
| `pre-main-sequence tracks` | pre-main-sequence tracks | young-star models |
| `BP-RP (young K/M star)` | BP-RP (young K/M star) | temperature of a young star from its color |

---

## Recipes

**Many stars in a loop:**

```python
for name in ["Proxima Cen", "Barnard's star", "Tau Ceti"]:
    r = amast.star(name)
    print(name, r["params"].get("mass", {}).get("value"))
```

**Just the numbers you care about:**

```python
r = amast.star(teff=4500, luminosity=0.3)
p = r["params"]
print(p["radius"]["value"], p["mass"]["value"], r["state"].age / 1e9)
```

**Put the result in a table:**

```python
import pandas as pd
pd.DataFrame(r["params"]).T          # one row per answer: value, lo, hi, method
```

---

## Good to know

- **First use downloads about 90 MB** (star tracks and models) into `~/.amateurastro`. Set the `AMATEURASTRO_HOME` environment variable to put them somewhere else. If a download gets cut off, the next run picks up what's missing.
- **Very bright stars** (Vega, Betelgeuse, Sirius ...) aren't in Gaia, so `star("Vega")` can't find measurements. Look up their temperature and luminosity and pass those in.
- **Ages of ordinary main-sequence stars are rough.** A star barely moves on the temperature-luminosity chart for most of its life. Red dwarfs can't be dated this way at all, so they get an assumed 5 billion years.
- **Odd input combinations give odd stars.** For example, `teff=3000, magnitude=10, distance=80` works out to a star 2 times the Sun's luminosity at 3000 K. No ordinary red dwarf is that bright, so the result is a very young star that's still contracting. Real red dwarfs at 80 pc are around magnitude 17-19.
