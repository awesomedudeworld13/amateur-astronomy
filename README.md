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

## Secrets
Copy `.env.example` to `.env` and fill in your keys. `.env` is gitignored.
