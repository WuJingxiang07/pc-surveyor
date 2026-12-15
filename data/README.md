# Data

Public datasets used in the manuscript:

- **USGS 3DEP LiDAR** — U.S. Geological Survey National Map Downloader:
  https://apps.nationalmap.gov/downloader/
- **ISPRS WG III/3 ground filtering benchmark** — ISPRS FILTERTEST site:
  https://www.utwente.nl/en/itc/isprs/wgIII-3/filtertest/

Place downloaded files under `data/raw/` (for example `data/raw/usgs_3dep/` and
`data/raw/alameda/`). Large raw data is **not** included in this repository.

Synthetic datasets are generated locally:

```bash
python data/generate_test_data.py
python data/generate_multi_terrain.py
```

Run all scripts from the repository root; data paths are relative to it.
