# japan-facade-noise-sunlight

Code for estimating nighttime road traffic noise, winter-solstice direct sunlight, and openness in front of the window for each façade orientation and height of every building in a city-wide 3D city model, and for matching the estimates to rental listings. The estimates were made for about 4.9 million buildings in seven Japanese cities (Sapporo, Sendai, the 23 wards of Tokyo, Nagoya, Osaka, Hiroshima, and Fukuoka) from the 3D city model PLATEAU (LOD1) and the Road Traffic Census.

The code and the estimates accompany a manuscript by Daisuke Matsushita that has been submitted for publication. The reference will be added here when it is published.

日本語の説明は [README_ja.md](README_ja.md) にあります。

## Estimates

The tables of the estimates (one row per building, with columns for 8 façade orientations × 9 heights) are archived on Zenodo: https://doi.org/10.5281/zenodo.24858327 (35 Parquet files, 2.7 GB, CC BY 4.0). They can be used without running the code.

| City | Buildings with noise estimates | Buildings with sunlight and openness estimates |
|---|---|---|
| Sapporo | 581,119 | 627,243 |
| Sendai | 377,407 | 402,976 |
| Tokyo (23 wards) | 1,910,035 | 1,909,969 |
| Nagoya | 665,935 | 677,186 |
| Osaka | 593,325 | 593,307 |
| Hiroshima | 357,783 | 365,099 |
| Fukuoka | 333,538 | 354,223 |
| Total | 4,819,142 | 4,930,003 |

Noise was calculated for buildings with a footprint of 10 m² or more.

## Maps

**Interactive map: https://m138.github.io/japan-facade-noise-sunlight/** (cells of about 100 m in the seven cities; every façade of every building in four districts of Tokyo and Osaka, at a selected height)

**3D view: https://m138.github.io/japan-facade-noise-sunlight/3d.html** (every PLATEAU building of the seven cities in 3D, with each façade colored by height band; the buildings are read in tiles of about 500 m around the view)

![Tokyo (23 wards): estimated façade nighttime noise and winter-solstice sunlight](maps/tokyo.png)

![Osaka: estimated façade nighttime noise and winter-solstice sunlight](maps/osaka.png)

Other cities: [Sapporo](maps/sapporo.png), [Sendai](maps/sendai.png), [Nagoya](maps/nagoya.png), [Hiroshima](maps/hiroshima.png), [Fukuoka](maps/fukuoka.png).

The values are model estimates. The façade noise estimates have not been compared with measurements at façades.

## Contents

| Folder | Contents |
|---|---|
| `1_facade_noise/` | Nighttime road traffic noise at each façade with screening by buildings |
| `2_facade_sunlight_openness/` | Download and parsing of the PLATEAU buildings; winter-solstice direct sunlight; openness in front of the façade; façade angles |
| `3_validation/` | Comparison of the grid-based sunlight calculation with a polygon-based calculation and with an analytical solution |
| `4_listing_analysis/` | Extraction of rental listings, matching to buildings and façades, and within-building regressions (needs licensed data; see below) |
| `5_pooling_across_cities/` | Pooling of the city estimates (fixed effect and random effects) |
| `6_figures/` | City-wide 3D views, the maps in `maps/`, a block-level 3D view, and the data of the interactive map and the 3D view (`web_grid.py`, `web_blocks.py`, `web_tiles3d.py`, `web_grid3d.py`) |
| `7_supplement_tables/` | Summary of the façade noise tables by city and height |
| `maps/` | Maps of the seven cities (PNG) |
| `docs/` | Interactive map and 3D view (GitHub Pages) |

Each script has a one-line English description at the top. The other comments and the labels printed by the scripts are in Japanese.

### 1_facade_noise

- Tokyo and Osaka: `parse_bldg.py` and `parse_osaka.py` read the PLATEAU buildings. `shield2.py` (Tokyo, run by ward with `run_ward.sh`) and `shield3_osaka.py` (Osaka, run by tile with `osaka_tiles.py`) calculate the values at 4 m with and without screening. `shieldH.py` calculates the values at nine heights for both cities (`osaka_tilesH.py` runs it by tile for Osaka).
- Other five cities: `shieldH7.py` is the same calculation as `shieldH.py`. It differs in the coordinate system, in the region used for the bias correction, and in the treatment of underground expressways (see "Method in brief"). `tiles7.py` and `run7.sh` split each city into tiles and run it.
- `ovt2.py` and `ovt3.py` extract the road segments and tunnel flags of the five cities from the Overture Maps data. `tunnels7.parquet` holds the 579 segments with a tunnel flag from the output of `ovt3.py` (columns `id`, `city`, `class`, `subclass`, `name`, `frac_t`, `tgeom`); `shieldH7.py` reads it. This file is derived from OpenStreetMap and has its own license (see "License and sources").

### 2_facade_sunlight_openness

`getcity.py` downloads and reads the PLATEAU buildings of a city, and `combine.py` joins them into one table. `sunH.py` calculates direct sunlight (`merge.py` joins its tiles). `openH7.py` calculates openness. `facadeqc7.py` calculates the angle between each façade and the center of its orientation group and a shape index of the footprint.

### 3_validation

`val.py` compares the grid-based sunlight with a polygon-based calculation at 4,800 receptors at six sites in Tokyo and Osaka. `synth.py` compares it with an analytical solution for a simple layout.

### 4_listing_analysis

`01_extract.py` extracts the listings. `02_noise.py`, `04_plateau.py`, and `04b_plateau_sun.py` match the listed buildings to the PLATEAU buildings. `jload.py` holds the common loader, which assigns each apartment the values of the façade of its window orientation at the height class of its floor, and the fixed-effects estimator with cluster-robust standard errors. `29_run7.py` runs the seven cities in one pass. `30_core7.py` estimates the main models for each city, and `31_resolution.py` compares spatial resolutions (one value per building, the window façade at 4 m, and the window façade at the height of the floor). The other numbered scripts are the supplementary analyses (separate and joint models, openness, within-building differences, definitions of listing duration, reliability of the match to the façade, sunlight categories by listed orientation, mentions of sunlight in listings, and splits of the sample). `noise_lib.py` holds the source emission and propagation functions of the nationwide noise model (https://github.com/m138/japan-night-road-noise).

The docstrings show the commands of the analysis kit, in which these scripts were in a folder named `src`. They mention `03_regress.py` and `13_floor_noise.py`, which belong to an earlier stage of the work and are not in this repository.

### 5_pooling_across_cities, 6_figures, 7_supplement_tables

`meta_core7.py`, `pool_res.py`, `se_harmon_tab.py`, `meta7.py`, and `meta_dur.py` pool the aggregate output of the listing analysis across cities with inverse-variance weights (fixed effect) and the DerSimonian and Laird random-effects model. `wide3d7.py` draws the city-wide 3D views, `city_maps.py` makes the maps in `maps/` from them, `compose7h_en.py` assembles the seven cities with a location map, and `fig2_en.py` draws a block-level 3D view. `s3_profile.py` summarizes the façade noise tables.

## Data that are not included

The rental listings are the LIFULL HOME'S Dataset, which is provided to researchers by LIFULL Co., Ltd. through the Informatics Research Data Repository of the National Institute of Informatics, Japan (https://www.nii.ac.jp/dsc/idr/). The terms of use do not allow redistribution. This repository contains no listing data and no results at the level of individual apartments or buildings. The scripts in `4_listing_analysis/` were run on the computer where the data are held; they write aggregate results only (coefficients, standard errors, and counts), which are reported in the manuscript.

## How to run

Python 3.10 or later. `pip install -r requirements.txt`. The commands below are run from the root of this repository, and the paths in the scripts are relative to it:

| Path | Contents |
|---|---|
| `inputs/` | Inputs of the noise model: `geo/traffic_census_2021_converted.parquet`, `census27.csv`, and `national_validation_points.csv` (see [DATA_SOURCES.md](DATA_SOURCES.md)) |
| `data/plateau/` | `tokyo23_bldg.parquet`, `osaka_bldg.parquet`, `tokyo23_bldgH.parquet`, `osaka_bldgH.parquet` |
| `data/bldg_<city>/` | `<city>_bldg.parquet` of the other five cities |
| `data/plateauH/` | `<city>_bldgH.parquet` of the other five cities |
| `data/sunJ/` | `<city>_sunJ.parquet` of the seven cities |
| `data/admin/` | Municipal boundaries used to clip the city-wide views (`municipalities_v4.gpkg`) |
| `data/results/`, `data/climate/` | Aggregate output of the listing analysis and climatological normals of the seven cities (`city_climate.csv`), read by `meta7.py` and `meta_dur.py` |
| `work/` | Intermediate files |

The tables under `data/` are the files of the Zenodo archive, so the figures and the summaries can be made without repeating the calculations. The scripts in `4_listing_analysis/` take their folders as command-line arguments. The usage line is at the top of each script.

1. Buildings. Save the file list of the PLATEAU data catalog for each city, for example `curl -o work/plateau/01100.json https://api.plateauview.mlit.go.jp/datacatalog/citygml/01100` (municipality codes: Sapporo 01100, Sendai 04100, Nagoya 23100, Osaka 27100, Hiroshima 34100, Fukuoka 40130). For the five cities, `python 2_facade_sunlight_openness/getcity.py 01100` downloads and reads the building files, and `python 2_facade_sunlight_openness/combine.py 01100 data/bldg_sapporo/sapporo_bldg.parquet` writes the building table. For Osaka, create the folders `work/plateau/osaka/gml` and `work/plateau/osaka/pq` and run `python 1_facade_noise/parse_osaka.py work/plateau/27100.json work/plateau/osaka 0 1`. The wards of Tokyo are downloaded in the next step.
2. Façade noise. Tokyo: `bash 1_facade_noise/run_ward.sh 13101` for each ward (municipality codes 13101 to 13123) gives the values at 4 m, and `python 1_facade_noise/shieldH.py tokyo work/plateau/w/13101/bldg.parquet work/plateau/w/13101/out` gives the values at nine heights. Osaka: `python 1_facade_noise/osaka_tiles.py 0 1` and `python 1_facade_noise/osaka_tilesH.py 0 1`. Other five cities: `bash 1_facade_noise/run7.sh`.
3. Sunlight and openness, for each city (`tokyo`, `osaka`, `sapporo`, `sendai`, `nagoya`, `hiroshima`, or `fukuoka`; the last argument is the number of processes): `python 2_facade_sunlight_openness/sunH.py sapporo work/sun/sapporo 4`, then `python 2_facade_sunlight_openness/merge.py sapporo data/sunJ/sapporo_sunJ.parquet`; `python 2_facade_sunlight_openness/openH7.py sapporo work/open/sapporo 4`; `python 2_facade_sunlight_openness/facadeqc7.py sapporo data/facadeqc/sapporo_facadeqc.parquet`.
4. Joining. The noise scripts write one file per ward or tile, and `openH7.py` one file per tile. The city tables are the concatenation of these files (`pandas.concat`, one row per building). The openness tables of the archive keep the columns `gid`, `fd_*`, and `opn_*`.
5. Validation (optional): `python 3_validation/val.py work/val.csv 800` and `python 3_validation/synth.py`.
6. Listing analysis (needs the licensed data): `01_extract.py`, `02_noise.py`, `04_plateau.py` or `04b_plateau_sun.py`, then `29_run7.py` and the other analysis scripts.
7. Pooling, figures, and summaries: the scripts in `5_pooling_across_cities/`, `6_figures/`, and `7_supplement_tables/`.

The PLATEAU calculations ran on one four-core computer: sunlight for Tokyo took about 40 minutes, openness for Tokyo about 7 minutes, and façade noise for the five other cities about 50 minutes in total.

## Method in brief

- Buildings: footprints (`lod0RoofEdge`, or `lod0FootPrint` when it is absent) and `measuredHeight` of the PLATEAU building models (LOD1), of the latest fiscal year available for each city in December 2026 (2020 for Sapporo; 2022 for Nagoya; 2024 for Sendai, Hiroshima, and Fukuoka; 2025 for Tokyo and Osaka).
- Façades: each edge of the footprint of 2 m or longer is a façade edge. Edges are grouped into eight orientations by the direction of the outward normal (north, northeast, east, southeast, south, southwest, west, and northwest), and receptors are placed about every 10 m along the edge at nine heights (1.5, 4, 7.5, 10.5, 13.5, 18, 25.5, 36, and 50 m above ground).
- Noise: *L*<sub>night</sub> (22:00–06:00) from the roads covered by the 2021 Road Traffic Census within 200 m, with the source emission of the nationwide model (simplified ASJ RTN-Model 2018) and its bias correction against roadside measurements (by region for ordinary roads and by road type for expressways). Roads are divided into point sources at 10-m intervals; receptors are 0.3 m outside the façade. When the line from a source to a receptor crosses a building, the diffraction correction of ASJ RTN-Model 2018 is applied from the path difference over the top of the building (upper limit 20 dB). Expressways are treated as elevated (source height 10 m), and expressways that run underground are removed: by route name in Tokyo and Osaka, and within 30 m of the tunnel segments of the Overture Maps road data in the other five cities. Façade values are length-weighted energy means over the edges of the same orientation. The lower limit is 40 dB. Reflected sound is not included.
- Sunlight: on a 1-m grid height map of the buildings, at receptors 0.6 m outside the façade. For 8:00 to 16:00 on the winter solstice, at 10-minute steps, a step counts as sunlit when the sun is in front of the façade and the ray toward the sun (up to 1,200 m) is not blocked by buildings. Sunlight from 6:00 to 18:00 on the spring equinox and from 14:00 to 18:00 on the summer solstice is calculated in the same way.
- Openness: horizontal rays from the same receptors. The first measure is the distance, in the direction that the façade faces, to the nearest building taller than the receptor height (capped at 300 m). The second is a visible sky fraction (0 to 1): for nine directions within ±80° of the facing direction, 1 − sin θ is calculated from the elevation angle θ of the surrounding buildings and averaged with larger weights for directions closer to the facing direction.
- Matching to apartments: a listed building is matched to the PLATEAU building whose footprint contains the listing location or, if there is none, to the nearest building within 15 m. An apartment is given the values of the façade with the same orientation as its window at the height class of its floor (1st floor 1.5 m, 2nd 4 m, 3rd 7.5 m, 4th 10.5 m, 5th 13.5 m, 6th–7th 18 m, 8th–10th 25.5 m, 11th–14th 36 m, 15th or higher 50 m).

## Limitations

- PLATEAU LOD1 has no eaves, balconies, or trees, and the ground is treated as flat; sunlight and screening are calculated without them.
- The noise estimates include only the roads covered by the Road Traffic Census. They have not been compared with measurements at façades.
- The sunlight estimate is the time during which direct sunlight can reach the façade. It differs from the actual sunshine duration, which depends on cloud cover, and from the solar radiation entering a window.
- The fiscal years of the building models differ by city (2020 to 2025), and the traffic volumes are those of fiscal year 2021.

## License and sources

- Code: MIT License ([LICENSE](LICENSE)).
- Maps in `maps/`: CC BY 4.0.
- `1_facade_noise/tunnels7.parquet`: Open Database License (ODbL) v1.0 (https://opendatacommons.org/licenses/odbl/1-0/). It is an extract of the Overture Maps transportation theme (release 2026-11-18.0), which contains OpenStreetMap data. © OpenStreetMap contributors, Overture Maps Foundation.

Source: Ministry of Land, Infrastructure, Transport and Tourism, PLATEAU website (https://www.mlit.go.jp/plateau/). The maps and the estimates were created by the author by processing the 3D city models (Project PLATEAU) of Sapporo City (fiscal year 2020), Sendai City (2024), the 23 wards of Tokyo (2025), Nagoya City (2022), Osaka City (2025), Hiroshima City (2024), and Fukuoka City (2024) (Ministry of Land, Infrastructure, Transport and Tourism, https://www.mlit.go.jp/plateau/open-data/). They were made by the author, not by the Ministry. The PLATEAU data are used under the PLATEAU Site Policy (https://www.mlit.go.jp/plateau/site-policy/; Public Data License, Version 1.0, compatible with CC BY 4.0).

Traffic volumes: 2021 Road Traffic Census (Ministry of Land, Infrastructure, Transport and Tourism), processed by the author. The other sources are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Citation

See [CITATION.cff](CITATION.cff). The code is also archived on Zenodo: https://doi.org/10.5281/zenodo.25075941. Funding: JSPS KAKENHI Grant Number JP24K01053.
