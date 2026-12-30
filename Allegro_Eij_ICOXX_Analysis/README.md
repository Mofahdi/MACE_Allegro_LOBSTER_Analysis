# Allegro Eij / ICOXX Analysis

This workflow loads crystal-structure metadata, runs a trained Allegro model, intersects the Allegro edge graph with ICOXX bond data from Lobster, and then analyzes how the Allegro edge energy $E_{ij}$ relates to bond distance, ICOHP, ICOBI, and learned edge-feature embeddings.

The graph data is stored using PyTorch tensors: `src` and `dst` hold edge
connectivity, with node and edge attributes in `ndata` and `edata` dictionaries.

The current pipeline includes:

- edge-level extraction of paired Allegro and ICOXX quantities
- PCA on the Allegro edge-feature matrix
- scatter plots of $E_{ij}$ versus bond distance and ICOXX values
- linear-probe regression for predicting ICOHP or ICOBI from the Allegro edge features
- distance-correlation summaries for the PCA space and the target scalar quantities

## Project files

- `allegro_eij_icoxx_analysis.py` — main analysis class, plotting functions, and regression workflow
- `allegro_graph_pipeline.py` — model loading, graph construction, and graph transforms
- `icoxx_graph.py` — ICOXX graph conversion and bond parsing
- `torch_graph.py` — Torch-native graph container used by both graph builders
- `distance_correlation.py` — bootstrap-based distance-correlation utilities
- `run_allegro_eij_icoxx_analysis.py` — command-line entry point for the full analysis
- `README.md` — project usage and output description

## Dependencies

This project is built around the following stack:

- Python 3.12.13
- PyTorch 2.4.0
- ASE 3.29.0
- scikit-learn 1.9.0
- pandas 3.0.6
- NumPy 2.5.3
- matplotlib 3.11.1
- pymatgen 2026.5.4
- nequip-allegro 0.8.3
- dcor 0.7


## Installation

First create an environment and activate it

```bash
conda create -n allegro_icoxx python=3.12.13
```
```bash
conda activate allegro_icoxx
```

Install the project dependencies from the requirements file:

```bash
pip install -r requirements.txt
```

## Input data

The analysis expects a CSV file with at least a `mat_path` column. Each row should point to a structure directory whose contents include:

- `CONTCAR.gz`
- `ICOHPLIST.lobster.gz`
- `ICOBILIST.lobster.gz`

The code also reads an `id` column when present and uses it in the output tables for tracking individual structures or edges.

Example metadata file:

```csv
id,mat_path
1,/path/to/material_1
2,/path/to/material_2
3,/path/to/material_3
.......
```

The script also expects a trained Allegro model package, for example:

```text
Allegro-OAM-L-0.1.nequip.zip
```

The default script uses:

- `df_path="mp_data_paths.csv"` (change it with `--df-path`)
- `model_path="Allegro-OAM-L-0.1.nequip.zip"`

## How the analysis works

The main execution flow in `run_allegro_eij_icoxx_analysis.py` is:

1. Load the metadata CSV and model.
2. Build the Allegro graph and ICOXX graph for each structure.
3. Intersect the two graphs on matching bond edges.
4. Extract:
   - `ids`
   - `Eijs`
   - `EijFeats`
   - `icohps`
   - `icobis`
   - `dists`
5. Standardize and reduce the edge-feature matrix with PCA.
6. Save scatter plots and summary statistics for:
   - $E_{ij}$ vs. bond distance
   - $E_{ij}$ vs. ICOHP
   - $E_{ij}$ vs. ICOBI
   - PCA feature space colored by distance and ICOXX values
7. Train and save linear-probe models to predict ICOHP or ICOBI from the Allegro edge embeddings.
8. Compute bootstrap distance-correlation summaries for the PCA and scalar features.

## Running the analysis

From the project directory, run:

```bash
python run_allegro_eij_icoxx_analysis.py \
  --num-dcor-samples 20 \
  --dcor-sample-size 50000 \
  --extension .pdf \
  --dpi 800
```

`--extension` sets the file extension for the analysis plots, including the
leading dot. It defaults to `.png`; for example, use `--extension .pdf` to save
those plots as PDF files. Plot names in the script are extension-free, so do
not include an extension in the plot name itself.

The default arguments are defined in the script, so this also works:

```bash
python run_allegro_eij_icoxx_analysis.py 
```


Command-line arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `--df-path` | `mp_data_paths.csv` | Path to the CSV file with the `id` and `mat_path` columns of the structures to analyze. |
| `--num-dcor-samples` | `20` | Number of bootstrap samples used for distance-correlation estimates. |
| `--dcor-sample-size` | `50000` | Number of observations sampled in each bootstrap iteration. |
| `--extension` | `.png` | File extension for saved figures, including the leading dot (for example, `.png`, `.pdf`, or `.jpg`). |
| `--dpi` | `800` | Resolution in dots per inch for saved figures. |

The selected extension applies to figure outputs throughout the workflow. It does not change the extensions of JSON summaries, CSV files, or serialized model files.
The script automatically uses GPU if available and falls back to CPU otherwise.

## Generated outputs

The pipeline creates two output folders in the current working directory if they do not already exist:

- `EijAnalysis/`
- `LinearProbe/`

The analysis runs twice: once with the original Allegro $E_{ij}$ and edge features, and once with symmetric versions, where each value is the average of the $i \to j$ and $j \to i$ edges. Each output folder has a `nonsym/` and a `sym/` subfolder for the two runs, and the symmetric file names also have a `_sym` suffix, for example `EijAnalysis/nonsym/Eij_vs_ICOHP.png` and `EijAnalysis/sym/Eij_vs_ICOHP_sym.png`. Both linear probes use the same `LinearProbe/material_train_test_split.csv`.

### Log files

Everything printed during each run is shown in the terminal and also saved to a log file in that run's `EijAnalysis/` subfolder:

| Run | Log file |
| --- | --- |
| Non-symmetric | `EijAnalysis/nonsym/analysis_output.txt` |
| Symmetric | `EijAnalysis/sym/analysis_output_sym.txt` |

Each log contains the PCA explained variance, the number of edges, the Pearson and distance correlations, the linear-probe MAE and R², and the distance-correlation matrices. Each new run overwrites the log from the previous run.

### `EijAnalysis/` outputs

This folder contains scatter plots and tabular summaries such as:

- `Eij_vs_distance.png`
- `Eij_vs_ICOHP.png`
- `Eij_vs_ICOBI.png`
- `PCA_feature_space_distance.png`
- `PCA_feature_space_ICOHP.png`
- `PCA_feature_space_ICOBI.png`
- `Eij_vs_distance_data.csv`
- `Eij_vs_ICOHP_data.csv`
- `Eij_vs_ICOBI_data.csv`
- `PCA_feature_space_distance_data.csv`
- `PCA_feature_space_ICOHP_data.csv`
- `PCA_feature_space_ICOBI_data.csv`
- `PCA_distance_dcor_mean.json`
- `PCA_distance_dcor_std.json`
- `PCA_ICOHP_dcor_mean.json`
- `PCA_ICOHP_dcor_std.json`
- `PCA_ICOBI_dcor_mean.json`
- `PCA_ICOBI_dcor_std.json`
- `analysis_output.txt` (log of the printed output)

### `LinearProbe/` outputs

This folder stores the trained linear-regression models and evaluation tables:

- `linear_probe_ICOHP_model.pkl`
- `linear_probe_ICOBI_model.pkl`
- `linear_probe_ICOHP_results.csv`
- `linear_probe_ICOBI_results.csv`
- `linear_probe_ICOHP.png`
- `linear_probe_ICOBI.png`

## Notes and caveats

- The graph intersection step expects the Allegro graph and ICOXX graph to be aligned on comparable edge-level structure after filtering.
- Large datasets can be expensive because the script performs per-structure graph construction, regression, and bootstrap distance-correlation estimation.
- Increasing `--dcor-sample-size` or `--num-dcor-samples` will increase runtime and memory use.
- The code is intended for reproducible analysis and result generation rather than only quick visual inspection.

## Typical workflow

1. Prepare a metadata CSV with `mat_path` entries (and an optional `id` column).
2. Ensure the trained Allegro model file is available in the working directory or edit the model path in the script.
3. Run the analysis command.
4. Review the generated plots and summary tables in `EijAnalysis/` and `LinearProbe/`.
