# Time-Causal Multi-View Expert Fusion for Early Sepsis Warning with Irregular and Incomplete ICU Time Series

This repository contains the experimental code for *Time-Causal Multi-View Expert Fusion for Early Sepsis Warning with Irregular and Incomplete ICU Time Series*. It builds the native, path-signature and completion-augmented experts for the PhysioNet/CinC Challenge 2019. The evaluation uses hospital A for development and hospital B for the final test.

## Set up

Use Python 3.11 in a fresh environment. For the full run, plan for at least 20 GB of free disk space and preferably 32 GB of RAM. A CUDA-capable GPU speeds up imputer training and feature generation. CPU execution is supported.

~~~sh
python -m venv .venv
~~~

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then install the dependencies.

~~~sh
python -m pip install -r requirements.txt
~~~

The tested environment uses PyTorch 2.6.0 with CUDA 12.4 for GPU support. On Windows or Linux with a compatible NVIDIA driver, install the CUDA wheel using `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` before installing the remaining requirements. Use `--device cpu` to force CPU execution.

## Download the data

Get the two public training archives from the [PhysioNet Challenge data page](https://physionet.org/content/challenge-2019/1.0.0/), DOI [10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857). Extract the files into the following structure. The directory passed to `--data-root` must directly contain the two hospital folders.

~~~text
runs/
  data/
    training_setA/
      p*.psv
    training_setB/
      p*.psv
~~~

## Run the experiments

Run the quick check first. It selects 12 patients per class from each hospital and runs imputation, view construction, expert training, score calibration, fusion and export for all three seeds. The small sample and shorter training are intended for checking the pipeline.

~~~sh
python src/run.py --data-root runs/data --smoke --device cpu --threads 2
~~~

The full experiment uses 20,336 hospital-A stays and 20,000 hospital-B stays. It builds all features directly from the raw files, trains the BRITS imputer once on A and uses only the forward RITS pass at inference. Run names are unique so tests and full experiments can coexist. Use `--seeds 3` for one fold seed or omit it for all three.

~~~sh
python src/run.py --data-root runs/data --threads 4 --run-name paper
~~~

Each run writes the learned imputer, feature matrices, per-seed results and evaluation figures under `runs/<run-name>/`. The `aggregate/seed_aggregate.md` and `aggregate/seed_aggregate.json` files contain the two main result tables. Each per-seed `s_primary_eval_matrix.json` also contains the operating thresholds, alert burden, calibration and activation metrics for the supplementary tables. Git ignores the entire `runs/` directory.

After a three-seed run, export the supplementary tables as CSV and LaTeX to `runs/<run-name>/supplementary/`.

~~~sh
python src/export_supplementary_results.py paper
~~~

## Historical experiment settings

The signature view uses partial SOFA, BUN/creatinine, and MAP, in that order, for all three seeds. The historical version used SaO2/FiO2 as the third channel for seeds 11 and 17. See the [historical implementation](https://github.com/lizhengyang2023/sepsis-multi-expert-fusion/tree/e62d702de8d0d47a70ed4d7cfef60d3194d9e137) for the earlier experiment configuration. The signature folds use the original RandomState shuffle, while the native and completion folds use NumPy's Generator. Both split at patient level and stratify by whether the stay contains a positive label. Hospital-B labels are used for final reporting. Alert thresholds, isotonic calibration and R3 regularization are fitted using hospital-A out-of-fold scores.

The fusion evaluation covers signature alone plus three expert pools crossed with R1, R2 and R3. The output reports the official Normalized Utility, AUROC, average precision and alert-rate measures. The cohort is retrospective. Differences in PyTorch hardware and numerical libraries can affect retrained scores and the selected alert thresholds.

## Attribution

The work uses the [2019 PhysioNet/CinC Challenge](https://doi.org/10.1097/CCM.0000000000004145) evaluation protocol and a path-signature feature view based on Morrill et al., *Can I get your signature?* See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution.

