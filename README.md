# CoVEvoAgent

**A sequence-driven framework for functional assessment and traceable reporting in SARS-CoV-2 genomic surveillance.**

CoVEvoAgent couples CoVEvo, a sequence-only model trained in two stages, with external serological and
evolutionary context and a traceable reporting layer. CoVEvo predicts the functional effect of Spike
mutations from sequence alone; the reporting layer ties every number in a surveillance brief to its source.

## Overview

CoVEvo uses ESM2-650M with LoRA domain adaptation (DAPT) and supervised fine-tuning on deep mutational
scanning labels. The primary model is **CoVEvo** (`covevo_c1300`; three label-derived site features set to zero; validation step 1300).
Outputs are per-mutation effect scores, antibody-specific escape scores, a composite risk ranking for a
sequence batch, and a source-linked report.

## Installation

Python 3.10 and one CUDA GPU for training and scoring.

```bash
git clone https://github.com/zjupgx/CoVEvoAgent.git
cd CoVEvoAgent

conda create -n covevoagent python=3.10 -y && conda activate covevoagent
pip install -c constraints.txt torch==2.6.0 transformers==5.9.0 peft==0.19.1 \
  numpy pandas scipy scikit-learn biopython datasets accelerate fair-esm pyyaml tqdm \
  safetensors matplotlib pyarrow tensorboard pytest

export PYTHONPATH=$PWD/src
export COVEVOAGENT_DATA=$PWD/data COVEVOAGENT_MODELS=$PWD/models

python -c "from covevoagent import paths; print(paths.describe_environment())"
```

Download the ESM2 backbone (2.6 GB, not redistributed):

```bash
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"
```

Exact package versions and troubleshooting: [`docs/INSTALL.md`](docs/INSTALL.md).

## Data and models

Eleven files — the DAPT adapter, the CoVEvo adapter and its config, the CoVEvo-escape adapter, the two
head bundles, and five train splits — are deposited on **Zenodo**; `MANIFEST.tsv` lists
every path, size and SHA-256.

**Zenodo concept DOI: [10.5281/zenodo.22893829](https://doi.org/10.5281/zenodo.22893829).**

Unzip the files archive at the repository root and the heads archive into one directory exported as
`COVEVOAGENT_HEADS`:

```bash
cd /path/to/your/CoVEvoAgent
DL=/path/to/zenodo_download

unzip "$DL/CoVEvoAgent_v1.1.0_files.zip" -d .

mkdir -p ~/covevoagent_heads
unzip "$DL/CoVEvoAgent_v1.1.0_heads.zip" -d ~/covevoagent_heads
export COVEVOAGENT_HEADS=~/covevoagent_heads

cp "$DL/CHECKSUMS.sha256" . && sha256sum -c CHECKSUMS.sha256
cd ~/covevoagent_heads && cp "$DL/CHECKSUMS.heads.sha256" . && sha256sum -c CHECKSUMS.heads.sha256
```

Head bundles are resolved first next to the adapter in `models/checkpoints/<model>/`, then in
`$COVEVOAGENT_HEADS`; the two heads are not interchangeable. Details: [`docs/MODELS.md`](docs/MODELS.md).

## Quick start

Check the install and configuration:

```python
from covevoagent import paths
from covevoagent.config_loader import load_config, find_legacy_paths

print(paths.describe_environment())
cfg = load_config("src/covevoagent/training/configs/covevo_primary.yaml")
print(find_legacy_paths(cfg))   # expected: []
```

Evaluate CoVEvo on the prepared test split:

```bash
python -m covevoagent.training.eval_covevo \
  --config src/covevoagent/training/configs/covevo_primary.yaml \
  --model_dir models/checkpoints/covevo_c1300 \
  --output_dir output/verify/covevo_c1300 \
  --splits test
```

## Minimal batch loop

After installing the weights, a user-supplied manifest can be scored and ranked without GISAID
ingest or the web application:

```bash
python -m covevoagent.surveillance.minimal_loop score \
  --manifest path/to/batch_manifest.tsv \
  --reference path/to/reference_spike.fasta \
  --outdir output/batch_demo

python -m covevoagent.surveillance.minimal_loop rank \
  --scores output/batch_demo/scores.tsv \
  --manifest path/to/batch_manifest.tsv \
  --outdir output/batch_demo
```

The manifest needs a `mutations` column; the reference may be a full Spike FASTA or a 223-aa RBD.
The score step uses the CoVEvo bundle and writes `scores.tsv`, `qc_report.json` and
`escape_channel.json`; the rank step writes `risk_rank.json` and `surveillance_report.md` for the
reporting layer. Ranks are batch-relative; frequency, VOC and calibration context are added by the reporting layer.

## Repository layout

```
CoVEvoAgent/
├── src/covevoagent/            models, training, evaluation, surveillance, reporting
│   └── training/configs/       20 released YAML configs
├── models/checkpoints/         released adapter and tokenizer directories
├── data/prepared/              DMS valid/test splits, GISAID-free
├── data/antibody/              PDB structures, Fv sequences, epitope distances
├── experiments/                C3 and C5 audit cards and reports
├── docs/                       INSTALL, USAGE, DATA, MODELS, THIRD_PARTY_NOTICES
├── tests/README.md             what can be tested here
└── output/                     run outputs; git-ignored, created on first run
```

`experiments/` contains the two 100-card audit sets with their prompts, decoding settings, reference labels, runners and an offline scorer.

## Documentation

| File | Contents |
|---|---|
| [`docs/INSTALL.md`](docs/INSTALL.md) | environment, package versions, troubleshooting |
| [`docs/USAGE.md`](docs/USAGE.md) | training, evaluation, reporting layer |
| [`docs/DATA.md`](docs/DATA.md) | data sources, GISAID export filter, split construction |
| [`docs/MODELS.md`](docs/MODELS.md) | released checkpoints, head bundles, checksums |
| [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) | third-party software, models and data terms |

## Authors

Xiaobin Xu, Yihao Wang, Yiyang Shen, Shounan Yang, Yichang Chen, Xue Zhang, Wenyi Zhao, Binbin Zhou,
Ji Cao, Yan Lou, Qiaojun He, Zhan Zhou.

Corresponding authors: Zhan Zhou (zhanzhou@zju.edu.cn); Qiaojun He (qiaojunhe@zju.edu.cn).

## Citation

If you use this software, please cite the paper:

> *CoVEvoAgent: linking a quantitative protein language model to traceable LLM reporting for SARS-CoV-2 genomic
> surveillance*, under review.

## Licence

Source code is Apache-2.0 ([`LICENSE`](LICENSE)); documentation is CC BY 4.0
([`LICENSE-DOCS`](docs/LICENSE-DOCS)). Attribution notices are in [`NOTICE`](NOTICE); third-party terms,
including the GISAID acknowledgement, are in
[`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).

GISAID sequences and sequence-derived tables are not redistributed here and remain governed by the
GISAID Database Access Agreement. ESM2-650M is not redistributed and remains MIT upstream. The DMS
splits in `data/prepared/` are derived from public Starr / Bloom-lab releases and are redistributed
with citation.

Repository URL: <https://github.com/zjupgx/CoVEvoAgent>
