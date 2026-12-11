# CoVEvoAgent

**面向 SARS-CoV-2 基因组监测的序列驱动功能评估与可追溯报告框架。**

CoVEvoAgent 将两阶段训练的纯序列模型 CoVEvo 与外部的血清学、演化背景结合起来，并提供可追溯的报告层。CoVEvo 仅根据序列预测 Spike 突变的功能效应；报告层确保监测简报中的每个数字都能追溯到来源。

## 概览

CoVEvo 使用 ESM2-650M，经过 LoRA 领域适配（DAPT），并在深度突变扫描（DMS）标签上进行监督微调。主模型是 **CoVEvo**（`covevo_c1300`；三个标签衍生位点特征置零；验证步数 1300）。输出包括：

- 逐突变功能效应分数
- 抗体特异性逃逸分数
- 一个序列批次的综合风险排序
- 带来源链接的报告

## 安装

需要 Python 3.10，训练和打分需要一块 CUDA GPU。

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

下载 ESM2 backbone（2.6 GB，不随本仓库分发）：

```bash
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"
```

精确的依赖版本和故障排查见：[`docs/INSTALL.md`](docs/INSTALL.md)。

## 数据与模型

有 11 个文件不在本仓库中：DAPT adapter、CoVEvo adapter 及其配置、CoVEvo-escape adapter、两个 head bundle，以及 5 个 train split。它们统一放在一个 **Zenodo** deposit 中；`MANIFEST.tsv` 列出了每个文件的路径、大小和 SHA-256。

**Zenodo concept DOI：[10.5281/zenodo.22893829](https://doi.org/10.5281/zenodo.22893829)。**

把 files archive 解压到仓库根目录，把 heads archive 解压到一个目录，并导出为 `COVEVOAGENT_HEADS`：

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

Head bundle 的查找顺序是：先找 `models/checkpoints/<model>/` 下 adapter 旁边的目录，再找 `$COVEVOAGENT_HEADS`；两个 head 不能互换。详见：[`docs/MODELS.md`](docs/MODELS.md)。

## 快速开始

检查安装和配置：

```python
from covevoagent import paths
from covevoagent.config_loader import load_config, find_legacy_paths

print(paths.describe_environment())
cfg = load_config("src/covevoagent/training/configs/covevo_primary.yaml")
print(find_legacy_paths(cfg))   # 预期输出：[]
```

在准备好的 test split 上评估 CoVEvo：

```bash
python -m covevoagent.training.eval_covevo \
  --config src/covevoagent/training/configs/covevo_primary.yaml \
  --model_dir models/checkpoints/covevo_c1300 \
  --output_dir output/verify/covevo_c1300 \
  --splits test
```

## 最小批处理 loop

安装权重后，用户自备的 manifest 可以直接打分和排序，不需要 GISAID ingest 或 web 应用：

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

manifest 需要 `mutations` 列；reference 可以是全长 Spike FASTA 或 223 aa 的 RBD。
score 使用 CoVEvo bundle，输出 `scores.tsv`、`qc_report.json`、`escape_channel.json`；rank 输出 `risk_rank.json` 和 `surveillance_report.md`，供 reporting layer 使用。
这里的排序是**批内相对排序**，不包含频率、VOC 或校准上下文。

## 仓库结构

```text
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

## 文档

| 文件 | 内容 |
|---|---|
| [`docs/INSTALL.md`](docs/INSTALL.md) | 环境、依赖版本、故障排查 |
| [`docs/USAGE.md`](docs/USAGE.md) | 训练、评估、报告层 |
| [`docs/DATA.md`](docs/DATA.md) | 数据来源、GISAID 导出筛选、split 构建 |
| [`docs/MODELS.md`](docs/MODELS.md) | 已发布 checkpoint、head bundle、校验和 |
| [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) | 第三方软件、模型和数据条款 |

## 作者

Xiaobin Xu、Yihao Wang、Yiyang Shen、Shounan Yang、Yichang Chen、Xue Zhang、Wenyi Zhao、Binbin Zhou、
Ji Cao、Yan Lou、Qiaojun He、Zhan Zhou。

通讯作者：Zhan Zhou（zhanzhou@zju.edu.cn）；Qiaojun He（qiaojunhe@zju.edu.cn）。

## 引用

如果使用本软件，请引用论文：

> *CoVEvoAgent: linking a quantitative protein language model to traceable LLM reporting for SARS-CoV-2 genomic
> surveillance*, under review.

## 许可证

源代码采用 Apache-2.0（[`LICENSE`](LICENSE)）；文档采用 CC BY 4.0（[`LICENSE-DOCS`](LICENSE-DOCS)）。署名声明见 [`NOTICE`](NOTICE)；第三方条款（包括 GISAID 致谢）见 [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md)。

本仓库不再分发 GISAID 序列及其衍生表，它们仍受 GISAID Database Access Agreement 约束。ESM2-650M 不再分发，仍遵循上游 MIT 许可。`data/prepared/` 中的 DMS split 来自 Starr / Bloom-lab 的公开数据，并在引用后分发。

仓库地址：<https://github.com/zjupgx/CoVEvoAgent>
