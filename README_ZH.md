# P2M 开源复现工程

本仓库实现 **P2M: Persona-like Prior Modulation for Multimodal Emotion
Recognition in Conversation**，采用 PyTorch Lightning，支持 MELD 和 IEMOCAP。

仓库只包含可公开的代码、配置、测试和说明，不包含数据集、预训练模型、特征
缓存、checkpoint、W&B 日志、论文审稿材料或专家问卷原始作答。

## 快速安装

```bash
conda env create -f environment.yml
conda activate p2m
pip install -e .
```

## 目录准备

```text
data/MELD/                         # MELD 原始视频和 CSV
data/meld/{train,valid,test}.json  # 项目使用的 MELD 元数据
data/iemocap/IEMOCAP_features_raw.pkl
models/roberta-base/
models/hubert-base-ls960/
models/resnet18/resnet18.pth
models/bertweet/                   # 高级 MELD 变体可选
```

完整的数据准备方式见 [docs/DATA.md](docs/DATA.md)。如果实际路径不同，请修改
`configs/meld.yaml` 和 `configs/iemocap.yaml`。

## 常用命令

```bash
python -m p2m.tools.prepare_meld_metadata \
  --raw-root data/MELD --output-root data/meld
python -m p2m.data.audit --dataset meld --config configs/meld.yaml
python -m p2m.data.audit --dataset iemocap --config configs/iemocap.yaml
python -m p2m.features.extract_meld --config configs/meld.yaml
python -m p2m.features.validate_cache --config configs/meld.yaml

python train.py --config configs/meld.yaml --variant enhanced --seed 42 --no-wandb
python train.py --config configs/iemocap.yaml --variant full --seed 42 --no-wandb

pytest -q
```

四种训练变体分别为：核心人格模型 `full`、去人格基线 `no_persona`、保留人格
路径的上下文增强版本 `enhanced`，以及监督式 PLM 微调版本 `advanced`。
`advanced` 不使用 LLM。

更多训练细节见 [docs/REPRODUCTION.md](docs/REPRODUCTION.md)，配置说明见
[docs/CONFIGURATION.md](docs/CONFIGURATION.md)。代码使用 [MIT License](LICENSE)。
