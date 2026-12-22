# P2M 开源复现工程

本仓库实现 **P2M: Persona-like Prior Modulation for Multimodal Emotion
Recognition in Conversation**，基于 PyTorch Lightning 实现，支持 MELD 和 IEMOCAP两类数据集。

仓库包含可公开的代码、配置、测试和说明，不包含数据集、预训练模型等可公开获取的文件。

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
data/iemocap/IEMOCAP_features_raw.pkl  # 数据集 pkl 格式文件
models/roberta-base/               # roberta-base 模型位置
models/hubert-base-ls960/          # hubert-base-ls960 模型位置
models/resnet18/resnet18.pth       # resnet 模型参数文件
models/bertweet/                   # 高级 MELD 变体可选
```

完整的数据准备方式见 [docs/DATA.md](docs/DATA.md)。如果实际路径不同，请修改
`configs/meld.yaml` 和 `configs/iemocap.yaml`。
