# QEvasion 复现与目标域标注效率实验

**作者：李浩林（学号 2025152028）**  
深圳大学计算机与软件学院 · 计算机科学与技术（卓越班）

这是我在自然语言处理课程中完成的个人研究项目。我围绕 QEvasion 的回答清晰度三分类任务，复现了传统词面基线、冻结句向量基线及类别先验校准，随后把源域模型迁移到 QNLI 二分类，并进一步考察：**目标域有多少人工标注，才足够让分类器恢复判别能力？**

项目不修改 QEvasion 原始标注，所有指标均来自实际训练和验证输出，随机种子与数据划分固定。

## 我完成的工作

1. **数据与标签审计**：核对训练集 3,448 条、测试集 308 条，检查缺失、重复、类别不均衡与同源采访分组；在训练集内按 URL 分组做 5 折 OOF 选参。
2. **QEvasion 同分布基线**：实现 TF-IDF + 加权逻辑回归、冻结 `all-MiniLM-L6-v2` 交互特征 + 逻辑回归，以及仅用 OOF 概率选择的类别先验校准。
3. **跨场景迁移**：统一字段与标签适配器，将 QEvasion 三分类迁移至 GLUE QNLI 二分类；比较直接复用与在目标域重新拟合。
4. **数据效率扩展**：在 QNLI 官方训练集上按类别分层抽取 1%、3%、10%、30%、100% 的标注样本，用 3 个独立抽样种子从零重训 TF-IDF + LR，在固定验证集上比较 Accuracy、Macro-F1 与 ROC-AUC。

## 主要结果

| 实验 | 模型 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| QEvasion 测试集 | 多数类（全判 Ambivalent） | 0.6688 | 0.2672 |
| QEvasion 测试集 | TF-IDF + LR | 0.5292 | 0.4403 |
| QEvasion 测试集 | 冻结 MiniLM 交互特征 + LR | 0.5260 | 0.4303 |
| QEvasion 测试集 | OOF 类别先验校准 | 0.6104 | 0.4463 |
| QNLI 验证集 | QEvasion TF-IDF 直接迁移 | 0.4950 | 0.4421 |
| QNLI 验证集 | 冻结特征 LR 直接迁移 | 0.3736 | 0.3714 |
| QNLI 验证集 | QNLI 目标域重训 TF-IDF + LR | 0.6092 | 0.6085 |

数据效率曲线（Macro-F1，3 个抽样种子均值 ± 标准差）：

| 目标域标注比例 | 标注数 | Macro-F1 |
|---:|---:|---:|
| 1% | 1,047 | 0.5414 ± 0.0057 |
| 3% | 3,142 | 0.5410 ± 0.0071 |
| 10% | 10,474 | 0.5756 ± 0.0107 |
| 30% | 31,423 | 0.5822 ± 0.0105 |
| 100% | 104,743 | 0.6085（全量固定训练集） |

我的解释：同分布上，TF-IDF 是很有竞争力的强基线，冻结句向量提供了不同的错误结构但未在宏平均上胜出；跨域直接迁移会因类别语义与词分布错配而失效，目标域监督训练能恢复大部分判别力；标注效率呈边际收益递减，1% 标注已高于零样本迁移，10% 达到全量性能的 94.6%，但最后几个点仍需要更多标注。

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── src/
│   └── data_efficiency.py          # 新增的数据效率实验（分层抽样、重训、评测）
├── QEvasion_Lab/
│   ├── configs/experiment.yaml     # 数据快照、随机种子、超参数
│   ├── src/                        # 数据审计、基线、校准、迁移及评测源码
│   └── data/qnli/                  # QNLI 训练/验证快照
├── data/
│   ├── train.parquet               # QEvasion 官方训练集
│   └── test.parquet                # QEvasion 官方测试集
├── results/
│   ├── verified_single/            # 原任务、迁移、校准的指标、OOF、逐样本预测与分析
│   ├── data_efficiency/            # 15 次拟合的 runs/summary/预测台账
│   └── transfer_check/             # 一次独立迁移校验的中间指标
└── figures/                        # 结果图（可直接打开）
```

## 环境与数据

- 环境：Windows 11，Python 3.12.14，CPU（8 个逻辑核）；核心依赖见 `requirements.txt`。
- 数据：QEvasion 公开快照 `ailsntua/QEvasion`，revision `3afc18f0b582b3cfdb927822cff57ddce6e871f9e`；QNLI 来自 GLUE 的 `nyu-mll/glue` qnli 配置。数据快照随仓库放在 `data/` 与 `QEvasion_Lab/data/qnli/`。
- 冻结编码器：`sentence-transformers/all-MiniLM-L6-v2`，revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`。由于权重文件较大未纳入仓库；若需重跑冻结特征实验，请在仓库根目录准备 `models/all-MiniLM-L6-v2/`（可用 Hugging Face 同名模型下载）。仅运行数据效率实验不需要该编码器。

## 复现方式

```bash
pip install -r requirements.txt
python src/data_efficiency.py
```

该命令会重跑 5 个标注比例 × 3 个抽样种子，共 15 次拟合，更新 `results/data_efficiency/` 下的 `runs.csv`、`summary.csv`、`data_efficiency.json` 与预测文件；评测使用 QNLI 官方 validation，不参与抽样或训练。

原任务与迁移全流程（需先准备上面的 MiniLM 目录）：

```bash
python QEvasion_Lab/src/run_all.py
```

脚本使用固定种子 42，并分别记录运行时间、验证指标和预测。单次 QNLI 直接迁移校验日志保存在 `results/transfer_check/`，核心数据效率表与逐次结果在 `results/data_efficiency/`，逐样本错误可从 `results/verified_single/errors_pretrained_improved.csv` 与预测 CSV 回查。

## 结果口径与局限

- 主指标为 Macro-F1；Accuracy 会受到 66.9% Ambivalent 多数类的明显抬高，不能单独使用。
- QEvasion 官方测试集只有 308 条，Clear Non-Reply 仅 23 条；单个样本会改变约 4.35 个百分点的类别召回，因此本仓库结果为固定划分上的点估计，不是多随机种子置信区间。
- 官方 train/test 存在同源采访 URL 重叠；数据审计时已记录，QEvasion 的 OOF 选参按 URL 分组，测试集只用于最终评估。
- 冻结 MiniLM 作了 128 token 截断，且未进行端到端微调；数据效率只考察线性 TF-IDF 与全监督训练，不包含半监督、主动学习或大模型提示。

## 参考

Thomas K, Filandrianos G, Lymperaiou M, Zerva C, Stamou G. *“I Never Said That”: A Dataset, Taxonomy and Baselines on Response Clarity Classification.* Findings of EMNLP 2024.
