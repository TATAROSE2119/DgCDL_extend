# SLSSA MATLAB 公式级复现

本目录依据 `SLSSA.pdf` 中的公式与 Algorithms 1–2 复现 SLSSA，用于将该方法加入当前数值、TE 与 FCC（催化裂化）三组对比实验。论文作者未公开源代码，因此这不是官方实现；所有无法由论文唯一确定的实现选择都在代码中显式记录。

## 已实现内容

- 式 (8)：SSA 均值/协方差非平稳性目标；
- 式 (9)–(12)：参数重要性及观测侧/反侧非对称重要性正则；
- 式 (18)–(23)：并行增广拉格朗日（PAL）和交替 BB 步长；
- 式 (27)：最终平稳子空间中的 Hotelling \(T^2\) 统计量；
- 99% KDE 控制限、FDR/FAR、监测曲线及 MAT/CSV 结果导出。

默认反侧初值采用关于当前最优点的镜像
`B_opposite = 2 * B_optimum - B_observed_start`，这是与论文图 2 和式 (11) 方向判别相一致的解释。论文正文另印为 `2 * B_observed_start - B_optimum`，其方向与“反侧”概念不一致；为便于严格核查印刷公式，设置 `options.opposite_initialization = 'paper_literal'` 即可切换到正文写法。协方差仅加入很小的数值正则项，不修改原始数据或故障数值。

## 运行方法

在 MATLAB 中执行：

```matlab
cd('D:\DgCDL_extend\SLSSA')

smoke_report = smoke_test_slssa();
number_results = run_slssa_number();
te_results = run_slssa_te();
fcc_results = run_slssa_fcc();
```

也可以一次运行全部实验：

```matlab
outputs = run_all_slssa();
```

建议先分别运行，确认每组数据的维度、收敛信息和控制限均合理，再运行全部实验。

## 数据协议

- 数值数据：`number_data` 的 5 个模式；每个模式用自身正常训练集的均值和标准差处理对应测试集，测试顺序为“正常 + 故障”。
- TE：M1–M3；每个模式取 2000 个 d00 正常样本训练，删除原始列 46、50 和 53:end；每个故障的每个模式使用“200 正常 + 最多 1000 个可用故障样本”。故障 06 的 M1/M2/M3 仅有 712/677/619 个样本，分别按实际长度计算 FDR。
- FCC：`DgCDL/cuihua` 的 F1–F3；故障区间保持为 M1 790–919、M2 925–941、M3 713–766。各模式仅用正常训练集拟合标准化参数，测试集不参与拟合。

KDE 优先调用 `ksdensity`。若 MATLAB 没有 Statistics and Machine Learning Toolbox，程序会报警提示并使用确定性的 99% 经验分位数，结果结构中的 `kde_details.method` 会记录实际方法。正式论文对比建议使用带 `ksdensity` 的 MATLAB 环境。

## 参数设置

默认参数见 `slssa_default_options.m`。论文通过 Johansen 检验确定平稳维度、通过验证数据选择正则化系数；当前复现将二者设为显式参数，避免利用故障测试标签选参。例如：

```matlab
options = struct();
options.stationary_dim = 3;
options.lambda = 0.1;
options.n_epochs = 25;
options.random_seed = 42;

number_results = run_slssa_number(options);
```

若需要公平调参，应只使用正常训练/验证数据，并将三个数据集采用的参数和搜索范围随论文结果一并保存。

## 输出位置

- `results/number/`：数值数据结果；
- `results/TE/`：21 个 TE 故障的结果和监测图；其中 `slssa_te_FDR_detail.csv` 和 `slssa_te_FAR_detail.csv` 与 DgCDL 明细表采用相同的 `Fault,Mode,SLSSA` 长表结构，`slssa_te_FDR_21x3.csv` 和 `slssa_te_FAR_21x3.csv` 为 21 个故障乘 3 个模式的宽表；
- `results/FCC/`：FCC 结果。

每个目录均包含 CSV 指标表、MAT 完整结果、PNG 和 FIG 监测图。MAT 结果同时保存最终投影矩阵、各模式投影历史、双侧重要性、优化器收敛信息、阈值及逐样本统计量，便于复核。
