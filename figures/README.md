# PML-DIC 论文插图复现

在本目录运行以下命令。安装依赖后，绘图完全离线，不需要训练集、模型、GPU、LaTeX 或原论文 PDF。

```bash
python -m pip install -r requirements.txt
python reproduce.py --out ./output --check
```

实测环境为 64 位 CPython 3.13.9。依赖版本见 [requirements.txt](requirements.txt)。输入相对脚本所在位置读取，输出目录相对下命令的位置解析。可指定一个新目录。重复使用同一目录会更新同名输出。所有作图数据、校验报告和临时字体缓存都写入指定位置，结束时清理临时缓存。

默认字体为 Matplotlib 自带的 STIXGeneral。英文字母和数字的字形与论文的 Times New Roman 略有差别。已经装有论文原字体时，可使用以下命令复原原排版。仓库不附字体文件。

```bash
python reproduce.py --out ./output-original-font --font "Times New Roman" --check
```

每幅图输出一个 PDF 和一个 432 dpi PNG。PDF 中的文字和线条保留为可缩放对象。图 1 中的两张照片保留原比例。

|图号和内容|脚本|输入|同名 PDF 和 PNG|
|---|---|---|---|
|图 1，两幅照片共享候选标签|[example.py](example.py)|[示例标签](data/example.json) 与 assets 的两张原始照片|ambiguity|
|图 2，五项指标的平均排名和临界差|[summarize.py](summarize.py)、[nemenyi.py](nemenyi.py)|[每折成绩](data/scores_by_fold.csv)|Nemenyi|
|图 3，两个噪声档位下的三个参数|[summarize.py](summarize.py)、[parameters.py](parameters.py)|[内层验证得分](data/search.npz) 和 [参数网格](data/grid.json)|parameters|

## 图 1 的标签与照片

这是任务示例。候选标签是 sea、sunset、trees、mountain。左图的相关标签为海和日落，右图还包含树。两图的干扰标签都由共同候选集减去各自的相关标签得到。示例不参与图 2、图 3 的计算。

编辑 `data/example.json` 可以改变共同候选、相关标签和两幅照片的小标题。箭头、标题和文本位置在 `example.py` 中按 PDF 点设置，原点在左上角。画布 250 × 152 点，每张照片的放置框宽 122 点，左右起点为 0、128，上下界为 39.5、116.5。照片以外的内容由程序绘制。

两张摄影作品在各自的 Wikimedia Commons 文件页均标注 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.zh-hans)。许可依据是下列具体文件的发布记录。原始照片来自摄影师公开的作品，随附的 JPEG 去除了相机序列号等元数据，未重新压缩照片，解码后的 RGB 像素与原件一致。

|文件|作品与摄影师|发布记录与原图入口|
|---|---|---|
|assets/sea.jpg，4107 × 3286|Sunset View on Sea，Rifqi Ramadhan|[Commons 文件及许可](https://commons.wikimedia.org/wiki/File:Sunset_View_on_Sea.jpg) · [Pexels 884549](https://www.pexels.com/photo/sunset-view-on-sea-884549/)|
|assets/palms.jpg，6000 × 3803|Palm trees and the ocean，Ethan Robertson|[Commons 文件及许可](https://commons.wikimedia.org/wiki/File:Palm_trees_and_the_ocean_%28Unsplash%29.jpg) · [Unsplash CcETP4gFBTU](https://unsplash.com/photos/CcETP4gFBTU)|

如需从公开来源核对，可从两个 Commons 文件页选择 Original file，下载原尺寸 JPEG。原始文件的 SHA-256 如下。带原始元数据的文件与目录中的无元数据副本有不同的文件摘要。

```text
7fad0a9d8dcf739e5a00be2ed265c751ca9a3eb0d8f0023ab361f4cebbcd0cc7  Sunset View on Sea.jpg
890d3dff83cbf078f6e4dfc8560a21e84cfe185668969031c45062f11dbbc5c7  Palm trees and the ocean (Unsplash).jpg
```

## 图 2 从逐折成绩到黑色横线

`data/scores_by_fold.csv` 保留测量时的十进制精度。七种对照方法取自基准库 Folds.csv，PML-DIC 取自五个外折 metrics 文件中的 full 记录。每行有一个方法在一个设置的一个测试折上的五个指标。共 29 × 8 × 5 = 1,160 行。没有把不同折视为独立数据集。

|列名|含义|
|---|---|
|setting、dataset、group|设置名称、基础数据集或任务名、噪声比例或 native|
|fold、method|外折编号 1 到 5、方法简称|
|AP、AUC|平均精度、按标签宏平均的 ROC 曲线下面积，越大越好|
|RL、OE、Cov|排序损失、首位错误率、归一化覆盖率，越小越好|

六个合成基础集为 Birds、Yeast、Corel5k、Bibtex、Corel16k001、Delicious，各有 50%、100%、150%、200% 四档。真实任务有 YeastBP、YeastCC、YeastMF、Music Emotion 和 Music Style。图 2 使用全部 29 个设置，主表仅列两个合成档位和五项真实任务。

图 2 只比较原定的八种方法。第 4.2 节的固定配置、表 2(c) 的零步、等长度和翻倍对照以及候选内评分均不进入排名。第 4.3 节按 11 个任务和 8 个来源重新汇总的结果用于说明相关性，原图仍按 29 个设置计算。

原始折成绩以比例为单位。程序乘 100 后在设置和方法内求五折均值，用未舍入的均值为每个设置的八种方法排名。并列取平均名次。每种方法在 29 个设置上的算术平均名次决定横坐标。标签旁的两位小数只在显示时舍入。

每项指标单独做 Friedman 检验。Nemenyi 的名义临界差按下式计算。这里 q 取数值库给出的学生化极差分位数，已在根号分母中合并相应的换算因子。

```text
k = 8
N = 29
q = scipy.stats.studentized_range.ppf(0.95, k, infinity)
CD = q × sqrt(k × (k + 1) / (12 × N)) ≈ 1.94966566644
```

黑线连接平均名次跨度不超过 CD 的极大连续组，允许组间重叠。每幅子图均检查全部 28 对方法的连线关系。不同档位共用样本，名义检验不能当成 29 个相互独立的数据集上的检验。五幅子图依次是 AP、RL、OE、Cov、AUC。横轴位置、行距、方法颜色、连线粗细和文字边界检查在 `nemenyi.py` 中。

|中间输出|内容|
|---|---|
|rank_inputs.csv|232 行设置与方法的五折均值，按百分制保存|
|setting_ranks.csv|1,160 行，按设置、指标、方法给出成绩和名次|
|stats.csv|40 行。rank 为平均名次，stat、p 为 Friedman 统计量和名义 p 值，cd 为临界差，diff 为本行名次减去 PML-DIC 名次，significant 表示总体检验通过且两者名次差超过 CD|
|cd_bars.csv|22 条黑色横线的所属指标、两端名次和覆盖方法|

## 图 3 从内层验证到 126 个曲线点

`data/search.npz` 来自三种数据集、两档噪声、五个外折对应的 30 份参数搜索记录。以 `numpy.load("data/search.npz", allow_pickle=False)` 读取。保留原始双精度验证值。这里的分数是论文式 (17) 的候选标签验证效用，不能解释为测试 AP。

|数组|形状及含义|
|---|---|
|groups、datasets|轴顺序为 100、200 和 bibtex、rcv1subset1_top944、enron。图例把第二个数据集简记为 RCV1|
|outer_fold、inner_fold|外折编号及每个外折下四个验证块的原始折号。外层测试折不参加该折的选择|
|kernel|2 × 3 × 5 × 4 × 8 × 8。噪声、数据集、外折、内层验证块、核配置、惩罚规则。共 7,680 个验证值|
|completed|2 × 3 × 5 × 4 × 9。前四个轴相同，末轴是完整模型的九个指数。共 1,080 个验证值|
|selected、nval|每外折保存的三个选择下标与参与验证的行数。程序重算下标后核对，索引从零开始|

`data/grid.json` 保留训练时的存储顺序。GATE 的 G 表示按训练极值缩放，N 还要平移到非负范围并按行归一化。第二项是带宽平方的倍数。RIDGE 的 null 代表依赖训练统计量的惩罚规则，其余是七个固定惩罚值。EXP 是指数候选。排序画图时才把横坐标从小到大排列。

在同一外折内将四个内层得分相加。记初始回归的 8 × 8 得分矩阵为 A，完整模型的九个指数得分为 B。A 的最大值确定核配置和惩罚规则，B 是在这对配置下取得的。相同最高分按原网格顺序取首项。

|列|点的计算|横坐标|
|---|---|---|
|左，带宽|每个 G 核在所有惩罚下的最高分除以整个 A 的最大值。分母包括 N 核|带宽平方倍数取以 2 为底的对数，即 −4、−2、0、2、4|
|中，惩罚|每个固定惩罚在所有核下的最高分除以整个 A 的最大值。分母包括自适应惩罚|固定惩罚取以 2 为底的对数，−6 到 6，间隔 2|
|右，指数|每个指数对应的 B 值除以 B 的最大值|−1 到 1，间隔 0.25|

左列的 j 等于平方带宽倍数的以二为底的对数。中列画 log₂ λ，右列画 η。图 3 只取式 (18)、式 (19) 两阶段选择的验证记录。每个外折单独归一化，再对五个外折求均值并乘 100。图中每行对应一个噪声档位，每个面板有三个数据集。总计 2 × 3 × (5 + 7 + 9) = 126 个点。图例、线型、颜色、轴范围和刻度可在 `parameters.py` 中修改。中间面板的刻度位置并不代表全部试验点。

|中间输出|内容|
|---|---|
|search_totals.csv|2,190 行，逐外折记录每个候选配置在四个验证块上的得分之和|
|selected.csv|30 行，逐外折选出的核、惩罚和指数，以及验证样本数|
|profiles_by_fold.csv|630 行，逐折列出分子、分母、网格索引、横坐标和百分制纵坐标|
|profiles.csv|126 行，group、dataset、parameter 标识曲线，x、y 是实际绘图坐标|

## 数值校验与使用范围

`--check` 在作图完成后才读取 `data/reference/` 中的三张原始汇总表。它逐项核对五折均值、平均名次、检验统计量和曲线点，失败时以非零状态退出。输出的 `report.json` 记录各列最大绝对差、所用字体和图像尺寸。不加 `--check` 时可以移走整个 reference 目录，绘图结果不变。

本目录从折级成绩和内层验证记录重建论文图形，不包含训练集、样本标签、逐样本预测、论文原图 PDF 或第三方程序二进制。CC0 说明仅适用于两张摄影作品。代码与实验汇总数据遵循所属仓库的授权条款，各依赖遵循其各自许可。
