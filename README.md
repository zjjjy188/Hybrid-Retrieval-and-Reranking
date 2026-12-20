# 面向编程问答的混合文本检索与重排序

项目只检索英文 scikit-learn 类文档。没有接入生成式回答服务。代码、问题及说明由生成式 AI 辅助完成。预设场景题不是用户日志。所有表格均有实际运行输出。

## 快速复查

解压后进入 project 文件夹，在此目录打开终端。建议使用 64 位 Python 3.12。安装依赖需要联网，安装后实验与演示可离线运行。请勿使用 python -OO，它会移除文档字符串。

Windows PowerShell（首次运行）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe audit.py
.\.venv\Scripts\python.exe demo.py
```

也可以在上述虚拟环境装好依赖后双击 demo.bat。浏览器未自动打开时访问 http://127.0.0.1:8793/ ，关闭服务用 Ctrl+C。示例问题可从 questions.txt 中复制竖线右侧文本。搜索只支持英文。初次加载会重新拟合索引及模型。

macOS 或 Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
python demo.py
```

## 从头复现

先备份 results 文件夹，重跑会覆盖对应文件。Windows 将下面的 python 替换为 .\.venv\Scripts\python.exe 。在虚拟环境里执行

```bash
python run.py > results/log.txt
python audit.py > results/audit.txt
python plots.py
```

run.py 从安装的文档重新提取索引，写出数据、验证、逐题排名、汇总、重采样与计时结果。audit.py 检查 2160 行逐题记录的分组及汇总一致性。plots.py 生成报告的 11 张图。demo.py 读取验证集选出的维数，用同一训练流程重新拟合。原始运行在 Linux x86_64、Python 3.12.16 上完成，耗时不可逐行复现，不同数值库也可能引起并列名次细微波动。

## 数据说明

- questions.txt 为 36 条预先构造的单目标英文问题。其目标为固定测试集合，其余类随机分配给训练和验证。训练端有三条查询因首行重复或正文重现而移除，相关文档仍在库内。
- results/corpus.csv 的 name、summary、text、split 分别是类名、首行、索引正文、划分。来源为 scikit-learn 1.8.0（https://scikit-learn.org/），保留原包 BSD 许可 COPYING-sklearn.txt。
- rankings.csv 按 group、method、target 定位一行。dev 为验证摘要，summary 为测试摘要，scenario 为场景题，typo 和 drop 为错拼及删词。rank 从 1 开始。first 到 fifth 是排名前五的类名。
- metrics.csv 中 hit1、hit5、mrr、ndcg5 为比例或均值，in20 是题数。单目标条件下 Recall@5 等于 Hit@5。
- TF、Char 为词及字符 TF-IDF，LSA 是截断 SVD，RRF 融合前四路。LR 和 GB 只调整前 20 名，采用 sklearn 原生逐点分类器。noRRF 删除融合分数，noChar 与 noLSA 在 noRRF 基础上再去掉对应分数。raw 与 stop 检查默认分词及停用词。
- dimensions.csv 为验证曲线，bootstrap.csv 为按目标配对的 MRR 差，subsets.csv 为 10 个训练子集，time.csv 是预热后的实测毫秒数。
- 结果限于固定库和有限构造问题，不能代表真实平台或中文检索。GitHub 未上传。

## 新增实验（第二阶段）

保留第一阶段的训练与展示代码。第二阶段从第一阶段训练查询中划出 48 个目标，重训时只使用其余 85 条训练摘要。extra.txt 中是新拟的英文需求，未使用真实用户数据。两阶段的分数不能合并。安装环境后，在项目目录中依次运行

```bash
python run.py
python audit.py
python plots.py
python extend.py
python verify2.py
python figures2.py
python compare.py
```

Windows 未激活虚拟环境时，将 python 换成 .\.venv\Scripts\python.exe。compare.py 单独运行也可直接使用随附的 dimensions.csv，访问 http://127.0.0.1:8794/ 。例如点 QuantileRegressor，比较 q=0、2 两列。原演示仍用 demo.py。两张流程图源文件为 flow.dot 和 route.dot，已提供 PNG，重新绘制可选装 Graphviz 和 Noto Sans CJK SC，运行 dot -Gdpi=220 -Tpng flow.dot -o results/flow.png，另一张同理。

- extend.py 先读取第一阶段验证出的 LSA 维数。验证集单因素分析固定 q=0。策略实验固定 K=20、c=60，四路各取前 q 篇，去重并按融合顺序填满。训练时使用相同规则重新选负例，目标未召回时保留全负组。第 21 位以后按未入选文档的 RRF 次序排列。五维分数特征可拼接四个单路倒数名次变为九维。
- split2.csv 记录新划分。dev2.csv 和 quota.txt 保存验证与所选配额。expansion.csv 和 detail2.csv 保存 24 组汇总及 960 条逐题结果。changed 表示与原 c=60 同容量候选对照时引入的文档数。singles.csv 为新题单路和融合基线的目标名次。paired2.csv 为配对区间。
- verify2.py 检查记录与汇总，运行训练及检索阶段的交叉实验（cross.csv）以及 20 组训练子抽样（stability2.csv）。check2.txt 为运行输出。第一阶段 time.csv 只代表原实验，复现时各次时间会变化。两组场景数据均由模型构造，未独立标注。项目代码和报告起草及实验执行使用了 ChatGPT（Codex）。
