# Smart Money AI Trader 盈利能力调研与后续计划

2026 年 12 月 16 日。配套阅读[本轮六套方案的实际结果](FOCUSNET_PROGRESS_20261216.md)。文中 §16.15 与 §16.16 指本地研究工作树计划的验收约定，已在本文列明。本次不修改主计划或冻结的训练协议。

## 成本和选样怎样改变结论

**最重要的发现是 B 组没有足够的毛收益。** 仅靠降低成交成本无法解释或消除当前亏损。A 组存在微弱优势，但多承担约 4.22 个基点的单边滑点就会归零。以下分析固定原交易数量与时点，只重算现金流。

|组别|零滑点|15 基点|30 基点|保本单边滑点|
|---|---:|---:|---:|---:|
|A|+2.0185|+0.4429|−1.1328|19.22 基点|
|B|−1.7949|−4.4882|−7.1815|无非负解|

单边手续费固定为 0.10%。买入和卖出成交额分别乘以 1+s 和 1−s，再按这两个金额收费。两档重算均与独立账本一致。设 B、S 为滑点前买入及卖出额，保本滑点为 (0.999S−1.001B) ÷ (0.999S+1.001B)。这是历史容忍度，未测得真实成交滑点。

### 连续剔除四周，B 组仍无一次盈利

对主样本覆盖的 62 个 UTC 自然周，含不交易周和首尾不足一周的日期，依次删除连续四周的入场，不补单。59 个窗口相互重叠，下面的次数不能解释为盈利概率。

|组别和成本|剩余净额为正|最差净额|最好净额|
|---|---:|---:|---:|
|A 常规|47 / 59|−2.0440|+2.3517|
|A 双滑点|6 / 59|−3.3160|+0.8481|
|B 常规|0 / 59|−6.2775|−0.3344|
|B 双滑点|0 / 59|−8.5931|−2.6973|

### 不能靠删除亏损币或抬高门槛补救

A、B 两组分别有 19/21、30/36 笔的预测风险余量不足 30 基点。这批交易在 A 赚 1.4733，在 B 亏 3.3530。直接增加 30 基点门槛会误伤 A。该分组是事后诊断，未重排持仓，也没有将其用作策略选择或调参依据。

## 回测可信度和成交条件

本轮研究只使用本机账本与公开资料。外部文献用于设计验证方法，不能替代本项目的盈利证据。

### 时间隔离比继续换币更重要

训练取 2020 年 10 月至 2024 年 4 月，选轮用 2025 年 1 至 3 月，校准用 4 至 9 月。各轮随后多次用相同的 14 个月和共同 BTC、ETH 背景。即使目标币不同，模型开发也可能间接利用了相同市场阶段。参见[Google 数据切分](https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets)和[回测过拟合研究](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)。

按[滚动预测起点](https://otexts.com/fpp3/tscv.html)划分整段日历。该实验在 t 时决策，t+1 分钟进场，t+721 分钟出场。训练标签的实际可用时刻必须严格早于验证决策。按决策时刻整体切分八行面板，再按时间剔除重叠标签。[TimeSeriesSplit 的 gap](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)按样本行计，不能把 12 小时直接写成 12 行。

保留失败试验和全部版本。参考[修正夏普比率研究](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)，若没有完整的试验依赖关系和收益样本，不给出显著性或成功概率。未来用[时间块重采样](https://arch.readthedocs.io/en/stable/bootstrap/timeseries-bootstraps.html)同步抽取两组和各方案的同一自然周，保留空仓周。样本太少时只能报告不确定。

### 归档完整不代表成交条件真实

[币安公开数据](https://github.com/binance/binance-public-data)说明 2025 年起现货时间戳使用微秒，归档可能修订。保存原始哈希，检查时间单位、缺档、重复与修订。[缺档反馈 #480](https://github.com/binance/binance-public-data/issues/480)是排查线索，不能推断本轮资料有缺失。按全期完整性选币可能排除退市标的，参考[Ammann 等的研究摘要](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4287573)。下一批按当时可见的上市和流动性条件建币池。

[币安费率说明](https://developers.binance.com/docs/binance-spot-api-docs/faqs/commission_faq)与[交易规则](https://github.com/binance/binance-spot-api-docs/blob/master/filters.md)表明费率优惠、数量步长和最小名义金额须分别核实。分钟收盘价只能作模拟标记。未来若获取有许可的历史深度，按[盘口序列规则](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md#how-to-manage-a-local-order-book-correctly)核查断档，再参考[NautilusTrader 撮合文档](https://nautilustrader.io/docs/latest/concepts/backtesting/fill-prices-and-matching/)处理延迟、深度消耗和部分成交。没有盘口时，只报告固定成本情景。

## 下一轮只验证一个改动

**候选 PayGate 已冻结，尚未训练。** 保留高分加权的网络、收益回归和风险条件，对方向判断错误增加一项与实际净损益规模相关的训练惩罚。它同时惩罚错过大涨与买入大跌，能否改善收益仍待复验。

### 训练目标与选择规则分开检查

新增项为 0.35 × 平均值〔|y| × softplus(−sign(y) × f ÷ 0.5)〕。y 是已扣成本且按原规则截断的真实净收益标签，f 为净收益预测，两者均以 250 基点为单位。只计算六个目标币。真实结果仅用于训练，不进入决策输入。参考[Scott 的成本敏感损失研究](https://web.eecs.umich.edu/~cscott/pubs/surrEDicml11.pdf)。这项损失不产生校准后的获胜概率。

[比特币滚动回测预印本](https://arxiv.org/abs/2606.00060)提示交易成本可改变结论，但其小时级 BTC 结果不能外推至小币种。原系统同时有收益准入和相对强弱排序。下一轮维持两个环节不变，并分别记录入选前预测、风险余量、实际选择和现金，否则无法区分预测变化和持仓互斥。

### 恢复时的执行顺序

|阶段|要交付的证据|不满足时|
|---|---|---|
|先锁复核|实现七套方案统一复算，冻结日历与费用。新方案换用旧预测时，须复现旧流水。|账本、时点或哈希不符即停。|
|再训练|初始权重和三个种子不变。先核对检查点，再训练并双份保存，封存权重后才读新目标价格。|训练失败只从一致检查点恢复。|
|盲评一次|A 为 RIF、POWR、UMA、WAXP、REQ、GAS。B 为 EDU、KNC、AGLD、CHR、MAV、BNT。|同日历只算换币检验。不得看分换币。|
|独立复核|逐分钟复算两档费用、单笔净额、回撤和删周。单列新增、漏做、共同成交，核对净差。|结果缺失或无成交不算通过。|

建议下一轮另行检查两组固定入场样本的偏差绝对值、正误差和绝对误差是否恶化，以及新增交易在常规与压力成本下能否均为正。它们是新增建议，不改动原冻结协议，也不替代原有门槛。

## 未来计划与放行条件

本地项目主计划 §16.15 要求成本后样本外收益与独立前向净收益均为正，回撤满足预算，并与现金、持有、纯规则和 AI 做同条件比较。当前六套模型不能替代这四类基准。以下各步须按证据推进。

### 第一步　保留原门槛，明确失败原因

现有协议要求两组主样本和月初补充在两档成本下盈利，扣除最佳周后仍为正，最大回撤不超过 2%。还要满足配对增益、覆盖和主样本至少 12 个交易周、每月不少于 30 笔且净额为正等条件。高分加权两组单月最高都只有 5 笔。B 组双滑点回撤 2.216%。不能为过关增加无优势交易。

### 第二步　把尾部风险和入场质量分开验证

先对同一候选集加入不交易、等预算持有、固定规则和简单线性预测基准。下一次独立实验才考虑预测收益中位数及下侧分位数，以[分位数损失](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html)和实际超跌比例分别评价。用[Xu 与 Xie 的序列预测区间](https://proceedings.mlr.press/v202/xu23r.html)或[自适应覆盖方法](https://arxiv.org/abs/2106.00170)做研究对照，按趋势和波动分组报告覆盖率。长期平均覆盖不能保证单笔安全。

若排名有效但幅度偏高，先用独立校准段校正幅度。若排序也无效，停止围绕同组币改阈值，另行登记成交主动性、流动性或宽基信号假设。若只有无成本情形盈利，先处理执行数据与换手。每次只变一个因素。

### 第三步　全新日期通过后才做前向模拟

先清点已用于决策的日期，锁定未用连续区间。若没有合格历史，等待新完整月份。区间不足记未验证。锁定趋势、震荡、高波动的事前定义，报告每类净额、回撤、覆盖、最差窗口及共同时间块的基准差。

建议前向首期连续 12 周，开始前再冻结资金、费率、回撤上限和中断处置。只观察冻结模型，训练版在隔离环境运行，不自动替换。模拟成交另核订单、费用、断线、超时和对账。未获单独授权，不启用实盘。

## 公开调研范围与项目交接

检索截至 2026 年 12 月 16 日。关键词包括加密货币回测、手续费、滑点、未来函数、区间重叠、尾部预测和交易成本。下列社区内容仅提供线索，不引用帖主收益作为证据。

|资料与渠道|可用线索或访问限制|在本项目中如何核实|
|---|---|---|
|[LINUX DO](https://linux.do/t/topic/2146442)、[V2EX](https://www.v2ex.com/t/1210791)|短时盈利与换行情失效、成交条件偏差。|按趋势分段。用固定机会和成本压力复算，保留失败区间。|
|[NodeSeek](https://www.nodeseek.com/post-966886-1)、[O 站](https://openorigin.link/)|前者只读到索引摘要。后者未检出可复核同类账本。|不采用帖内优惠费率，不使用无法核实的收益。|
|[Reddit](https://www.reddit.com/r/algotrading/comments/1vyeq3l/cost_model_in_backtesting_results/)、[掘金](https://juejin.cn/post/7699886793819324416)、[DEV](https://dev.to/benjamin_cup/your-trading-backtest-might-be-cheating-understanding-look-ahead-bias-4npc)|建议分别核查滑点、成交时间与未来信息。|逐笔扣成本，延迟一根分钟线入场，截断未来数据再比对信号。|
|[GitHub](https://github.com/freqtrade/freqtrade/blob/develop/docs/lookahead-analysis.md)、[Freqtrade](https://www.freqtrade.io/en/stable/lookahead-analysis/)|可比较截断或重跑前后的指标和信号。[回测默认成交假设](https://www.freqtrade.io/en/stable/backtesting/)有局限。|逐时点删去未来行和未成熟标签，改写未来价格后历史信号应不变。|
|Google 和公开网页|Google 搜索页需交互，未取得有效结果。已用公开索引及 Google 官方教材补查。|论文、官方代码、原始档案优先。未登录私有社区，未购买数据。|

### 本机保存状态

高分加权三份权重已保存。120 次设备检查均回退到 CPU，训练期间采样为 84 至 88°C。晚间另查到软件温控降频，参见[NVIDIA 说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。下次须在显卡有余量时才用 CUDA，记录每个更新块的设备和速度。不同设备即使种子相同也需再核结果，参见[PyTorch 复现说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)。

新训练按当时实际可用空间选择最大的可写非系统盘。GitHub 同步范围为两份报告、模拟汇总和复算脚本，不含模型权重、逐笔流水或本地实验代码。下一轮已保存训练配置，评估程序、权重和新收益均未验收。

### 怎样复核汇总数字

在仓库根目录执行 python -B docs/research/20261216/verify_focusnet.py。脚本仅读取公开汇总，可复算两档成本、剔除最佳周和连续四周、保本滑点。分钟级回撤和模型推理仍需本地原始历史与权重。

## 汇总复算与可用性

- 使用[复算脚本](research/20261216/verify_focusnet.py)和[模拟汇总](research/20261216/focusnet_summary.json)核实成本与删周。四周压力按 2025-10-01 至 2026-11-30 所在周补齐所有空仓周的零值。依次从整期净额中减去相邻四周之和，共 59 次，记录最小值、最大值和正值次数。
- 本地核验依据为 `spot_choice_policy.py`、`spot_focusnet_model.py`、`spot_paygate_model.py` 和 `spot_stress_readout.py`。未发布这些实验脚本、原始交易流水和模型参数。对照实验与研究结果不可视为生产能力。
- 引用按公开可见性区分。论文和官方文档用于方法选择，社区经验只作线索。仅检索到摘要或标题的资料不用于证明工具费率、模型盈利或平台权限。公开归档用于本机研究，本次不再分发归档或第三方代码。
