# Polymarket BTC 5 分钟盘口回放调研

核验日期为 2026-12-09，行情、档案分区和回放时间统一使用 UTC。本轮以 SMAT 已验收的
44 个 BTC 市场、26,068 条盘口记录和三组离线现金账本为基线。

## 核心结论

- 能证明工程逻辑的是原始盘口到成交、费用、结算的逐笔对账。此前三组场景的净额均为负，
  且费率系数 0.05 只是情景参数。2026-08-23 的逐市场、逐笔历史费率及舍入仍缺成交证据。
- 可做多日验证的公开档案存在，但不同来源对双 Token、完整卖盘、采集时间和结果标签的支持不一。
  当前只有一个 UTC 日期的双 Token 完整盘口已在本地复核。
- 本轮离线改进选定 **FAK 与单腿 FOK 对照**。它直接检验现有的部分成交与单腿敞口对成交政策的
  敏感性。保持同一决策点、限价、数量、历史文件和费用假设。FOK 只约束一笔模拟委托，
  两个 Token 的委托仍分别成交或拒绝。

## 官方规则与证据

| 项目 | 核实的规则 | 对 SMAT 的影响 |
|---|---|---|
| 盘口与时间 | 官方公开市场数据以 condition、结果 asset ID 标识，逐档保留 bid/ask、数量及平台时间。订单簿更新、成交和市场结算是独立事件。 | 将平台事件时间与采集到达时间分开保存。有双时钟时用采集时间检查信号可见性。仅有 `captured_at` 时，回放只能说明该档案的可见性，不能推断撮合端盘口。 [官方市场数据](https://docs.polymarket.com/market-data/realtime-data) |
| FAK 与 FOK | FAK 立即成交可用数量并取消剩余。FOK 要求单笔立即全部成交，否则没有成交。官方市价 BUY 的数量参数为计价货币金额。 | 现有原型按目标份额和限价表达实验需求，可模拟这两种单腿行为。它不足以证明 SDK 的原生数量转换或实际逐笔扣费。 [官方订单类型](https://docs.polymarket.com/trading/place-orders#market-order-types) |
| 结算规则 | 2026-08-07 起，加密涨跌采用 Chainlink TWAP，5 分钟初始窗口为 30 秒。08-14 00:00 UTC 起改成 60 秒 TWAP。胜方份额按面值兑付，市场期限和最终结算是两个时间点。 | 不用 Binance K 线代替合约的结算标签。08-23 测试属于 60 秒窗口，3–5 月数据仍须逐市场核对旧规则。只有市场结束时间时，继续按独立市场给历史胜方记模型面值，不假设资金已可复投。 [官方变更日志](https://docs.polymarket.com/changelog/predictions) · [官方结算机制](https://docs.polymarket.com/concepts/resolution) |
| 延迟 | 官方记载 2026-08-17 11:00 UTC 起，加密市场的 taker 延迟由 250ms 降至 50ms。 | 50ms 是特定时间的场所参数，采集、决策和下游处理仍有各自延迟。现有 0ms、1500ms 属于模型场景，1Hz 快照不足以测量亚秒成交分布。 [官方变更日志](https://docs.polymarket.com/changelog/predictions) |
| 费用与版本 | CLOB V2 于 2026-04-28 上线，由撮合时应用市场级费用，公开参数区分 `fd.r/e/to`、`mbf/tbf` 和两个 Token。CLOB V2 与 12-01 启动的 Polymarket Protocol V2 是不同的迁移。11-20 23:59 UTC 的公告还变更了国际站分类费率。 | 当前 BTC 5m/15m 文档的 0.05 系数和 5 位费用精度无法直接追溯到 08-23。CLOB 当下的查询结果、`fee_rate_bps` 和历史最终成交费用应分别保存。当前模型保留显式 0.05 情景，不用 US 站费率填补。 [CLOB 迁移和公式](https://docs.polymarket.com/v2-migration) · [参数 schema](https://docs.polymarket.com/api-reference/markets/get-clob-market-info.md) · [官方变更日志](https://docs.polymarket.com/changelog/predictions) · [现行费用](https://docs.polymarket.com/trading/fees) |

### 对已结束样本的官方元数据抽查

从本地 44 个市场按时间固定取首个、中位和末个，于 2026-12-09 约 04:43 UTC 在 Gamma
分别查询其已结束记录。三条均返回 HTTP 200，双 Token 和胜方标签全部匹配，结算源均指向 60 秒
Chainlink TWAP。返回的 `closedTime` 分别晚于 `endDate` 52、85、87 秒，仍缺实际的资金兑付时刻。
三个市场当前返回的 `feeSchedule` 均为 `rate=0.01, exponent=1, takerOnly=true`，
而 `takerBaseFee` 为 1000。当前分类文档列 BTC 5m 为 0.05，与这三个已关闭市场的字段不同。
缺少同期参数生效历史与逐笔收据，因此不能以 0.01 或 0.05 认证真实历史扣费。
本轮用 0.05 复验原账本，另用 0.01 做参数敏感性对照。
[首个历史市场](https://gamma-api.polymarket.com/markets/slug/btc-updown-5m-1787475900) ·
[中位市场](https://gamma-api.polymarket.com/markets/slug/btc-updown-5m-1787482500) ·
[末个市场](https://gamma-api.polymarket.com/markets/slug/btc-updown-5m-1787488800) ·
[本地核验记录](../artifacts/dec09-polymarket-calibration/deep-research-market-probe.json)

## 数据源交叉比较

| 来源、日期与许可 | 两个 Token 与深度 | 时间、结算证据及用途 |
|---|---|---|
| PolyOrderbooks，2026-08-23，CC BY 4.0。本地 Parquet 固定发布提交 `2e74c05ab8c0f5cc5379ca934c2abef857ef2a62`。 | 八种币共 352 市场。BTC 文件本地确认 44 市场、两个独立 Token、完整档位。BTC 有 1,441 条交叉或锁定记录、2,657 条空卖盘记录。 | 约每秒一个快照，含 `captured_at` 和胜方标签，缺事件级时钟和真实撮合。数据卡概述范围为开盘至结算，本地逐行核验显示 43 个 BTC 市场还有开盘前记录。覆盖仅一日，保留作撮合回归。 [数据卡](https://huggingface.co/datasets/polyorderbooks/polymarket-crypto-5min-l2) · [本地覆盖](../artifacts/dec09-polymarket-calibration/l2-coverage.json) |
| MarketLens GitHub 公开样本，CC BY 4.0，BTC 日期 2026-06-15。GitHub 的 408 个市场合计 5m、15m 和 1h。 | 单独的 5m 数据卡标 288 个市场。包含完整快照、档位变动和成交，但将 NO 簿按 `1 − price` 与反侧折叠进 YES 簿。 | 有平台及接收时间、胜方和重置标记。数据卡披露 3,889 个快照中 1,351 个带 reseed，并披露漏掉移除事件导致重建与下一快照不符的样本。可复核时间和单簿重建，两个原生买入腿不能从合并簿独立复现。 [GitHub 发布页](https://github.com/marketlenstrade/polymarket-historical-data) · [5m 字段和重建说明](https://huggingface.co/datasets/marketlens/polymarket-btc-5m-l2-depth) |
| Kacho，2026-06-16 发布，覆盖 2026 年 3–5 月，CC0，七种币。 | 每秒记录 Up/Down 买卖一档和数量，未保存完整卖盘档位。 | 胜方从最终盘口推断，作者披露采集缺口。可做多日顶档压力测试，收益结算须另配官方结果，超过顶档的成交不可补造。 [数据集](https://huggingface.co/datasets/kachoio/polymarket-5-minute-crypto-up-down-markets) · [作者方法说明](https://kacho.io/polymarket-5min-crypto-dataset) |
| PMXT V2 镜像，2026-04-13T19 至 2026-08-09T23，CC BY 4.0。 | 按小时、condition 与 asset 保存全簿和增量，有对应 Token 标识。 | 含 `timestamp_received` 与平台 `timestamp`。小时文件存在只证明归档存在，需逐 Token 验证完整锚点、增量顺序和缺口。本镜像时间早于 08-23 样本。 [V2 字段与覆盖](https://archive.pendulumflow.com/formats/v2) · [许可](https://archive.pendulumflow.com/credits) |
| PendulumFlow 自采 V3，从 2026-08-18T06 起。自采数据 CC BY-NC 4.0。 | 公共文档披露全簿及增量，可按 Token 筛选。V3 与 V3.1 的分区和镜像表示不同。 | 符合 60 秒 TWAP 时期的多日候选。归档方提供分小时审计，尚未在本地验收指定日的双 Token、重建或官方结算。本轮只读文档，使用范围按许可另行核对。AG6 分区没有已核实的许可。 [数据时代](https://archive.pendulumflow.com/formats) · [覆盖审计](https://archive.pendulumflow.com/audit) · [许可](https://archive.pendulumflow.com/credits) |

研究用 Parquet 继续保留来源、版本和两个哈希。当前投影 JSONL 的 SHA-256 为
`41685273635904ecc10a63fe5b7d80b3769fdb6d676fd29b588b281700846f81`。
更早用于概率校准的 supervik Parquet 是价格历史，不能提供逐档成交。其清洗版使用收盘后信息筛行，
保持原来的因果时间过滤。 [supervik 固定版本](https://github.com/supervik/polymarket-btc-preopen/blob/653e9ca0fd80ee2523880aadee183b32078e12e4/README.md)

## 论文、代码与社区复核

| 证据 | 已可确认的结论与限制 |
|---|---|
| NautilusTrader #3635，2026-02-25 报告，2026-03-01 由 `43be22e` 关闭 | 问题报告称旧历史盘口接口返回正常 JSON 与空结果。维护者移除该入口，改用 Data API 成交示例，并移除了中间价回测路径。成交流无完整历史盘口。因此保留本地档案，缺档不按平静市场处理。 [Issue](https://github.com/nautechsystems/nautilus_trader/issues/3635) · [实际提交](https://github.com/nautechsystems/nautilus_trader/commit/43be22e) |
| NautilusTrader 正式发布版文档与第三方 `prediction-market-backtesting` `v4.1-alpha` | L2 逐档撮合允许部分成交，同一显示量在多委托下可被重复使用，需独立记已消耗量。后者文档在小时缺口后等下一快照才恢复增量。当前每市场每侧一次买入，后续增加重试、拆单或做市时再验共享深度与重数。外部实现只读。 [Fill Prices and Matching](https://nautilustrader.io/docs/latest/concepts/backtesting/fill-prices-and-matching/) · [固定标签适配说明](https://github.com/evan-kolberg/prediction-market-backtesting/blob/v4.1-alpha/docs/data-vendors.md) |
| OpenMarket，2026-07-28，arXiv:2607.26245v1，发布物 `v0.5.2` | 54 个 Polymarket 观测日，研究 BTC 15m 与 Binance；走步模型未胜盘口概率，论文给出的费用与滑点条件下模拟为负。作者指出跨源时钟仍存在约 ±99ms 固定偏移不确定性。这支持独立基准及 receive-time 对齐。其数值不能移植到 BTC 5m。 [论文与复现入口](https://arxiv.org/abs/2607.26245v1) |
| Dubach，2026-05-14 修订版与 2026-10-05 后续预印本 | 用盘口推断成交方向，与对同一条成交在链上识别 taker 是不同任务。后续论文对成功匹配的公开成交与链上 taker 记录核对，匹配精度不能消除未匹配样本造成的偏差。要研究被动成交或历史费用，用交易哈希与 market、asset、taker、区块时间做对账。 [工作论文 v2](https://arxiv.org/abs/2604.24366v2) · [成交方向论文](https://arxiv.org/abs/2610.06412) |
| Wang，Economics Letters，2026，DOI 10.1016/j.econlet.2026.113297 | 论文按市场规则文字记录 TWAP 变更，时间线与官方日志相符。作者 PDF 标注原始样本可向作者请求，未取得该数据。可用来解释制度断点，不用文章结果替代项目样本。 [作者全文](https://www.guangzhe-wang.com/assets/papers/twap-settlement-manipulation.pdf) |

社区帖子用于提出复现用例。2026-04-16 的 LINUX DO 工具帖称内置 BTC/ETH 盘口数据和交易日志，
本轮未核实发布物的样本许可或完整性。Reddit 有作者报告双腿只成交一腿，也有作者自述模拟盈利、
实际成交亏损并将问题归因于延迟和订单确认。没有可核实的逐笔记录来确认其盈利或延迟分布。
数据作者的 Reddit 盘口帖可由数据卡确认采样频率和档位字段；本文仅采用本地复核的 BTC 子集数值。
NodeSeek 检索未找到可核验的 BTC 5m 历史盘口或双腿账本资料。
[LINUX DO 工具讨论](https://linux.do/t/topic/1981229) ·
[Reddit 单腿讨论](https://www.reddit.com/r/PolymarketTrading/comments/1qyadz3/my_arbitrage_bot_always_manages_to_buy_up_token/) ·
[Reddit 纸面与实际成交讨论](https://www.reddit.com/r/PredictionsMarkets/comments/1xzoi92/polymarket_bot_makes_money_every_day_on_paper_and/) ·
[Reddit 数据发布讨论](https://www.reddit.com/r/Polymarket_Traders/comments/1vw95be/i_recorded_every_order_book_tick_on_352_resolved/)

## 可复现实验和验收顺序

| 优先级 | 实验 | 验收证据 |
|---|---|---|
| P0 盈利验收阻塞 | 独立多日原生双 Token 全簿与决策可见时间。选样先固定日期、行情区间和缺档策略。 | 每日保存许可、分区、版本、原始哈希、双 Token 映射、时区、缺档和交叉计数。断档后需完整快照，守住 `observed_at <= arrival`，从未参与参数选择的日期按日给出覆盖。 |
| P0 盈利验收阻塞 | 核对历史成交费用与官方结算。 | 逐市场有生效时间的费用快照或同期官方成交证据，逐笔精度、币种、返佣与附加费明确。结算需最终状态、官方赢家、兑付向量及时间，保留未决，盘口终值和现行费率均不得填补缺值。 |
| P1 本轮 | 冻结历史输入、价格上限 0.52、每侧 20 份、45 秒决策、2 秒价龄及费用系数 0.05。三组延迟同时走 FAK 和单腿 FOK。 | 原始 FAK 数值及敞口一致。FOK 深度不足或越限时该腿零成交、零费用、零现金变动，另一腿可独立成交。相同历史帧和延迟下重算并列结果；测试覆盖部分成交、无前视、独立腿和账本。 |
| P2 后续 | 源时间与接收时间双轨，缺档及队列压力；随后才评估信号。 | 重建后与独立锚点对账。队列、取消和已消费深度分别复核，无法确认的委托记未成交。按合约规则分组后比较扣成本的净收益、最大回撤与不交易基准。 |

### 本地回放结果

表内为模型记账单位。两种模式的市场、委托到达时间及使用的盘口完全相同。

| Up / Down 延迟 | 假设系数 | FAK 部分成交腿 | FOK 取消的原部分成交腿 | FAK / FOK 单腿成交市场 | FAK 净额 | FOK 净额 |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 0 ms | 0.05 | 3 | 3 | 17 / 20 | −9.37383 | −32.44907 |
| 0 / 1500 ms | 0.05 | 4 | 4 | 19 / 23 | −21.60588 | −21.79927 |
| 1500 / 1500 ms | 0.05 | 3 | 3 | 19 / 22 | −18.51056 | −11.64907 |
| 0 / 1500 ms | 0.01 | 4 | 4 | 19 / 23 | −9.59710 | −10.40729 |

8 个回放均成功退出，复核了 352 份市场账本和 176 对同市场的 FAK/FOK 结果。
只移除新增的 `settings.fill_mode` 字段时，三组原费率 FAK 报告与基线 JSON 完全一致。
FOK 仅改变原本可部分成交的腿，零成交也产生零费用和零现金变动，未触及的另一腿保持原记录。
单腿市场计数增加，已有尾部未配对市场的数量仍与原模型一致。两种假设费率下对照均未达到盈利验收。
[回放与对账汇总](../artifacts/dec09-polymarket-calibration/deep-research-replay-verification.json)

从项目根目录调用以下命令可重现单腿 FOK 的延迟对照。使用不同输出名切换
`--fill-mode fak`、`--fee-coefficient 0.01` 或两个延迟参数可重现表中其他情景。

```powershell
$record = 'artifacts/dec09-polymarket-calibration'
python -X utf8 -B scripts/research_polymarket_l2_replay.py "$record/replay-input.jsonl" --sha256 41685273635904ecc10a63fe5b7d80b3769fdb6d676fd29b588b281700846f81 --shares 20 --price-cap 0.52 --fee-coefficient 0.05 --up-latency-ms 0 --down-latency-ms 1500 --fill-mode fok --output "$record/deep-research-fok-check.json"
python -X utf8 -B tests/run_offline.py tests/test_polymarket_l2_replay.py
```

Parquet 投影命令见原[盘口研究记录](POLYMARKET_API_RESEARCH.md#逐档纸面撮合原型)。
专项测试通过 23 项，新增用例覆盖份额不足、越过价格上限、跨档足量和未知模式。
全量离线回归 `python -X utf8 -B tests/run_offline.py` 通过 1,045 项，退出码 0。
[离线回归日志](../artifacts/dec09-polymarket-calibration/deep-research-offline-regression.txt)

## 检索范围

本轮检索覆盖官方开发文档与变更日志、公开网页搜索、GitHub README/issue/提交、
arXiv、公开作者 PDF、Hugging Face、归档字段和许可页、LINUX DO、NodeSeek、Reddit。
关键词包括 `BTC 5m historical orderbook`、`FAK/FOK partial fill`、`taker fee August 2026`、
`archive snapshot deltas`、`Polymarket 历史盘口 单腿`。范围止于公开可读资料、已有本地样本
和合成测试。未经验证的成交概率、历史费率、净盈利和两腿原子性均不作为产品结论。

## 2026-12-09 接续验收

### 历史成交费用已取得实扣证据

从 08-18、08-20、08-23、08-28 和 09-01 五个固定市场的公开历史成交流中，
每个市场提取首批可见的两个不同交易哈希。对 Polygon 链 137 的历史收据，
用官方 CTF Exchange V2 的 `OrdersMatched` 及紧邻的 `OrderFilled` 同时验证
订单哈希、方向、Token 和成交量。再对照整笔交易中的 `FeeCharged` 与
pUSD 转账金额和收款方。费用既可能单笔转账，也可能由交易合约在稍后批量转出。
[Data API v2](https://data-api.polymarket.com/v2/docs) ·
[合约地址](https://docs.polymarket.com/resources/contracts) ·
[合约事件](https://github.com/Polymarket/ctf-exchange-v2/blob/main/src/exchange/mixins/Events.sol)

- 10 个收据中的 10 笔目标 taker 成交均成功匹配。10 个收据的事件费额与实际
  pUSD 转账按收款方汇总一致。首批均为靠近名义结束时间的 SELL，平均价为 0.990 或 0.999。
- 8 笔无 Builder 标记的总费用反算系数在 **0.069245 至 0.069975**，接近 0.07。
  另外 2 笔带 Builder 标记，总费用反算系数明显偏高。日志记录的是成交总收费，
  单凭标记无法拆解其组成，也无法把用平均价反算的系数扩展到所有市场和价位。
- 已关闭市场元数据中 0.01、最新分类文档 0.05 与该批历史实扣证据使用不同证据口径。
  暂将 0.07 作为这组历史样本支持的模型情景，保持用户明确指定系数的接口。

用预先设定的 0.20–0.80 价格范围，在相同市场分别从 BUY、SELL 的有限历史页中筛选
名义合约时间窗内首笔可用交易。补样核对了 7 笔，包括 2 笔 BUY、5 笔 SELL，
其中一笔收据在重试后取得。均无 Builder 标记，所有收据都通过逐笔事件与 pUSD 转账核验，算出的系数约为
0.068531–0.070000。在 BUY 路径中，实际发现一笔由已验证的成交订单持有人在
撮合事件之后转账，已补测试。这些有限样本不能替代完整逐笔费用账本。
[窗内费用核验](../artifacts/dec09-polymarket-independent/fee-midrange-complete-verified.json)

另对 08-23 三个原基准市场做历史记录与链上成交角色关联。三个收据全部对上，
其中一笔已包含在首批样本，两批与窗内补样合计 **7 个市场、19 笔去重链上成交**。
[08-23 补充核验](../artifacts/dec09-polymarket-independent/fee-aug23-verified.json)

用原 44 个市场、Up/Down 延迟 0/1,500 ms、每侧 20 份、限价 0.52 复跑，系数改为 0.07 后
FAK 净额为 **−27.61027**，FOK 为 **−27.49525**。两者相对大小较 0.05 情景反转，
说明费用假设会影响这批样本的策略排序。回放仍为假设费用下的离线模型。
[收据对账](../artifacts/dec09-polymarket-independent/fee-end-window-verified.json) ·
[FAK 账本](../artifacts/dec09-polymarket-independent/fak-0-1500-fee007.json) ·
[FOK 账本](../artifacts/dec09-polymarket-independent/fok-0-1500-fee007.json)

### 独立日期收集及结算时间核验

- 对 08-18 与 08-20 的 PMData CC BY 4.0 日文件做了小范围 Parquet 页脚检查。
  固定版本 `f846bf0a142e3697b463b28f327542d315ea0d7f` 的两份文件都没有原生 Token
  或结果方向字段，只有合约级盘口。不能把该盘口镜像当作另一条独立成交腿。
  [PMData 原始发布](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data)
- 对 PendulumFlow 08-28 和 09-01 两个独立日期事先锁定 16:05、16:10、16:15、16:20 UTC
  八个合约。通过精确范围提取其市场结算事件，共约 0.4 MB。8/8 市场的原生 condition、胜方
  Token 和结果与 Gamma 一致。收集端观察到结果的时间晚于名义关盘 **112.342–153.990 秒**，
  因而资金回放需要把合约到期和结果可见时间分别处理。该延迟没有计入资金可提现时间。
  [档案字段](https://archive.pendulumflow.com/formats/v3) · [自采数据许可](https://archive.pendulumflow.com/credits) ·
  [八市场对账](../artifacts/dec09-polymarket-independent/archive/pendulum-resolution-verified.json)
- PendulumFlow 两小时页脚包含原生双 Token、深度以及采集、场所两种时钟。范围扫描依赖发行方
  对象元数据和局部字节校验。两个结算类别的完整字节区间与发行方的类别 SHA-256 一致。
  整小时文件哈希为发行方发布值。
  [数据覆盖核验](../artifacts/dec09-polymarket-independent/archive/source-coverage.json)
- 09-01 16:15 UTC 的原生样本已成功投影。该合约有 4,674 条双 Token 全深度快照，
  用同一采集端 e 的 4,672 条复跑，盘口时间、两个 Token 与历史结算均核对。
  只用快照的 FAK 回放中，Up 以 0.48 买入 20 份，Down 当时卖一 0.54，超出限价 0.52。
  Up 最终未获兑付，净额为 −9.94944；重复投影和回放的文件哈希完全一致。
  该验收只覆盖 1/8 固定市场。其余 7 个市场的原生深度及连续增量仍缺本地验收。
  [盘口样本核验](../artifacts/dec09-polymarket-independent/archive/pendulum-anchor-verified.json) ·
  [独立日回放](../artifacts/dec09-polymarket-independent/pendulum-native-anchor-replay.json)

### 复现

```powershell
$fees = 'artifacts/dec09-polymarket-independent'
python -X utf8 -B scripts/research_polymarket_fee_receipts.py "$fees/ctf-fee-receipt-bundle.json" --output "$fees/ctf-fee-receipt-check.json"
python -X utf8 -B "$fees/project_native_anchor.py" --output "$fees/anchor-check-input.jsonl"
python -X utf8 -B scripts/research_polymarket_l2_replay.py "$fees/anchor-check-input.jsonl" --sha256 33a7a499c4c8292f8ae8c7083ea881fd4f34724ae85566511f67e40350cd8815 --shares 20 --price-cap 0.52 --fee-coefficient 0.07 --up-latency-ms 0 --down-latency-ms 1500 --fill-mode fak --output "$fees/anchor-check.json"
python -X utf8 -B tests/run_offline.py tests/test_polymarket_fee_receipts.py
```

收据审计代码只读取本地文件。原始材料存放在 Git 忽略的 `artifacts/` 下。
专项测试 **19 项通过**，全量离线回归 **1,064 项通过**，两者均以 0 退出。
[最终回归日志](../artifacts/dec09-polymarket-independent/fee-acceptance-regression.txt)

## 配对门槛与单腿敞口实验

补样沿用 2026-08-28 和 2026-09-01 各四个固定市场。08-28 当日此前只核对结算，
可以作为新增日期。09-01 的 16:15 市场之前已经回放，其余市场按未测过的市场计，
不把 09-01 整日称为新日期。此处先锁定实验规则，再读取新增市场的成交结果。

- 用原 FAK 作为对照，比较「双腿满量与成本门槛」以及「同一门槛加尝试减掉未配对份额」。
  决策固定为开盘前 45 秒。两腿分别延迟 0 和 1,500 毫秒，鲜度上限 2 秒，
  限价 0.52、每腿 20 份。门槛同时用两侧在决策时已可见的逐档卖盘，
  要求足量且一套 Up/Down 的总成本低于面值至少 0.20 pUSD。
  门槛通过后仍按各自到达时的盘口重算，允许一腿落空。
- 沿用 0.07 历史样本情景。逐档成交价已反映扫档滑点，同时加计成交名义金额的
  10 个基点作为额外执行摩擦。减仓的费用与执行摩擦同样计入。减仓时点固定为开盘前
  42 秒，按当时可见买盘深度出售未配对份额，未成交余额继续持有到结算。
- 逐市场将 matched 份额的成本与兑付、残余份额的成本与减仓或兑付独立归因，
  二者之和须等于扣成本净额。现金账本以 1,000 pUSD 为起点，按已观测结算消息记账。
  分别报告已结算权益回撤和将未结算份额暂按零计价的现金回撤。后者反映资金占用压力；
  连续盘口尚未覆盖时不提供逐时可清算净值回撤。

盈利作为交付底线。报告保留完整的观测市场、触发数、成交数、成本、净收益和回撤，
以不同的独立日期和前向模拟复核扣费盈利。零交易只能说明门槛阻止了交易。
在当前假设中，若两个 Token 都按 0.50 成交，每套配对扣费前需支付 1.00，
加 0.07 曲线费用和 10 个基点的摩擦后变为 1.036。在等价报价下，计划要求每侧约
0.47706 或以下，才有每 20 套 0.20 pUSD 的净缓冲。市场噪声或短时价差只有满足
双边可成交深度、延迟和费用要求，才可计作候选收益。
[完整套份](https://docs.polymarket.com/concepts/positions-tokens) · [费用公式](https://docs.polymarket.com/trading/fees)

### 旧样本归因

原 44 个市场的独立进场对照亏损 28.20996 pUSD，包含 0.59968 pUSD 额外执行摩擦。
其中配对份额净亏 18.94948，未配对净亏 9.26048，约占总亏损的 32.8%。
19 个只有一腿成交的市场合计净亏 11.22488。门槛在这 44 个市场拦下所有交易，
25 个因双腿达不到可成交量，19 个因全量成本不留足缓冲。
同一结果表明单腿控制能减少这批历史亏损，配对本身仍需要独立于风控门槛的成本优势。
[旧样本诊断账本](../artifacts/dec09-polymarket-pair-risk/prior-44-attribution.json)

复核这 19 个能双腿足量的旧样本，手续费和额外执行摩擦取零时，20 套份额的实际扫档
总价仍介于 20.20–20.60，高于兑付面值 20。单靠降低费用，无法使这些双边吃单变成正期望。
同一市场内的同步双侧若满足 `Down 卖一 = 1 - Up 买一`，两侧卖一之和就是面值加价差。
后续寻求收益时，方向信号需要在独立日期证实校准后的胜率优势足以覆盖实际卖价、手续费、
滑点和估计误差。被动报价若要比较，则必须先验证排队成交与不利选择。
这两种策略应与固定双腿对照分开验收。
[零费诊断](../artifacts/dec09-polymarket-pair-risk/prior-44-zero-fee-diagnostic.json)

### 首个新增日期

2026-08-28 UTC 的四个固定市场均已恢复原生双 Token 快照和增量。独立核验了
1,256,406 条原生事件行、Token 映射及最终结果。固定三个决策与成交时点的共 24 条双侧
检查均可用。适配器以单一采集端重建，对旧锚点与后续消息不一致的状态跳过交易，
不回退到过期报价。独立锚点检查表明，即便同一采集端连续记录也存在深度不一致的区间，
使用混合采集端更难复原，不能把源文件标记为完全可信的连续交易观测。

| 模式 | 交易市场 | 只有一腿的市场 | 配对部分净额 | 未配对净额 | 扣除成本净额 | 已结算权益最大回撤 | 现金最大回撤 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 独立进场 | 4 | 3 | −1.10220 | +11.12850 | +10.02630 | 0.93555% | 4.04167% |
| 配对门槛 | 0 | 0 | 0 | 0 | 0 | 0% | 0% |
| 配对门槛加减仓 | 0 | 0 | 0 | 0 | 0 | 0% | 0% |

三个单腿市场中有两笔方向与结算一致，盖过了另一笔 **−9.35550 pUSD** 的单腿亏损。
配对齐全的市场仍亏，说明该日正收益来自单腿方向结果。双腿门槛拦下全部四个市场，
减仓路径当日无成交样本。四个市场同日相邻，结果只用于独立日期的工程复验与收益诊断。
[08-28 深度覆盖](../artifacts/dec09-polymarket-pair-risk/aug28-full-coverage.json) ·
[08-28 回放与回撤](../artifacts/dec09-polymarket-pair-risk/aug28-full-replay.json) ·
[锚点对账](../artifacts/dec09-polymarket-independent/archive/p5-first-anchor-concordance.json)

### 八市场归档与七市场验证

两日固定的八个市场均取得原生双 Token 快照和增量，共 2,430,658 条原生记录。
27 组定向区间共 112,893,646 字节。09-01 盘口快照分类和两天的结算及步长分类与发行方
校验和一致。部分增量依赖精确字节范围和本地 SHA-256。回放在八个市场的 48 个固定
Token/时点中有 46 个可用，两个因重建与发布的买卖一不一致标记为不可成交。
同一采集端对账在首场约 97.9% 逐档吻合，混合采集端只有 4/871 区间吻合。
[原生完整性验收](../artifacts/dec09-polymarket-independent/archive/p5-all-native-identity.json) ·
[发行方哈希复核](../artifacts/dec09-polymarket-independent/archive/p5-all-publisher-products.json) ·
[三时点覆盖](../artifacts/dec09-polymarket-pair-risk/complete-native-coverage.json)

收益验证排除了之前回放过的 09-01 16:15 场次。以 1,000 pUSD 为起点，采用 0.07 曲线系数、
按历史盘口逐档测算的扫档滑点及额外 10 个基点的执行摩擦。两类回撤均使用已观察到的结算时间，
现金回撤还含未结算资金占用。

| 独立进场样本 | 市场 | 单腿市场 | 配对净额 | 单腿净额 | 扣成本净额 | 已结算权益最大回撤 | 现金最大回撤 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 08-28 首次回放日期 | 4 | 3 | −1.10220 | +11.12850 | +10.02630 | 0.93555% | 4.04167% |
| 09-01 未回放过的市场 | 3 | 1 | −1.95870 | −10.41302 | −12.37172 | 1.23717% | 3.23717% |
| 合计 | 7 | 4 | −3.06091 | +0.71548 | −2.34542 | 1.22489% | 4.04167% |

单腿亏损合计 **−19.76852 pUSD**，单腿盈利合计 **+20.48400 pUSD**。净额很接近抵消，
但方向暴露是两日盈亏波动的主要来源。配对门槛在样本外仍没有开仓机会，3 个市场双腿深度不足，
4 个市场足量但成本超出面值。两组门槛实验都是零成交。另用相同的开盘前 42 秒买盘做事后
减仓诊断，独立进场的四次单腿均能全量卖出。若全部减仓，已结算回撤由 1.22489% 降到
0.68857%，而净额由 −2.34542 降到 −6.88570。风险下降的同时，两笔会结算盈利的持仓提早卖出。
该诊断不用于选择本次验收策略。
[七市场回放](../artifacts/dec09-polymarket-pair-risk/seven-market-holdout-replay.json) ·
[事后减仓归因](../artifacts/dec09-polymarket-pair-risk/seven-market-ungated-unwind-diagnostic.json)

本次预先固定的双腿模式未通过盈利验收。四个可双腿足量的七市场样本均无足额成本优势；
应继续对有独立方向预测优势的假设作样本外演练，保持原对照并记录净收益和回撤。
37 项盘口、配对和回放专项测试通过。全量离线回归通过 1,078 项。七市场独立回放
输出的 SHA-256 与复跑完全一致。
[回归日志](../artifacts/dec09-polymarket-pair-risk/offline-regression.txt)

### 七市场复跑

```powershell
$a = 'artifacts/dec09-polymarket-independent/archive'
$d = 'artifacts/dec09-polymarket-pair-risk'
python -X utf8 -B scripts/project_polymarket_native_depth.py --gamma "$a/gamma-fixed-markets.json" --resolution "$a/pendulum-resolution-verified.json" --output "$d/native-check.jsonl" --coverage "$d/native-check-coverage.json" "$a/p5-all-full-pendulum-2026-08-28.raw-events.jsonl" "$a/p5-all-full-pendulum-2026-09-01.raw-events.jsonl"
$sha = (Get-FileHash "$d/native-check.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()
python -X utf8 -B -m scripts.research_polymarket_pair_risk "$d/native-check.jsonl" --sha256 $sha --resolution "$a/pendulum-resolution-verified.json" --exclude-market btc-updown-5m-1788279300 --output "$d/holdout-check.json"
```

## BTC 五分钟独立信号回放

2026-12-09。保留上节的双腿回放作为独立对照。原生七市场双腿基准净亏 2.3454 pUSD，结算口径最大回撤 1.2249%。日期、时点、方向和仓位不同，收益不可直接相减来衡量改进。

### 预先冻结的实验

- 训练使用 2026-08-14 至 08-16 UTC。08-17 至 08-19 为历史留出，08-20 至 08-21 为后续封存历史回放。只使用训练截止前已收到的官方结算标签。08-14 是官方统一迁移至 60 秒 Chainlink TWAP 的生效日。 [Polymarket 变更记录](https://docs.polymarket.com/changelog/predictions)
- 信号只读 Binance BTCUSDT 现货 1 秒收盘价及成交量。训练包括开盘前 45 秒的纯方向模型、开盘后 180 秒的价格偏离与波动率模型，以及在此基础上增加 15/60/240 秒动量和 15/60 秒主动买卖量代理的模型。主动买卖量是成交量代理。每条历史 K 线在结束并经过 2 秒预算后才可以进入预测。逐条到达时延需要实时采样验证。 [Binance 官方归档与字段](https://github.com/binance/binance-public-data)
- 多个候选共用固定训练权重和 3 个百分点最低优势。扣除实际盘口逐档报价、手续费和额外摩擦后，每一成交档都要满足最低优势。延迟后用同方向、原限价重查深度，20 份全量可成交才模拟入账。历史基础场景为 1.5 秒和 10 bps，压力场景 3 秒和 25 bps。八月 0.07/0.08 是历史费率情景。11 月 30 日案例如归档市场费表记录，以 0.05 为基础、0.07 为压力。 [官方手续费公式](https://docs.polymarket.com/trading/fees)
- 协议原件 SHA-256 为 `a732a84053b644a5bba2e4514b24e4aff5917ce5c7fb6dcd72b503895cf220dd`。模型权重 SHA-256 为 `e4e778d15ef62b4681b81ba320b1d93482621ede4c79654693344bd70aaee778`。11 月报价来源和费用补充协议在读取结果前保存。预测模型、门槛和份额未重拟合。

### 样本外方向预测

| UTC 样本 | 已结算标签 | 开盘前 45 秒命中率 / Brier | 开盘后 180 秒价格偏离模型 | 开盘后 180 秒主模型 |
| --- | ---: | ---: | ---: | ---: |
| 08-17 至 08-19 | 837 | 50.78% / .25475 | 82.68% / .13254 | 82.44% / .13293 |
| 08-20 至 08-21 | 573 | 51.66% / .25437 | 80.80% / .14426 | 78.88% / .14146 |
| 11-30 | 287 | 55.75% / .25161 | 85.37% / .12959 | 82.93% / .12475 |

Brier 越小越好。恒定 50% 的 Brier 为 .25000。开盘前模型在三个时段都没有胜过该概率基线。开盘后模型利用了合约已经走过的三分钟行情。它的正确基线是同一时点的市场概率。11-30 的 202 个共同样本里，市场中间价归一后的 Brier 为 .09225（87.62% 命中），价格偏离模型为 .13944（83.17%），主模型为 .13241（81.68%）。

### 11 月 30 日盘口与净收益

OutcomeTick 公开单日样本，CC BY 4.0，镜像提交 `2ff91328aee02fc5c655a9a95f92a2b7624d3b65`。四份文件均与发布方 SHA-256 逐字节一致。288 个计划市场验证到 287 个 Chainlink 精确边界和官方标签，1 个缺边界。有双边决策报价的 202 个。三个时点挑出的 Token 盘口中，1,198 个同时满足时钟及独立最优报价一致性，290 个顶部冲突，90 个盘口缺失或交叉。快照只证明观测时可见挂量，仿真没有真实撮合优先级。 [OutcomeTick 数据规范和校验说明](https://github.com/Ligengxin96/polymarket-data-samples) · [冻结镜像](https://huggingface.co/datasets/Ligengxin96/polymarket-predict-fun-tick-data/tree/2ff91328aee02fc5c655a9a95f92a2b7624d3b65)

| 模型 | 基础成交 / 胜 | 基础净收益 | 基础最大回撤 | 压力成交 | 压力净收益 | 压力最大回撤 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 价格偏离与波动率 | 107 / 10 | −58.2504 pUSD | 8.60% | 93 | −51.8106 pUSD | 5.18% |
| 主模型 | 90 / 8 | −106.4542 pUSD | 11.49% | 79 | −63.2889 pUSD | 6.33% |
| 不开仓 | 0 / 0 | 0 | 0 | 0 | 0 | 0 |

模拟初始资金 1,000 pUSD。表中回撤按结算后的损益计，主模型基础场景的现金回撤 11.72%。基础与压力场景在延迟后选出不同成交集合，压力损失较小不能解释为摩擦提高策略收益。主模型在 90 笔基础成交中给买入一侧平均 31.11% 胜率，真实结算胜率 8.89%，平均全成本要求 14.80%；即使把费用和额外滑点从同一成交清单移除，仍亏 97.8477 pUSD。模型在全样本能判断方向，但在盘口判定低赔率一侧胜率很低时反复高估该方向，所以 3 个百分点固定缓冲挡不住校准误差。这批成交中有 76 笔连模型自身也认为所选方向胜率低于 50%。论坛提到的订单流线索可以构造实验假设，必须以执行价与冻结日期检验。 [BTC 订单流回测案例](https://github.com/scope2021/sentova-labs) · [独立采集者的成本观察](https://www.reddit.com/r/quantfinance/comments/1vh2j9v/i_couldnt_find_ticklevel_data_for_polymarket_so_i/) · [LINUX DO 短周期实践讨论](https://linux.do/t/topic/2911117?tl=en%2FEnglish)

### 实时前向纸面观察

北京时间 2026-12-09 14:15 开盘的窗口在 14:18 决策。通过公开接口读到该合约的 0.05 费率。等了约 23.5 秒才收到请求的现货数据，晚于决策时点，且同一轮双方公开盘口读取均报 HTTP 错误。系统跳过该窗口，未生成纸面成交。随后读取本地记录验证无待结算仓位。WebSocket 探测中，Binance 和 Polymarket 两条候选地址的 TLS 握手超时。此轮只覆盖纸面观察和超时停手。

```powershell
$d='artifacts/dec09-polymarket-directional'
python -X utf8 -B -m scripts.research_polymarket_directional $d holdout --prediction-only
python -X utf8 -B -m scripts.research_polymarket_directional $d forward --prediction-only
$env:PYTHONPATH=(Get-Location).Path
python -X utf8 -B "$d/score-outcometick.py"
python -X utf8 -B -m scripts.observe_polymarket_directional_paper $d 1796796900 --settle
```

发布门槛继续要求独立多天在扣除成本后盈利及有效前向样本。当前模型落后于市场赔率基线且已测净收益为负，暂停该策略的盈利验收。下一轮可将市场赔率作为执行基线，以独立现货特征预测相对赔率误差；必须用训练分桶估计稀有方向概率和不确定性，冻结后用全新日期检验，不能用本页亏损数据选阈值再声称样本外盈利。

### 八月原生盘口覆盖核查

PMData 公开包的 L2 Parquet 页脚没有 Token ID 或方向字段，不能用于这次双边盘口核对。另从 PendulumFlow 固定四个交易日、每天两场。八场结算标签与 Gamma 相符；六场的增量来自两台采集器且无逐条采集器字段，一场仅恢复部分分片。唯一完整恢复的 08-18 08:15 UTC 市场在三个检查点都只有单侧报价。八场全部排除，因此八月两批的预测分数仍有效，不能据这批盘口计算可执行净收益。 [PMData 数据结构](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) · [PendulumFlow 归档](https://archive.pendulumflow.com/)

### 历史快照补样

从 OutcomeTick 的公开固定旧版本取回 10 月 18 日。协议在读入该日结果前保存，基准及压力费率分别为 0.07 和 0.08，其余规则与原冻结模型一致。288 个计划窗口中确认 271 个结算、143 个合格决策盘口。主模型基础情景 47 笔，13 笔胜，净赚 29.4766 pUSD，结算口径最大回撤 2.18%；压力情景 43 笔，6 笔胜，净亏 68.9226 pUSD，回撤 6.89%。两种情景共同成交 30 笔；17 笔仅基础情景成交的订单合计赚 68.5082 pUSD，13 笔仅压力情景成交的订单合计亏 30.6350 pUSD。盈利对成交时点极为敏感。10 月 18 日的共同盘口上，主模型 Brier .12234，盘口基线 .10854。 [10 月 18 日固定数据版本](https://huggingface.co/datasets/Ligengxin96/polymarket-predict-fun-tick-data/tree/8d9af3f9014c0236f2b5241d71f3a97005188685)

9 月 8 日使用另一份公开固定版本，在读入该日结果前保存相同的 180 秒时钟、盘口检查、冻结权重和成本规则。确认 253 个结算标签，130 个有合格双边盘口。旧两日原始源的全簿采样最高每秒一次，错过的报价靠独立最优报价流拒绝，不能据此推断已实现的市场成交率。 [9 月 8 日固定数据版本](https://huggingface.co/datasets/Ligengxin96/polymarket-predict-fun-tick-data/tree/36009edcc5c9049aaaca007dff35d8e6be4b3787)

| 独立 UTC 日期 | 已核对结算 / 合格双边决策市场 | 主模型基础成交 | 主模型基础净收益 / 最大回撤 | 主模型压力净收益 / 最大回撤 |
| --- | ---: | ---: | ---: | ---: |
| 09-08 | 253 / 130 | 40 | −45.2197 pUSD / 6.24% | −125.7851 pUSD / 12.58% |
| 10-18 | 271 / 143 | 47 | +29.4766 pUSD / 2.18% | −68.9226 pUSD / 6.89% |
| 11-30 | 287 / 202 | 90 | −106.4542 pUSD / 11.49% | −63.2889 pUSD / 6.33% |
| 三日按时间合并 | 811 / 475 | 177 | −122.1973 pUSD / 14.63% | −257.9966 pUSD / 25.80% |

三日日期互相间隔，合并回撤只计已回放的交易时间，持仓按归档的公开结算时间回收模型资金。另一模型合计净亏 95.7546 pUSD、结算口径最大回撤 13.76%，压力情景净亏 214.2162 pUSD。475 个共同可比市场上，主模型 Brier .13215，报价基线 .10475。主模型认为基础情景买入的方向平均胜率 33.44%，177 笔仅胜 28 笔（15.82%），平均回本所需胜率 19.27%。按完全相同的成交清单去除费用与额外摩擦仍亏 100.1879 pUSD。即使降低费率，这份概率校准误差依然不满足盈利验收。

```powershell
$d='artifacts/dec09-polymarket-directional'
$env:PYTHONPATH=(Get-Location).Path
python -X utf8 -B "$d/score-outcometick.py" 2026-09-08
python -X utf8 -B "$d/score-outcometick.py" 2026-10-18
python -X utf8 -B "$d/score-outcometick.py" 2026-11-30
python -X utf8 -B "$d/pool-ledgers.py"
```

方向模型、报价时效、逐档执行、结算和拒单边界新增 10 项自动化测试。完整离线回归为 1,088 passed。所有收益均来自本地模拟账本。

前向复测覆盖北京时间 14:25 开盘的第二个窗口，14:28 决策。现货比决策时点晚 12.292 秒，双 Token 报价均返回 HTTP 403。本轮同样跳过，结算器确认无纸面仓位。两个窗口共零模拟成交，暂时没有前向净收益证据。离线三日逐份重跑以及合并账本均与当前格式下第一次生成的 SHA-256 相同。
