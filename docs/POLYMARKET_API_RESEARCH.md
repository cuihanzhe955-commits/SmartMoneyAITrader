# Polymarket能力核验索引

当前仅公开只读：Gamma市场发现/精确ID、CLOB盘口/费用参数、Data API官方结算。网络GET白名单、有界体积、超时、禁止重定向；没有钱包、签名订单、下单或撤单路径。

F1–F5.1历史证据见[公开研究](PHASE_F_READONLY_RESULTS.md)、[成本模型](PHASE_F4_COST_RESEARCH.md)、[研究记录](PHASE_F5_OBSERVATIONS.md)。本轮研究、参考模拟、官方结果与Brain闭环见[F阶段验收](PHASE_F_RESULTS.md)。

| 能力 | 当前状态 |
|---|---|
| 二元v1元数据、结果Token、公开盘口 | 已实现；新鲜度/身份与精度核验 |
| 指数1 taker费用曲线 | 已核验官方公式与实时参数，实际扣费尚未核验 |
| 原生最小单位/抵押资产 | 未完成执行验收；Gamma名义金额与CLOB数值分开说明 |
| 参考成本模拟 | 本地独立资金账本与假设，不冒充平台忠实执行 |
| 官方结算 | 仅完整已完成向量；micro-USDC整数换算，未知/未决不猜结果 |
| 链上兑付、账户资格、签名、真实订单 | 未验收/未启用 |
| v2 Position ID/其他费用曲线 | 未支持，不误用v1 Token |
| Gate事件 | 默认禁用，契约保留，能力unverified |

官方依据：[市场详情](https://docs.polymarket.com/market-data/market-details)、[费用](https://docs.polymarket.com/trading/fees)、[CLOB规则](https://docs.polymarket.com/api-reference/markets/get-clob-market-info.md)、[官方结算Schema](https://docs.polymarket.com/api-reference/markets/get-resolution-state.md)。文档复核不替代账户准入和真实交易验收。

## 2026-12-09 预测 Bot 研究

| 研究方向 | 纸面实验需要的数据 | 评估指标 |
|---|---|---|
| 加密短周期涨跌预测 | 逐市场的结算规则、预测发出时间、当时盘口和最终结果 | Brier 分数、市场报价基准、净收益和未结算笔数 |
| 同一二元市场双边买入 | 两种结果Token的同期卖盘深度、市场费用、两腿各自到达时间 | 双腿成交率、单腿敞口、退出成本与净收益 |
| 做市 | 可回放的盘口变动、成交、队列假设、延迟与库存 | 被动成交率和库存回撤，费用与可能的返佣分别记账 |

公开的历史价格适合概率研究。成交评估需要按采集端收到盘口的时间回放，以可用深度、当前市场费率和延迟计算。结算采用该合约对应的官方结果，保留未决记录。开发从现有 Gamma、盘口、成本和结算模块接续。[官方公开市场数据](https://github.com/Polymarket/agent-skills/blob/main/market-data.md) · [官方实时数据](https://docs.polymarket.com/market-data/realtime-data) · [官方费用](https://docs.polymarket.com/trading/fees)

- Linux DO 的作者分享过用公开数据做概率研究的 Python 工具包。NautilusTrader 项目也记录过历史盘口接口失效，并将示例改用公开成交记录。实际订单簿回放需额外验证采集覆盖与缺帧。[Linux DO 工具分享](https://linux.do/t/topic/1981229) · [NautilusTrader 问题记录](https://github.com/nautechsystems/nautilus_trader/issues/3635)
- 论坛有开发者报告双腿委托只成交一腿，也有人报告纸面成交与真实盘口结果不一致。这些报告用于设计纸面故障用例，具体净收益仍以项目可复现账本为依据。[单腿成交讨论](https://www.reddit.com/r/PolymarketTrading/comments/1qyadz3/my_arbitrage_bot_always_manages_to_buy_up_token/) · [纸面成交偏差讨论](https://www.reddit.com/r/PredictionsMarkets/comments/1xzoi92/polymarket_bot_makes_money_every_day_on_paper_and/)
- 外部录制的 BTC 5 分钟盘口样本可作为数据候选。使用前核对许可、来源、接收时间、官方结算结果和订单簿覆盖。论坛中的跟单工具还出现过可疑依赖或钱包信息泄露的报告，本研究使用本地公开数据模块。[盘口样本发布页](https://github.com/mileswangs/polymarket-historical-data) · [Linux DO 跟单工具事件](https://linux.do/t/topic/1677736)

### 5 分钟涨跌概率的离线基准

数据使用 supervik 从 Polymarket Gamma 和 CLOB 历史价格整理的全量 Parquet，固定在
`653e9ca0fd80ee2523880aadee183b32078e12e4`。保留距开盘 1 分钟的原始目标行，
包含缺失行。上游清洗版会检查收盘后价格是否与结算标签一致，故未用于本次评估。
[原始数据和字段说明](https://github.com/supervik/polymarket-btc-preopen/blob/653e9ca0fd80ee2523880aadee183b32078e12e4/README.md)

- 主口径在开盘前 60 秒做决策，另计算开盘前 45 秒口径。分别使用目标时点减去
  `staleness_sec` 还原实际价格时间，只保留决策时已出现且价龄不超过 60 秒的 Up 报价。
  上游从目标时点附近选取样本，时间检查无法补回被该采样过程遗漏的市场。
- 以 UTC 开盘日期排序，最早约 60% 日期作为参考，剩余日期切为两段样本外区间。
  比较固定 50%、原始 Up 报价和向 50% 收缩一半的规则，三者均无需用标签训练。
- 使用数据集记录的 Gamma 结算标签计分。Brier 分数与对数损失均越低越好，分数仅评价概率。
  买卖价、逐档深度、延迟和对应历史时点费率是下一步模拟收益所需证据。

从项目根目录运行 `python -B scripts/research_polymarket_calibration.py <投影后的CSV>`。
使用 `--decision-seconds-before-open 45` 复算 45 秒口径。两份结果保留输入 SHA-256。

实际输入包含 54,167 个市场，覆盖 2025-12-18 至 2026-07-10 UTC。按时间选取首尾及三个四分位，
抽查的 5 个结算标签均与 Gamma 返回一致。全部样本仍使用数据集的结算标签。
样本外区间为 2026-04-26 至 2026-07-10 UTC。

| 决策时点 | 样本外有效数 | 覆盖率 | 固定 50% Brier | 原始报价 Brier | 报价向 50% 收缩一半 Brier |
|---|---:|---:|---:|---:|---:|
| 开盘前 60 秒 | 18 / 21,723 | 0.08% | 0.250000 | 0.252681 | 0.251226 |
| 开盘前 45 秒 | 20,396 / 21,723 | 93.89% | 0.250000 | 0.248935 | 0.249213 |

60 秒口径的后段覆盖不足。45 秒口径下，两段样本外的原始报价分别取得 0.248208、0.249669，
均低于固定 50% 对照。收缩规则在两段均未改善原始报价。项目保留原始报价用于对照，
收益待盘口回放和结算账本验证。数据版本、两份结果和核验记录保存在
`artifacts/dec09-polymarket-calibration/`。

### 双边盘口样本接入

已下载 PolyOrderbooks 的 BTC Parquet，并对照发布页验证 SHA-256。读取了 44 个市场、26,068 条
盘口记录，44 个市场均包含独立的 Up 和 Down Token，43 个市场包含至少一条开盘前记录。
以两侧报价均有卖盘、未交叉且价龄不超过两秒为条件，开盘前 60 秒和 45 秒分别有 30 和 39 个
市场可用于同步盘口回放试验。共有 1,441 条交叉或锁定记录，撮合时须剔除。
该样本日期为 2026-08-23 UTC，可用于开发撮合，收益验收仍需要覆盖更多独立交易日。
[样本字段、采集方法与许可](https://huggingface.co/datasets/polyorderbooks/polymarket-crypto-5min-l2)

MarketLens 的逐档数据将 NO/Down 报价翻转后合并到 YES 簿，可用于分析单簿。
双腿成交测试使用保留两个 Token 身份的来源，以便独立检验深度、决策至成交的延迟和单腿敞口。
[MarketLens 数据字典](https://huggingface.co/datasets/marketlens/polymarket-btc-5m-l2-depth)

### 逐档纸面撮合原型

回放在每个市场开盘前 45 秒设立两笔独立的模拟买入，每侧最多 20 份，单价上限 0.52。
到达时使用采集时间不晚于到达且价龄至多 2 秒的最新盘口，按卖盘价由低到高逐档成交。
交叉或锁定盘口、过期快照、空卖盘、已关闭市场均有独立的拒绝原因。未成交余额不进入后续盘口。
每笔保存到达延迟、盘口时间、成交档位、未成交数量、手续费、现金变动与单腿净份额。
两腿同一时间到达时，敞口按该时点的成交合计计算。

费用使用显式设置的 0.05 曲线系数作为统一情景，按每档 `份额 × 价格 × (1 − 价格) × 系数` 计算。
历史文件无逐市场费率或真实精度，结果仅保留模型费用。逐档价差已计入成交金额，在账本中另列归因。
模拟结算按数据集记录的赢家每份贷记 1 个单位，无实际到账时间。本报告汇总逐市场现金流，不模拟复投。
[官方费用公式](https://docs.polymarket.com/trading/fees)

| Up / Down 延迟 | 完全成交腿 | 部分成交腿 | 零成交腿 | 单腿成交市场 | 到期仍有单边份额的市场 | 模型费用 | 模型净额 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0 ms | 58 | 3 | 27 | 17 | 20 | 15.09773 | −9.37383 |
| 0 / 1500 ms | 57 | 4 | 27 | 19 | 23 | 15.01098 | −21.60588 |
| 1500 / 1500 ms | 58 | 3 | 27 | 19 | 22 | 15.07246 | −18.51056 |

每组覆盖 44 个市场、88 条模拟委托。只延迟 Down 的情景中，40 个市场在至少一个到达时点存在净敞口，
其中 23 个市场到期还有未配对份额。样本仅来自 2026-08-23 一个 UTC 日期，用于验收撮合与对账，
盈利验收需要独立日期、可核对的历史费率和前向模拟。

本地复跑使用已校验的 Parquet 与本地 `hyparquet@1.34.3` 读取器。已验证的 Node 版本为 24.22.1。
下列命令使用新的输出文件名，避免覆盖验收原件。

```powershell
$record = 'artifacts/dec09-polymarket-calibration'
node scripts/project_polymarket_l2.mjs "$record/polyorderbooks_btc_l2.parquet" "$record/replay-input-rerun.jsonl" "$record/data_wheels/hyparquet/package/src/node.js" 1dde1a3be9f1159aec12d7c5b7fddbc912d2e88d65af093adce0c2802f05452f
python -B scripts/research_polymarket_l2_replay.py "$record/replay-input-rerun.jsonl" --sha256 41685273635904ecc10a63fe5b7d80b3769fdb6d676fd29b588b281700846f81 --shares 20 --price-cap 0.52 --fee-coefficient 0.05 --up-latency-ms 0 --down-latency-ms 1500 --output "$record/replay-0-1500-rerun.json"
```

将 `--up-latency-ms` 与 `--down-latency-ms` 设为相应值即可复跑三组，再分别指定新的输出文件名。
核心边界测试运行 `python -B tests/run_offline.py tests/test_polymarket_l2_replay.py`。
19 项专项测试及 1,041 项全量离线测试通过。三组共 132 份逐市场账本已从源盘口独立复核，
包括到达时可见行情、各档成交、费用、结算与敞口。0 / 1500 ms 情景复跑的账本 SHA-256 为
`c848ac7f558e5b1629777361db40ca6de535ce341f05850f06b3c59c9e592db7`，和初次输出一致。
