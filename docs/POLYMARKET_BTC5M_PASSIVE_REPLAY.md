# Polymarket BTC 五分钟被动挂单离线试验

2026-12-09，主计划 §16.16 第 2 步的余项。原双腿吃单回放保留为单独对照。这次只评价一个冻结的被动挂单双腿规则。

## 冻结样本和规则

2026-11-29 UTC 的 288 个 BTC 五分钟开盘窗口。固定 OutcomeTick 公共样本版本 `2fe317f37c789df429da1ecf4669a1384d0f196b`。盘口、最优报价、成交、市场元数据与 Chainlink 60 秒 TWAP 五份 gzip 文件均与发布方 LFS SHA-256 一致，且逐个读完验证 gzip 完整性。该日 BTC 现货此前只用于另一个方向模型的预热。本次未使用该日盘口、成交或结算结果选参数。冻结协议 SHA-256 为 `1dc60a6dffd9f30c35ecae3dd6d0fb83f4c0b87fa7d1ed830fe2509f70f87bdc`。 [公开样本固定版本](https://huggingface.co/datasets/Ligengxin96/polymarket-predict-fun-tick-data/tree/2fe317f37c789df429da1ecf4669a1384d0f196b) · [归档字段和许可](https://github.com/Ligengxin96/polymarket-data-samples)

1. 开盘后 30 秒看 Up 和 Down 各自最优买价。两价之和不高于 0.97 才尝试各挂 20 份。下单到达时重新核对两侧盘口、档位价格、价格精度和是否会穿价。窗口内只尝试一组报价。
2. 盘口仅取当时已接收、距检查点不超过 2 秒、与独立最优买卖价一致的完整快照。基础档把可见同价挂量全部计在模型订单前。压力档按其两倍计算。只有本 Token 同价的去重主动卖出成交可以消耗前方队列并产生部分模拟成交。不同价成交、盘口缩量和撤单都不推进队列。
3. 120 秒时发出模型撤单指令。基础档的下单、撤单和退出延迟为 1.5、2、1.5 秒，压力档为 3、4、3 秒。撤单生效后才能卖出未配对一侧。清理使用经过同样时效检查的历史买盘，金额不足最小订单份额或深度不够时把剩余份额留到结算。
4. 挂单费为 0，模型不计返佣。吃单清理使用市场费表参数 0.05 及逐档费用公式，额外摩擦基础档 10 bps、压力档 25 bps。对照档其他条件与基础一致，只将前方排队量设为 0，用于测量忽略排队会造成多大偏差。 [Polymarket 手续费口径](https://docs.polymarket.com/trading/fees) · [Polymarket 成交与盘口消息](https://docs.polymarket.com/market-data/realtime-data)

历史事件的数据粒度是档位挂量，缺少逐订单队列和完整订单回报。盘中全簿快照与最优价比对能为初始可见队列提供依据，快照后的档位全链路及拆并触发的潜在成交仍有缺口。代理成交使用同价公开成交量，不代表本策略委托真实成交。组合在模型撤单第一个清理时点确认双侧已停止，实际部署中的异步回报和改单风险需要额外验证。无持仓盯市曲线时只报告现金回撤及按结算时点计入损益的回撤。

## 单日结果

288 个计划窗口中，287 个通过 Gamma 结果与 Chainlink TWAP 两端精确报告的交叉核对，1 个报告缺失。18,271 条合格且去重的主动卖出成交进入回放输入。

| 基础档检查 | 市场数 |
| --- | ---: |
| 有合格双边决策盘口 | 232 |
| 两价之和不高于 0.97 | 23 |
| 到达时两侧盘口可用、均未穿价、原档位仍可见 | 9 |
| 有两侧到达时点价格步长证据，符合完整准入 | 0 |
| 模型成交与配对成交 | 0 |

归档里 580 个快照含价格步长，均为 0.01，绝大多数在市场开盘前。满足准入盘口新鲜度和顶部报价一致性的到达快照均缺少步长。用完整准入门槛回放时，基础和压力档的现金、净额与回撤均保持初值，代表没有可验证交易。作为独立只读核查，所有 23 个符合配对折价的决策价对中，没有一对同时符合官方 SDK 所列全部价格步长。PendulumFlow 公开档案的限时补查也未补齐到达时点的两侧步长。 [Polymarket 价格步长要求](https://docs.polymarket.com/trading/place-orders) · [PendulumFlow v3.1 字段](https://archive.pendulumflow.com/formats/v3.1)

进一步只核对真实成交量能否覆盖前方挂量。这项检查不补写步长、不模拟成交、不计算收益，适用于判断即使补齐缺字段能否在冻结排队模型下成交。

| 同价主动卖出成交量核查 | 基础档 | 压力档 | 零排队对照 |
| --- | ---: | ---: | ---: |
| 完成两侧盘口、到达价和档位检查的市场 | 9 | 7 | 9 |
| 同价成交量超过两侧各自模型队列 | 0 | 0 | 3 |
| 同价成交量仅超过一侧模型队列 | 1 | 0 | 4 |

基础档有 3 场两边出现同价卖出成交，但两边都能越过初始排队量的场次为 0。忽略队列会把这 3 场算成潜在配对。在冻结参数、单日样本和当前证据下，这条被动双腿策略不具备前向验收资格。单腿金额及策略盈亏需要可核验的委托准入与成交证据。

## 复现与回归

```powershell
$d='artifacts/dec09-polymarket-maker'
if (!(Test-Path "$d/projected.jsonl")) {
    python -X utf8 -B -m scripts.project_polymarket_maker_archive $d
}
$sha=(Get-FileHash "$d/projected.jsonl").Hash.ToLowerInvariant()
$out="$d/results-$([guid]::NewGuid()).json"
python -X utf8 -B -m scripts.research_polymarket_maker "$d/protocol.json" "$d/projected.jsonl" $out --sha256 $sha
$env:PYTHONPATH=(Get-Location).Path
python -X utf8 -B "$d/check_same_price_volume.py"
python -X utf8 -B -m pytest -q -p no:cacheprovider tests/test_polymarket_maker.py tests/test_polymarket_maker_archive.py tests/test_polymarket_pair_risk.py
```

投影 SHA-256 为 `c126ec734dedfc6fce422166aa01f3d62c47a94d07a6ee435fd0c8b590ccb3e3`。两次回放输出的 SHA-256 一致。专项 19 项通过，其中 14 项为本轮新增。完整离线回归 1,112 项通过。
