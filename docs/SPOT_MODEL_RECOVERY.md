# 本地模型保存与恢复

2026-12-14 · 只用于离线研究。恢复模型不会启动交易、通知或模拟账户，也不会替换正在观察的版本。

## 日常使用

新训练任务自动保存进度。重复执行同一条训练命令时，程序核对数据、目标、模型参数顺序、代码、随机种子、批量大小、PyTorch、CUDA 与设备。条件一致才续训。已完成的成员不再更新。换模型或换训练数据应使用新任务名，保留原目录作对照。

- 主归档在项目的 `artifacts/spot-model-vault-v1`，副本在 `F:\SmartMoneyAITrader_Backup\spot-model-vault-v1`。两盘目前属于不同物理磁盘，仍在同一台电脑上。没有上传云端或 GitHub。
- `versions` 保存按 SHA-256 命名的清单，`objects` 保存不可覆盖的内容，`releases` 将对应源码、参数、历史样本、研究结果组合起来。修改文件名或替换内容会使校验失败。
- `checkpoints` 保存并行于归档清单的训练进度。请保留整个 F 盘归档目录。单独复制一个模型文件或发布清单无法完成断点恢复。
- 新 GPU 训练每隔最多 80 次参数更新并在每轮结束时存档。镜像优先写入，只有数据刷盘并且校验完成才算成功。中断时未保存的小批次会重算。两份最新记录均损坏时尝试上一个完整记录，全部损坏、身份不匹配或同一步出现不同有效结果时停止。程序不会悄悄从零开始覆盖。
- 旧版只有最终权重的模型仍可复用作对照或特征输入。旧版已丢失的优化器和随机状态无法补造。两项已启动的今晚任务继续使用原先程序，本功能没有改写它们的训练进度或执行权限。

## 只靠 F 盘恢复

使用 PowerShell 和 Python 3.12。先选一个不存在的空目标路径。不要选择现有项目、账本或运行目录。以下指令恢复历史合集。恢复较新的实验时，将 `$set` 改为对应的完整清单文件名。

```powershell
$vault = 'F:\SmartMoneyAITrader_Backup\spot-model-vault-v1'
$tool = Join-Path $vault 'tools\restore-b00b4c0d3653.py'
if ((Get-FileHash -LiteralPath $tool -Algorithm SHA256).Hash -ne 'b00b4c0d3653a1e292861e4da5d44713eba867526730ca7d5b5b3ccf3e80f7e7') { throw '请核对恢复工具' }
$set = (Get-Content -LiteralPath (Join-Path $vault 'tools\history-v1.txt') -Raw).Trim()
python -B $tool list --vault $vault
python -B $tool restore --vault $vault --release $set --dest E:\SMAT_Recovery
if ($LASTEXITCODE -ne 0) { throw '未完成恢复，请保留现场并核对磁盘和清单' }
Set-Location -LiteralPath E:\SMAT_Recovery
python -B -m scripts.spot_model_release rebuild --release $set
```

恢复工具仅依赖 Python 标准库。重建会校验 F 盘、填充新 E 盘的主归档和关联的历史清单。先恢复 Python 依赖，再使用训练脚本。继续同一 GPU 训练时需原软件和设备条件。首次重新打开对应任务时可直接从 F 盘检查点接续，不需手工移动进度。若机器不同，请保留原权重并新建研究版本。

初期清单 `baseline-5e9da715…` 缺少旧脚本的一部分依赖，保留作记录。请用上述历史合集或其后代。底层修正版为 `baseline-b5f0ec9f3e6a5b0c342b1f999992fb23dd6de0302a43dc93c20b084f753bb770.json`。

## 如何验证

在已有研究依赖的恢复目录运行 `python -B scripts/spot_model_probe.py .`。应得到 4,224 条样本、价格组和资金流组各 12 个成员，9 项字段分别合并校验。与 `artifacts/dec14-lineage-v1/reports/verified-cold-02.json` 一致。输入取自 2022 年第四季度校准期，只用于复核，不代表盈利。

独立演练 `python -B -m scripts.spot_model_drill` 使用本机原有 CUDA 环境、两块盘及隔离训练任务。子进程第 5 批突然退出后改用一个新的空主归档，仅从副本恢复，到第 48 批时与连续训练比较。2026-12-14 记录在 `artifacts/dec14-lineage-v1/checks/drill-a72bf0757e70/comparison.json`，26 个状态张量一致，预测最大差为 0。两项对比均在同一台机器上完成。

仅归档明确列出的模型、源码、经核验的公开历史数据和研究证据。没有复制生产凭据、SQLite 实例、账户余额、虚拟环境或正在变动的模拟盘。早期预测市场仅留存参数和研究协议，未备份整套第三方盘口。该归档供本机研究恢复，不能替代全系统备份或离机副本。
