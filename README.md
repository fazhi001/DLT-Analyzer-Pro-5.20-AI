# 大乐透 Lite 7.1.1

[下载 Windows x64 单文件程序](https://github.com/fazhi001/DLT-Lite/releases/latest/download/DLT-Lite-7.exe) · [下载 7.1.1 源码](https://github.com/fazhi001/DLT-Lite/archive/refs/heads/main.zip) · [SHA-256 校验值](DLT-Lite-7.sha256)

![主界面示例](preview.png)

双击 DLT-Lite-7.exe 即可。首次启动需要几秒钟解包，无需安装 Python。轻量版仅分析大乐透。

- 启动先显示本地记录，再同步中国体彩网。运行期间每小时检查一次，也可按 F5。离线时显示数据截止期，未核实的结果不记入复盘。
- 前后区分别比较 15、45、120、365 期频率与时间衰减贝叶斯模型。频率使用 30 期均匀先验，贝叶斯模型使用 20 期先验和 0.992 逐期衰减。先用最多 80 个历史时点逐期选窗口，再用最后 40 期验证。两段均优于均匀基线、验证期平均改善超过两倍标准误且 2000 次按期重采样的 95% 区间下界为正时，才按验证误差最小的比例混合模型与均匀基线。区间仅描述候选模型，未对多重比较或时间相关性校正。这是启发式筛选，不能证明未来有效。
- 同步前检查数据库完整性，每 24 小时最多自动备份一次，保留最近 5 份经校验的副本，位于数据库旁的 lite-backups 文件夹。写入前核验期号、号码和日期顺序。
- 点击“查看依据”可看候选模型相对均匀基线的 Brier 误差改善。没有可靠优势时用均匀随机。按数据截止期固定随机种子，同期重复同步不换号。
- 复用 %LOCALAPPDATA%\DLTAnalyzerPro2 下的开奖库。每个成功核实的截止期只记录一次，保存当时的候选窗口、验证表现与参考组合。按相邻开奖自动复盘，不补造错过的历史预测。无须注册，不上传个人记录。
- 单文件包不含 pandas、NumPy、XGBoost、LightGBM 或遗传算法。源码运行用 Python 3.12（含 Tk）执行 python lite.py。安装 PyInstaller 6.14.2 后在 PowerShell 运行 ./build-lite.ps1 构建并自检。测试可运行 python -m pytest tests/test_lite.py。

历史表现不能保证未来结果。开奖信息以官方公布为准。
