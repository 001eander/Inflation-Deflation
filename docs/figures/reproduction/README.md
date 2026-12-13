# sphere / correlated 复现结果图

这些图片由 `scripts/analyze_results.py` 和 `scripts/write_report.py` 生成，源文件在
`outputs/analysis/`（不纳入 Git）。此处保存 PR 和文档使用的快照。

| 文件 | 内容 |
| --- | --- |
| `ks_vs_sigma2.png` | 官方端点网格 500×500 的 KS–σ² 曲线 |
| `ks_vs_sigma2_midpoint.png` | 中点网格 500×500 的 KS–σ² 曲线 |
| `reproduction_panel.png` | 官方口径：目标密度、最优 NID 密度、KS 曲线 |
| `reproduction_panel_midpoint.png` | 中点口径：目标密度、最优 NID 密度、KS 曲线 |

重新生成（结果写入 `outputs/analysis/`）：

```bash
uv run --no-sync python scripts/analyze_results.py --midpoint --device cuda:0
uv run --no-sync python scripts/write_report.py
```
