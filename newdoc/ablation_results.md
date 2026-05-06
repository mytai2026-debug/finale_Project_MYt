# 信号-视觉消融实验指标对比

- 项目: `runs/ablation`
- 配置: epochs=30, imgsz=512, batch=8, degrees=0.0, 信号层 0.1× LR

| 实验 | mAP50 | mAP50-95 | Precision | Recall | 参数量 | 备注 |
|------|-------|----------|------------|--------|--------|------|
| baseline | - | - | - | - | - | 运行中 |
| lwd | - | - | - | - | - | 待运行 |
| lwd_sgu | - | - | - | - | - | 待运行 |
| full | - | - | - | - | - | 待运行 |

---

## 运行与汇总

```bash
# 1. 运行消融实验（Apple Silicon 自动用 MPS，约 2–4 小时，4 个实验 × 30 epochs）
python tools/run_signal_ablation.py --exp baseline lwd lwd_sgu full \
    --data data.yaml --epochs 30 --imgsz 512 --batch 8 --save --val

# 2. 汇总结果到本文件
python tools/collect_ablation_results.py --project runs/ablation --output newdoc/ablation_results.md
```
