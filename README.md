# 2025-GLGFLN

双时相遥感影像变化检测的 PyTorch 实验代码。代码使用 SLIC 超像素构建内部和外部图，分别生成差异图，再通过傅里叶频域融合生成二值变化图。

## 环境

```bash
cd GLGFLN
python -m pip install torch numpy imageio scikit-image scikit-learn
```

## 数据与运行

在 `GLGFLN/` 目录下运行脚本。内部图和外部图脚本默认读取 `data/FR/T1.png`、`data/FR/T2.png` 及变化标注。两个脚本分别读取 `GT.png`、`gt.png`。内部图脚本取标注第一通道，外部图脚本直接使用二维标注，请按脚本调整文件路径和格式。仓库未附数据或权重。

1. **内部图**：创建 `result/` 和 `GFLI_model_weight/`，运行 `python internal_test.py`。差异图保存为 `result/Inernal_DI.png`。
2. **外部图**：将 `external_test.py` 中的 `restore_from` 改为本地权重路径。有权重时可运行 `python external_test.py --train 0`。如需训练，先创建 `result_external/`、`model_weight_external/` 和 `GFLE_model_weight/`，将 `restore_from` 指向训练输出的 `GFLE_model_weight/External.pth`，再运行 `python external_test.py --train 1`。
3. **频域融合**：把 `Fft_fsuion.py` 中的两个差异图路径和标注路径改为同一场景的文件。差异图尺寸须一致。运行 `python Fft_fsuion.py`，结果写到 `result/`。
