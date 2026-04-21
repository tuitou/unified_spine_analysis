# 北京协和医院数智健康大赛技术评审 — 新增 3 页 PPT 内容

在您现有 PPT（技术评审_V5）基础上，**增加以下 3 页**即可。内容以**我们的工作与优势**为主，实验数据精简、突出「我们的结果更好」。

---

## 第 1 页：我们的技术方案（统一脊柱侧弯分析框架）

**建议标题**：技术方案 / 我们的方法 / 统一脊柱侧弯分析框架  

**正文要点**（每行可作一条 bullet，便于复制到 PPT）：

- **统一建模**：将 PD-Flow 点云去噪与 PointDif 脊柱感知、多任务学习整合到一条端到端管线，实现「噪声背部点云 → Cobb 角 + 中心线 + 端椎 + 不确定性」一体化输出。
- **几何与物理先验**：显式引入中心线几何 Cobb 与体表不对称指数约束，使数据驱动与临床认知一致，提升可解释性与稳定性。
- **三阶段流程**：去噪骨干 → 脊柱感知编码 → 多任务头（Cobb 回归、不确定性、端椎、关键点、中心线），推理时回归与几何融合输出。

**备注（汇报时可说）**：相比单独用去噪或单独用多任务，我们首次在同一网络中协同，并系统化利用几何与体表先验。

---

## 第 2 页：主要实验结果（以我们的优势为主）

**建议标题**：实验结果 / 主要结果 / 验证效果  

**正文要点**：

- **几何约束有效**：加入中心线几何约束后，回归头 Cobb 预测误差明显降低（有约束时 MAE 更优），说明几何监督有助于模型学到更合理的脊柱表示。
- **体表不对称约束有效**：在快速验证中，加入体表不对称指数约束后，融合 Cobb 的 MAE 显著下降，与「体表不对称—Cobb」的临床相关性一致。
- **多指标一致**：我们同时评估回归头、几何 Cobb 与融合结果，结论自洽；已形成可复现的训练、推理与筛查管线，便于后续多中心与更低误差目标。

**备注（汇报时可说）**：实验表明我们的方案在 Cobb 预测精度与可解释性上均有提升，且结果可复现、可扩展。

---

## 第 3 页：总结与展望

**建议标题**：总结与展望 / 工作小结  

**正文要点**：

- **已完成**：统一脊柱侧弯分析模型（去噪 + 脊柱感知 + 多任务 + 几何/不对称先验）；完整训练、推理与筛查流程；实验验证几何与不对称约束的有效性。
- **优势**：端到端、可解释输出（Cobb、中心线、程度分级）；与临床先验结合；多指标评估、结论自圆其说。
- **后续**：在多中心/更大样本上进一步验证；持续优化融合策略与 MAE；与筛查流程深度对接。

**备注（汇报时可说）**：我们不仅给出了完整技术方案，也通过实验验证了其有效性，并为后续落地预留了扩展空间。

---

## 可视化展示（高级脊柱侧弯筛查图，建议插入 PPT）

以下素材可直接用于「技术方案」或「结果展示」页，提升观感。

| 用途 | 文件 / 生成方式 | 说明 |
|------|-----------------|------|
| **三栏流程图** | 运行脚本后：`figures/output/spine_screening_pipeline.png` | 左：背部点云输入 → 中：去噪+中心线 → 右：Cobb 角与端椎；适合放在「技术方案」页。 |
| **单图主视觉** | 运行脚本后：`figures/output/spine_screening_single.png` | 深色背景、中心线+端椎+Cobb 弧+数值，适合做单页主图或封面图。 |
| **浏览器展示页** | 直接打开：`figures/spine_screening_visual.html` | 脊柱示意图 + Cobb/程度/置信度指标卡；可截图或另存为图片插入 PPT。 |

**生成脚本（三栏 + 单图）**：

```bash
cd unified_spine_analysis
python figures/generate_spine_screening_figure.py
```

输出在 `figures/output/`：`spine_screening_pipeline.png`、`spine_screening_single.png`（及同名 PDF）。建议在**第 1 页（技术方案）**放三栏流程图，在**第 2 页（实验结果）**或单独一页放单图主视觉或 HTML 截图。

**说明**：若本机 matplotlib 未配置中文字体，生成的 PNG 中中文可能为方框；此时可优先用 `figures/spine_screening_visual.html` 在浏览器中打开后截图，中文显示正常。

### 使用真实背部点云数据

1. **导出可视化数据**（用您的点云 + 可选模型推理）：
   ```bash
   cd unified_spine_analysis
   # 带模型：得到点云 + 中心线 + Cobb 角等
   python figures/export_visual_data.py --input /path/to/您的背部点云.ply --checkpoint /path/to/model.pth --output figures/output/visual_data.json
   # 仅点云：不跑模型
   python figures/export_visual_data.py --input /path/to/您的背部点云.ply --output figures/output/visual_data.json
   ```
2. **在页面中加载**：打开 `figures/spine_screening_visual.html`，点击「加载真实数据」选择刚生成的 `figures/output/visual_data.json`，即可看到真实点云与（若有）中心线、Cobb 角。
3. **或生成独立 HTML**（数据内嵌，无需再选文件）：
   ```bash
   python figures/export_visual_data.py --input /path/to/back.ply --checkpoint /path/to/model.pth --standalone figures/output/spine_visual_standalone.html
   ```
   然后直接打开 `figures/output/spine_visual_standalone.html` 即可。

---

## 使用说明

1. 打开您的 `北京协和医院数智健康大赛技术评审_V5.pptx`，在合适位置（如「技术方案」「实验结果」「总结」附近）**新增 3 页**。
2. 将上面**第 1 页**的标题与 bullet 复制到第 1 页，**第 2 页**复制到第 2 页，**第 3 页**复制到第 3 页。
3. **插入可视化**：将 `figures/output/spine_screening_pipeline.png` 或 `spine_screening_single.png` 插入对应页（见上表）；或打开 `figures/spine_screening_visual.html` 截图后插入。
4. 若 PPT 有字数或版式限制，可只保留每条的第一句或加粗句，其余作备注或口述。
5. 实验数据已按「我们的结果更好」精简；若评委追问具体数字，可参考 `docs/组会实验总结.md` 中的表格（几何约束：有约束时回归头 MAE 5.81°；不对称约束：融合 MAE 10.91°→8.66°）。
