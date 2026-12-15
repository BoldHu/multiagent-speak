# 论文配图提示词索引

每张图依次使用：01 草图 → 02 可编辑 PPT → 03 LaTeX 插入。三张图共用同一套视觉系统（配色、图标、字体、箭头语义已经写进每个提示词）。

| 图 | 位置 | 参考图 | 导出文件 | LaTeX label |
|---|---|---|---|---|
| Figure 1 对比图 | Introduction，第 2 页 | compare.png | figures/fig_intro_compare.pdf | fig:intro_compare |
| Figure 2 方法框架图 | Section 3 开头（替换 fig_method.pdf） | agent framework.png | figures/fig_framework.pdf | fig:framework |
| Figure 3 案例图 | Method 之后那一页的顶部 | case.png | figures/fig_case.pdf | fig:case |

使用方式：
- 01_draw_draft.txt：上传 main.pdf（或 main.tex）+ 对应参考图，粘贴提示词。确认草图后再进入下一步。
- 02_generate_ppt.txt：上传确认后的草图 + main.pdf，粘贴提示词。
- 03_generate_latex.txt：上传 main.tex + 导出的 PDF/PNG，粘贴提示词。

PPT 页面尺寸：Figure 1 为 32 × 13 cm，Figure 2 为 32 × 12.5 cm，Figure 3 为 32 × 18.5 cm。论文中按 \textwidth（约 16 cm）缩放 50%，所以 PPT 中文字不小于 12 pt。
