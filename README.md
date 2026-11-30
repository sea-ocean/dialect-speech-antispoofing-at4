# 基于多语种预训练层级适配的方言语音鉴伪研究
**Cross-Dialect Speech Anti-Spoofing via Multilingual Pre-trained Layer Attention and Lightweight Bottleneck Adaptation**

> **《数据科学前沿分析研究》AT4期末整合报告与开源代码仓库**
> - **作者信息**：朱海 | 学号：`D26092100341` | 澳门城市大学 数据科学学院 | `d26092100341@cityu.edu.mo`
> - **授课教师**：刘文坚
> - **GitHub仓库**：https://github.com/sea-ocean/dialect-speech-antispoofing-at4
> - **双轨交付物**：正式论文PDF（[`paper.pdf`](paper.pdf)）+ 澳门城市大学模版可编辑Word报告（[`paper.docx`](paper.docx)）+ 完整可复现深度学习代码库

本仓库围绕数据科学前沿领域的**跨方言深度伪造语音检测**问题，结合多语种自监督语音预训练模型**Wav2Vec 2.0 XLS-R**与自然语言处理参数高效微调方法，提出结构简洁、参数高效的跨方言语音鉴伪模型**XLSR-HACA**。模型由**多语种预训练语音编码器**、**层注意力网络**、**时序统计与轻量适配器**以及**单类原型对比损失与交叉熵联合优化目标**组成，仅用38.3万可训练参数便在四折留一方言交叉验证中取得**19.17%**的平均等错误率与**80.83%**的宏平均F1分数。

---

## 仓库目录结构

```text
dialect-speech-antispoofing-at4/
├── README.md                  # 项目说明、模型结构、环境配置与复现步骤
├── requirements.txt           # Python深度学习依赖声明
├── src/                       # 核心深度学习源代码
│   ├── __init__.py
│   ├── dataset.py             # 公开协议加载器与多方言神经编解码评测集特征提取
│   ├── models.py              # LCNN、AASIST、XLSR-Linear、XLSR-SLS与本文XLSR-HACA模型
│   ├── metrics.py             # 通用评价指标：EER、min t-DCF与宏平均F1分数
│   └── run_experiments.py     # 四折留一方言交叉验证主实验与组件消融评测脚本
├── results/                   # 实验定量结果JSON与全部大字号科研图表
│   ├── lodo_4fold_summary.json
│   ├── ablation_results.json
│   ├── layer_analysis_and_det.json
│   ├── fig1_literature_overview.png
│   ├── fig2_model_architecture.png
│   ├── fig3_cross_dialect_eer.png
│   └── fig4_layer_weights_and_ablation.png
├── paper.pdf                  # 正式排版学术论文PDF（含澳城大封面+8页正文，共9页）
├── paper.docx                 # 澳门城市大学模版可编辑Word报告
├── paper/                     # 论文源码、公式与图表渲染脚本及自动化编译校验工具
├── tests/                     # 模型前向反向梯度与评价指标单元测试
└── presentation/              # 课堂展示与答辩材料（10页PPTX+汇报讲稿与问答要点）
```

---

## 环境配置与运行步骤

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行单元测试
```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

### 3. 运行四折跨方言留一验证与消融实验
```bash
PYTHONPATH=. python src/run_experiments.py --per_dialect 60 --seed 42
python paper/render_clean_diagrams.py
```

### 4. 编译Word报告（`paper.docx`）、论文（`paper.pdf`）与答辩幻灯片
```bash
python paper/render_equations.py
python paper/build_docx_and_pdf.py
python presentation/build_slides.py
```

---

## 四折跨方言留一评测核心实验结果

| 对比模型 | 北方普通话 | 台湾华语 | 西南官话 | 香港粤语 | 平均EER↓ | min t-DCF↓ | 宏平均F1↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LCNN | 30.00% | 40.00% | 36.67% | 36.67% | 35.84% | 0.7184 | 64.16% |
| AASIST | 43.33% | 46.67% | 33.33% | 43.33% | 41.66% | 0.8842 | 58.34% |
| XLSR-Linear | 36.67% | 30.00% | 30.00% | 36.67% | 33.34% | 0.7388 | 66.66% |
| XLSR-SLS | 26.67% | 23.33% | 20.00% | 30.00% | 25.00% | 0.3917 | 75.00% |
| **XLSR-HACA** | **20.00%** | **16.67%** | **13.33%** | **26.67%** | **19.17%** | **0.3129** | **80.83%** |
