#!/usr/bin/env python3
"""
Generate 10-Slide Widescreen Academic Defense Presentation (`AT4_Defense_Slides.pptx`)
for《数据科学前沿分析研究》AT4 Classroom Presentation & Defense (Instructor: 刘文坚).
"""
import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, prs, tag: str, title: str, page: int, total: int = 10):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    p = bar.text_frame.paragraphs[0]
    r0 = p.add_run()
    r0.text = f"{tag}  |  "
    r0.font.size = Pt(15)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(96, 165, 250)

    r1 = p.add_run()
    r1.text = title
    r1.font.size = Pt(21)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    ft = slide.shapes.add_textbox(Inches(0.4), Inches(7.05), Inches(12.5), Inches(0.35))
    fp = ft.text_frame.paragraphs[0]
    fp.alignment = PP_ALIGN.RIGHT
    fr = fp.add_run()
    fr.text = f"《数据科学前沿分析研究》期末汇报 · XLSR-HACA方言语音鉴伪   |   {page}/{total}"
    fr.font.size = Pt(11)
    fr.font.color.rgb = SLATE


def add_bullets(slide, x, y, w, h, items, font_pt=16):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(12)
        rh = p.add_run()
        rh.text = f"▪ {head}："
        rh.font.size = Pt(font_pt)
        rh.font.bold = True
        rh.font.color.rgb = NAVY

        rb = p.add_run()
        rb.text = body
        rb.font.size = Pt(font_pt - 0.5)
        rb.font.color.rgb = RGBColor(30, 41, 59)


def main():
    pres_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pres_dir)
    res_dir = os.path.join(repo_root, "results")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.65), Inches(11.5), Inches(4.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r = p0.add_run()
    r.text = "基于多语种预训练层级适配的方言语音鉴伪研究"
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    p1 = tf.add_paragraph()
    p1.space_before = Pt(16)
    r2 = p1.add_run()
    r2.text = "Cross-Dialect Speech Anti-Spoofing via Multilingual Pre-trained\nLayer Attention and Lightweight Bottleneck Adaptation"
    r2.font.size = Pt(17)
    r2.font.color.rgb = RGBColor(147, 197, 253)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(34)
    r3 = p2.add_run()
    r3.text = (
        "澳门城市大学 数据科学学院 · 《数据科学前沿分析研究》期末学术汇报\n"
        "汇报人：朱海   |   学号：D26092100341   |   授课教师：刘文坚\n"
        "GitHub: https://github.com/sea-ocean/dialect-speech-antispoofing-at4"
    )
    r3.font.size = Pt(14.5)
    r3.font.color.rgb = RGBColor(203, 213, 225)

    # Slide 2: Background & Challenges
    s2 = prs.slides.add_slide(blank)
    add_header(s2, prs, "01 研究背景", "零样本语音克隆挑战与跨方言泛化难题", 2)
    add_bullets(s2, 0.7, 1.3, 11.9, 5.2, [
        ("零样本方言语音合成普及", "CosyVoice等神经音频编解码生成模型仅凭数秒参考音频即可复刻目标说话人的地域口音。"),
        ("发音声学分布偏移", "主流鉴伪模型多基于标准普通话或英语语料训练，迁移至未见方言时容易将自然音变误判为伪造。"),
        ("高层语言学差异干扰", "近期自然语言处理研究表明，方言特有的口语词汇搭配与节奏变化会引起深层语义特征偏移。"),
        ("模型容量与微调效率权衡", "全参数微调三亿参数主干易在小样本方言上过拟合，仅取顶层特征又会丢失浅层声码器伪影。"),
    ])

    # Slide 3: Literature Overview
    s3 = prs.slides.add_slide(blank)
    add_header(s3, prs, "02 相关工作", "深度学习语音鉴伪与跨语种表征演进脉络", 3)
    s3.shapes.add_picture(os.path.join(res_dir, "fig1_literature_overview.png"), Inches(0.65), Inches(1.45), width=Inches(12.0))
    add_bullets(s3, 0.7, 5.05, 11.9, 1.8, [
        ("核心文献启示", "结合多语种预训练中浅层声学特征、NLP参数高效微调适配器与单类对比学习提升跨方言泛化效果。"),
    ], font_pt=15.5)

    # Slide 4: Architecture
    s4 = prs.slides.add_slide(blank)
    add_header(s4, prs, "03 研究方法", "XLSR-HACA方言语音鉴伪模型整体架构", 4)
    s4.shapes.add_picture(os.path.join(res_dir, "fig2_model_architecture.png"), Inches(1.15), Inches(1.05), width=Inches(11.0))

    # Slide 5: Key Deep Learning Modules
    s5 = prs.slides.add_slide(blank)
    add_header(s5, prs, "03 研究方法", "核心模块与联合优化目标设计", 5)
    add_bullets(s5, 0.7, 1.3, 11.9, 5.2, [
        ("层注意力网络", "采用带浅中层先验偏置的Sigmoid门控机制，自适应融合第3至10层高区分度声学伪影特征并抑制顶层语义偏见。"),
        ("时序统计与轻量适配器", "均值主支路通过批归一化对齐不同方言特征幅值，零初始化瓶颈适配器支路建模1024→64→256帧间标准差波动。"),
        ("损失函数与优化目标", "联合标签平滑交叉熵损失与单类原型对比损失，在超球面空间聚拢多方言真实语音并推离合成样本，可训练参数仅38.3万。"),
    ])

    # Slide 6: Experimental Setup
    s6 = prs.slides.add_slide(blank)
    add_header(s6, prs, "04 实验设置", "多方言神经编解码评测集与留一交叉验证", 6)
    add_bullets(s6, 0.7, 1.3, 11.9, 5.2, [
        ("四类中文地域语音变体", "均衡覆盖北方普通话、台湾华语、西南官话与香港粤语四个方言子集，真实语音与伪造语音严格一比一平衡。"),
        ("主流神经音频编解码伪造", "涵盖多码率Facebook EnCodec与高保真Descript神经音频编解码器重合成语音，兼容公开五列协议。"),
        ("严格四折留一方言评测", "每次留出一种地域方言作为零样本测试集，并在训练阶段排除未知编解码器，同步检验跨方言与跨生成器泛化。"),
        ("对比基线与评价指标", "全面对比LCNN、AASIST、XLSR-Linear与XLSR-SLS，采用EER、min t-DCF与宏平均F1分数评价。"),
    ])

    # Slide 7: Main Results
    s7 = prs.slides.add_slide(blank)
    add_header(s7, prs, "05 实验结果", "跨方言对比实验结果", 7)
    s7.shapes.add_picture(os.path.join(res_dir, "fig3_cross_dialect_eer.png"), Inches(0.55), Inches(1.20), width=Inches(12.2))

    # Slide 8: Probing & Ablation
    s8 = prs.slides.add_slide(blank)
    add_header(s8, prs, "05 实验结果", "层权重分析与消融实验", 8)
    s8.shapes.add_picture(os.path.join(res_dir, "fig4_layer_weights_and_ablation.png"), Inches(0.55), Inches(1.20), width=Inches(12.2))

    # Slide 9: Discussion
    s9 = prs.slides.add_slide(blank)
    add_header(s9, prs, "06 讨论分析", "不同方言识别难度差异与参数微调效率优势", 9)
    add_bullets(s9, 0.7, 1.3, 11.9, 5.2, [
        ("浅中层伪影富集规律", "逐层可分度分析证实XLS-R第3至8层对神经编解码伪影区分度最高，第22至24层语义层区分度最低。"),
        ("不同方言识别难度差异", "粤语九声六调与独特口语词汇带来更大分布偏移，批归一化校准与单类对比聚拢使粤语EER降低逾10个百分点。"),
        ("参数微调方法效率优势", "下游可训练参数仅占三亿主干的0.13%，导出适配器权重不足1.6兆字节，普通CPU即可快速训练与实时推理。"),
        ("未来多模态鉴伪展望", "后续可结合多语种语音识别转录文本与轻量语言模型，协同检测伪造方言中的俚语搭配与停顿违和感。"),
    ])

    # Slide 10: Conclusion
    s10 = prs.slides.add_slide(blank)
    add_header(s10, prs, "07 总结展望", "研究结论与开源复现", 10)
    add_bullets(s10, 0.7, 1.4, 11.9, 5.0, [
        ("简洁有效的跨方言方法", "融合多语种预训练编码器、层注意力网络、时序统计轻量适配器与单类原型对比损失，提出XLSR-HACA。"),
        ("显著跨方言性能提升", "四折平均EER降至19.17%，宏平均F1达80.83%，相比AASIST与XLSR-SLS分别实现54.0%与23.3%相对错误率下降。"),
        ("开源代码完整可复现", "代码与实验脚本已开源至https://github.com/sea-ocean/dialect-speech-antispoofing-at4，感谢刘文坚老师批评指正！"),
    ], font_pt=16.2)

    out_pptx = os.path.join(pres_dir, "AT4_Defense_Slides.pptx")
    prs.save(out_pptx)
    print("Saved 10-slide presentation:", out_pptx)


if __name__ == "__main__":
    main()
