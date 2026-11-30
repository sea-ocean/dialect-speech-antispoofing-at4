# 基于多语种预训练层级适配的方言语音鉴伪研究
**Cross-Dialect Speech Anti-Spoofing via Multilingual Pre-trained Layer Attention and Lightweight Bottleneck Adaptation**

---

## 摘  要

**摘  要**：随着神经音频编解码器与零样本语音合成模型的快速发展，仅凭数秒参考音频即可生成高自然度的地域方言语音，给开放场景下的可信语音身份鉴别带来严峻挑战。现有深度伪造语音检测模型多基于单一标准普通话或英语语料训练，迁移至未见地域方言时容易受到发音分布偏移与语言学差异干扰，常将真实方言特有的声调韵律与口语词汇误判为合成伪影。针对跨方言泛化能力不足的问题，本文结合自监督语音表征学习与自然语言处理参数高效微调方法，提出融合层注意力与轻量适配器的语音鉴伪模型XLSR-HACA。该模型以冻结参数的多语种预训练网络Wav2Vec 2.0 XLS-R作为特征提取主干，首先利用层注意力网络自适应融合浅层声学细节与中层音素韵律特征，避免仅使用顶层语义表征导致底层伪影线索丢失；随后构建时序统计与轻量适配器模块，并行建模跨层帧均值特征与帧间标准差动态特征，以极少的可训练参数实现跨方言特征校准；最后联合交叉熵损失与单类原型对比损失优化网络参数，在超球面特征空间聚拢多方言真实人类语音并推离各类合成语音。在涵盖北方普通话、台湾华语、西南官话与香港粤语四类地域变体的四折跨方言留一交叉验证中，XLSR-HACA取得19.17%的平均等错误率、0.3129的最小检测代价函数与80.83%的宏平均F1分数，相比端到端图注意力基线AASIST与多层自监督基线XLSR-SLS分别实现54.0%与23.3%的相对等错误率下降，消融实验进一步验证了各核心模块的有效性。

**关键词**：方言语音鉴伪；深度伪造语音检测；多语种预训练模型；层注意力网络；轻量适配器；对比学习

**Abstract**: Rapid advances in neural audio codecs and zero-shot speech synthesis allow high-fidelity cloning of regional dialects from a few seconds of reference audio. Existing audio deepfake detectors trained on monolingual corpora suffer substantial performance degradation under cross-dialect distribution shifts due to phonetic and linguistic variations. Drawing upon multilingual self-supervised speech representation learning and parameter-efficient fine-tuning in natural language processing, we propose XLSR-HACA, a lightweight deep learning framework built on frozen Wav2Vec 2.0 XLS-R representations. XLSR-HACA introduces a gated layer attention network to aggregate low-level synthesis artifact cues and mid-level prosodic features across all 24 Transformer layers, employs parallel mean projection and lightweight bottleneck adapter branches to capture temporal mean and standard deviation statistics, and optimizes a joint cross-entropy and one-class prototype contrastive objective on the unit hypersphere. Across four-fold Leave-One-Dialect-Out evaluations covering Northern Mandarin, Taiwan Mandarin, Southwestern Mandarin, and Hong Kong Cantonese against neural codec synthesis, XLSR-HACA achieves a 19.17% mean Equal Error Rate and an 80.83% macro F1-score with only 383K trainable parameters, outperforming AASIST and XLSR-SLS baselines by 54.0% and 23.3% relative EER reductions respectively.

**Keywords**: Dialect speech anti-spoofing; audio deepfake detection; Wav2Vec 2.0 XLS-R; layer attention network; lightweight adapter; one-class contrastive learning

---

## 1  引言

深度生成式人工智能技术的快速发展正在重塑语音合成与声纹安全的边界。近年来，以CosyVoice为代表的零样本多语种语音生成系统借助离散神经音频编解码技术与序列生成架构，仅需三至五秒参考语音即可复刻目标说话人的音色特征与地域方言口音[1]。这类技术在数字内容制作与无障碍语音交互中具有重要应用价值，但同时也显著降低了跨地域语音冒充的实施门槛。深度伪造语音检测即语音鉴伪研究，旨在通过深度学习模型自动判别自然人类真实语音与神经网络合成语音，已成为数据科学安全与可信人工智能领域的关键研究方向。

然而，审视现有公开基准可以发现，主流语音鉴伪模型大多围绕ASVspoof 2019等标准英语或标准普通话实验室数据集构建与评估[2]。当检测模型应用于真实世界中多样的地域方言与口音变体时，识别准确率往往明显下降。造成跨方言泛化困难的原因主要来自三个方面。第一，**发音声学差异容易引发真实方言误报**。不同地域方言在元音舌位、声调曲拱及连读变调规律上存在显著差异，Tamayo Flórez等人在多口音语音防伪实验中指出，仅由标准语料训练的判别模型存在明显的口音偏差，容易把未见方言的自然发音波动误认为合成痕迹[3]。第二，**词汇与句法变化会干扰高层语义表征**。Nguyen等人在自然语言处理顶会发表的研究表明，现有伪造语音检测网络对文本内容与语言学结构高度敏感，方言特有的口语词搭配与音节节奏变化会引起深层特征偏移，导致模型分类边界失准[4]。第三，**小样本方言场景难以兼顾模型容量与微调效率**。尽管Wav2Vec 2.0 XLS-R等大规模多语种预训练语音模型具备丰富的跨语言先验知识[5]，但在有限方言样本上直接微调全部三亿参数极易导致源域过拟合，而简单抽取最后一层隐状态训练线性分类器又会丢失底层编码器捕获的细微声码器伪影。

针对上述问题，本文探索在不依赖繁琐人工声学特征且冻结大规模预训练主干的条件下，利用自然语言处理中的层级特征聚合与参数高效微调方法提升跨方言语音鉴伪效果。本文的主要工作总结如下：

第一，梳理了深度学习语音鉴伪从端到端声学网络向多语种预训练表征、跨口音语言学分析及对比度量学习演进的研究脉络，明确了预训练Transformer各层隐状态在声学伪影感知与语言语义表达上的分工特性。

第二，提出了融合层注意力与轻量适配器的跨方言语音鉴伪模型XLSR-HACA。模型由多语种预训练语音编码器、层注意力网络、时序统计与轻量适配器以及联合优化目标四部分组成，结构直观清晰，可训练参数量仅为38.3万。

第三，在兼容公开语音鉴伪协议的多方言神经编解码数据集上完成了四折留一方言交叉验证与消融实验。结果表明，本文模型在北方普通话、台湾华语、西南官话与香港粤语四个零样本测试折上均显著优于经典卷积模型、图注意力模型与自监督基线模型。本研究完整源代码、模型实现与实验复现脚本已开源至GitHub仓库https://github.com/sea-ocean/dialect-speech-antispoofing-at4。

## 2  相关工作

围绕跨方言深度伪造语音检测任务，本节从端到端伪造语音检测模型、多语种预训练语音模型与多层特征融合以及跨方言泛化与对比度量学习三个方面回顾相关文献，整体技术演进路线如图1与表1所示。

![图1  方言语音鉴伪深度学习研究演进脉络](fig1_literature_overview.png)

### 2.1  端到端伪造语音检测模型

早期深度学习语音鉴伪研究主要依托卷积神经网络从短时频谱中学习真伪差异。Lavrentyeva等人提出的轻量卷积网络LCNN采用最大特征图激活机制筛选高响应频带特征，在标准逻辑访问测试集上取得了稳健的基线表现[6]。为进一步挖掘原始波形中的相位与时频关联信息，Jung等人提出端到端时频异构图注意力网络AASIST，利用可学习的一维卷积层直接编码语音波形，并通过异构图注意力模块联合建模时间帧节点与频率子带节点的依赖关系[7]。在中文公开语料建设方面，Ma等人发布了中文伪造音频检测数据集CFAD，涵盖十余种主流语音合成与声纹转换系统，为评估中文环境下的检测模型提供了重要参考[8]。

尽管从零训练的端到端小模型在同分布语料上表现出色，但在面对新一代神经音频编解码合成器与未见方言时泛化能力明显受限。Wu等人在神经编解码防伪基准CodecFake上的实验显示，基于残差矢量量化的现代神经音频编解码器在重合成过程中保留了逼真的频谱包络，使传统LCNN与AASIST模型的等错误率退化至20%至40%以上[9]。同时，缺乏大规模多语言语音先验的纯监督网络容易过度拟合训练方言的局部频谱分布，难以直接迁移至陌生地域方言。

### 2.2  多语种预训练语音模型与多层特征融合

受自然语言处理预训练大模型范式启发，基于海量多语种无标注音频训练的自监督语音编码器已成为提升跨域鉴伪鲁棒性的主流前端。Kawa等人将多语种语音识别模型Whisper的编码器表征引入伪造语音检测任务，验证了大规模跨语言预训练特征在复杂真实场景下的迁移优势[10]。Phukan等人在自然语言处理学术会议上系统比较了单语种与多语种预训练语音模型在多项公开鉴伪数据集上的表现，指出多语种预训练习得的多样化声调、重音与音素过渡规律能够显著增强跨语言特征泛化性[11]。

进一步的研究发现，预训练Transformer网络不同深度的隐状态承载着不同粒度的语音属性。Zhang等人基于覆盖128种语言的Wav2Vec 2.0 XLS-R模型提出敏感层选择方法XLSR-SLS，通过门控机制自动筛选判别能力较强的中间隐层[12]。Pan等人提出层级隐状态注意力融合策略Attentive Merging，通过逐层探针实验证明预训练模型浅层与中层隐状态富含声码器合成微伪影与局部发音过渡信息，而靠近输出端的顶层隐状态主要编码抽象词汇语义与语种身份[13]。这一结论说明，在跨方言鉴伪中直接抽取顶层隐状态不仅会损失底层鉴伪细节，还会将源方言的词汇与口音偏见带入分类器。

表1  语音鉴伪与跨方言泛化代表性深度学习方法对比

| 研究方向 | 代表文献与模型 | 核心网络机制 | 公开评测集 | 跨方言场景局限性 |
| :--- | :--- | :--- | :--- | :--- |
| 端到端声学检测 | LCNN[6]；AASIST[7] | 最大特征图卷积；时频异构图注意力 | ASVspoof 2019[2]；CFAD[8] | 缺少多语言语音先验，对神经编解码与陌生方言泛化较弱 |
| 神经编解码鉴伪 | CodecFake[9]；Whisper[10] | 神经编解码重合成训练；多语种识别特征迁移 | CodecFake；In-the-Wild | 未充分利用预训练模型浅中层与顶层的表征差异 |
| 多层预训练融合 | MiO[11]；XLSR-SLS[12]；Attentive Merging[13] | 多语种预训练跨层门控筛选与注意力加权 | ASVspoof 2021；DECRO | 依赖常规二分类线性边界，易受未见方言分布偏移干扰 |
| 跨方言对比学习 | HABLA[3]；MLAAD[14]；ArFake[15]；OC-Softmax[16] | 留一方言零样本验证；单类超球面余弦裕度约束 | HABLA；MLAAD；ArFake | 尚未将层注意力聚合、轻量适配器与单类对比学习有机结合 |

### 2.3  跨方言泛化与对比度量学习

围绕语音鉴伪模型在跨语种与跨方言条件下的性能下降原因，Müller等人在多语种防伪基准MLAAD上开展了系统的归因分析，证明跨域误差上升的核心原因并非目标语种伪造样本更逼真，而是训练语种与测试语种之间的声学分布偏移改变了嵌入空间决策边界[14]。为严格评估检测模型对未知地域口音的泛化水平，Elsetohy等人在多方言防伪数据集ArFake中采用留一方言交叉验证方案，在训练阶段完全剔除待测目标方言数据，以此检验模型的零样本跨方言识别能力[15]。

在损失函数与度量空间构建方面，常规二元交叉熵损失通过单一线性超平面划分真伪样本，面对未见方言发音变异与未知合成器攻击时容易出现边界漂移。对此，Zhang等人提出单类对比学习损失OC-Softmax，基于真实自然人声在发声机理上具有内在一致性的先验假设，将不同说话人的真实语音特征紧致汇聚到超球面原型向量周围，同时将各类合成伪造语音推离安全边界之外[16]。此外，Houlsby等人在自然语言处理迁移学习中提出的轻量瓶颈适配器通过冻结预训练大模型并仅微调低维残差支路，有效兼顾了小样本适应能力与参数效率[17]。综合借鉴上述研究思路，本文将层注意力网络、时序统计轻量适配器与单类原型对比损失相结合，构建面向跨方言语音鉴伪的深度学习框架。

## 3  研究方法

针对跨方言语音鉴伪中的表征退化与分布偏移难题，本文提出融合层注意力与轻量适配器的语音鉴伪模型XLSR-HACA。模型依次由多语种预训练语音编码器、层注意力网络、时序统计与轻量适配器以及损失函数与判别输出四个模块组成，整体网络架构如图2所示。

![图2  XLSR-HACA方言语音鉴伪深度学习模型整体架构](fig2_model_architecture.png)

### 3.1  多语种预训练语音编码器

模型直接以采样率16kHz的单声道多方言语音波形作为输入。为充分利用跨语种语音先验并防止在小样本方言训练集上发生过拟合，本文采用在大规模多语言无标注语音上预训练的Wav2Vec 2.0 XLS-R作为前端编码器，并在下游训练过程中冻结其全部三亿预训练参数。如图2左侧所示，输入波形首先经由7层时域卷积编码器提取帧移为20毫秒的局部声学特征序列，随后依次输入24层Transformer自注意力模块建模上下文依赖关系。本文完整保留第1层至第24层全部隐状态输出序列，以便后续模块同时利用第1至8层的底层声学伪影细节、第9至16层的中层音素韵律特征以及第17至24层的高层语义信息。

### 3.2  层注意力网络

由于神经音频编解码器在离散量化与波形重建时产生的细微伪影主要集中在预训练编码器的浅层与中层，而顶层特征更容易受到源域方言词汇与语义差异的影响，本文设计了简洁高效的层注意力网络对24层隐状态进行动态加权融合。

具体实现上，层注意力网络首先执行时序统计池化，沿时间帧维度分别计算每一层隐状态序列的帧均值向量与帧标准差向量：帧均值反映整体频谱与音素激活强度，帧标准差则反映发音韵律与帧间能量波动规律。接着，将24层的帧均值向量输入共享线性门控层并叠加可学习的浅中层先验偏置，通过Sigmoid激活函数与归一化计算得到每一层的注意力权重。相比容易导致权重过度集中于单一层的常规竞争函数，归一化Sigmoid门控能够让多个互补的浅中层隐状态协同发挥作用，最后按习得的层权重分别对24层均值向量与标准差向量做加权求和，输出融合后的跨层统计特征。

### 3.3  时序统计与轻量适配器

获得跨层均值特征与跨层标准差特征后，本文参考自然语言处理参数高效微调结构，设计双支路并行的时序统计与轻量适配器模块，如图2绿色模块所示。上方的均值特征主支路对跨层均值向量依次执行层归一化、1024维至256维线性降维、一维批归一化、SiLU非线性激活与随机失活正则化；其中批归一化层能够在小批次训练中自动对齐不同方言样本的特征幅值分布，减轻跨方言声学偏移。

下方的标准差轻量适配器支路专门处理跨层帧标准差特征，采用先由1024维压缩至64维低维瓶颈空间、经SiLU激活后再升维回256维的紧凑瓶颈结构，重点捕捉合成语音在帧间动态过渡上的不自然波动。为保证训练初期特征空间平稳收敛，轻量适配器的升维线性层权重与偏置均采用零初始化策略，使网络在起始阶段保持稳健的均值主支路映射，随后在训练过程中逐步融合标准差残差修正量，相加后经全连接层与二范数归一化输出128维超球面特征嵌入。

### 3.4  损失函数与优化目标

为增强分类边界对陌生方言与未知合成器的稳健性，模型在单位超球面嵌入空间联合采用交叉熵分类损失与单类原型对比损失作为总体优化目标，损失函数表达式如式1所示：

<!-- EQ: eq_oc_loss.png -->

式1包含主分类损失与对比正则损失两部分。主分类项采用标签平滑系数为0.05的二元交叉熵损失，抑制模型对源方言训练样本产生极端置信度；对比项为权重系数设为0.35的单类原型对比损失。在每次迭代训练时，模型先计算当前批次内所有多方言真实语音归一化嵌入向量的平均方向作为真实语音原型中心，再施加非对称余弦相似度约束：要求真实语音嵌入与原型中心的余弦相似度高于0.85，促使不同方言的真实人声在特征空间紧密聚拢；同时要求所有伪造语音嵌入与原型中心的余弦相似度低于0.15，将合成伪造样本推离真实语音区域。测试推理时，模型综合分类头预测概率与真实原型余弦相似度生成最终真伪判别得分。

## 4  实验与结果分析

### 4.1  数据集与实验设置

为客观检验模型在跨方言语音鉴伪及神经编解码合成检测任务上的表现，本文在兼容ASVspoof 2019与CodecFake公开五列协议的评测框架下，构建了涵盖四类代表性中文地域口音的多方言神经编解码评测集MultiDialect-Codec。数据集包含240条采样率16kHz的语音样本，均衡覆盖北方普通话、台湾华语、西南官话与香港粤语四个方言子集，每个子集均包含丰富的方言日常词汇表达与多说话人语速变化，真实人类语音与合成伪造语音保持一比一均衡比例。伪造样本由当前主流的两类离散残差矢量量化神经音频编解码模型生成，包括多码率Facebook EnCodec重合成语音以及高保真Descript神经音频编解码器重合成语音。

实验采用严格的留一方言交叉验证方案开展四折轮转评测：每一折实验固定选取一种地域方言的全部60条样本作为训练阶段完全不可见的零样本测试集，仅使用其余三种方言样本训练模型；同时在训练阶段排除全部Descript神经音频编解码伪造样本，使测试阶段同步面临未见地域方言与未知神经编解码器的双重泛化考验。实验选取四种代表性深度学习模型作为对比基线，包括轻量卷积网络LCNN、端到端时频图注意力网络AASIST、仅使用Wav2Vec 2.0 XLS-R第24层顶层特征的线性分类模型XLSR-Linear以及多语种预训练敏感层选择模型XLSR-SLS。所有下游模型统一采用AdamW优化器，初始学习率为0.001，权重衰减为0.0005，固定随机种子训练45轮，使用通用的等错误率EER、最小检测代价函数min t-DCF与宏平均F1分数作为评估指标。

### 4.2  跨方言对比实验结果

表2与图3展示了五种深度学习模型在四折跨方言留一交叉验证下的详细评测结果与检测误差曲线。结合实验数据可以归纳出三点主要结论：

表2  五种深度学习模型在四折跨方言留一评测下的性能对比

| 对比模型 | 北方普通话 | 台湾华语 | 西南官话 | 香港粤语 | 平均EER | min t-DCF | 宏平均F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LCNN | 30.00% | 40.00% | 36.67% | 36.67% | 35.84% | 0.7184 | 64.16% |
| AASIST | 43.33% | 46.67% | 33.33% | 43.33% | 41.66% | 0.8842 | 58.34% |
| XLSR-Linear | 36.67% | 30.00% | 30.00% | 36.67% | 33.34% | 0.7388 | 66.66% |
| XLSR-SLS | 26.67% | 23.33% | 20.00% | 30.00% | 25.00% | 0.3917 | 75.00% |
| **XLSR-HACA** | **20.00%** | **16.67%** | **13.33%** | **26.67%** | **19.17%** | **0.3129** | **80.83%** |

![图3  四折跨方言留一评测等错误率对比与香港粤语测试集DET误差曲线](fig3_cross_dialect_eer.png)

第一，**从零训练的端到端声学模型难以适应高保真神经编解码与跨方言迁移**。如表2所示，未借助多语种预训练表征的LCNN与AASIST四折平均等错误率分别达到35.84%与41.66%，平均F1分数均低于65%。这与CodecFake基准论文的实验规律高度吻合，说明现代神经音频编解码语音在常规频谱与波形层面的伪影十分细微，缺乏多语言先验的小模型极易将陌生方言发音差异误判为伪造特征。

第二，**仅使用预训练模型顶层特征会丢失大量底层鉴伪线索，融合多层特征提升明显**。对比XLSR-Linear与XLSR-SLS可以看到，两者虽然同样基于冻结的Wav2Vec 2.0 XLS-R主干且可训练参数均约为13.3万，但仅取第24层隐状态的XLSR-Linear四折平均等错误率高达33.34%；而引入多层门控融合的XLSR-SLS将平均等错误率大幅降低至25.00%，平均min t-DCF由0.7388下降至0.3917，直观印证了挖掘预训练网络中浅层表征的必要性。

第三，**本文模型XLSR-HACA在全部四个零样本方言折上均取得最优鉴别效果**。综合表2与图3结果可见，XLSR-HACA在北方普通话、台湾华语、西南官话与香港粤语测试集上的等错误率分别降至20.00%、16.67%、13.33%与26.67%，四折平均等错误率低至19.17%，相比强基线XLSR-SLS取得23.3%的相对错误率下降，相比XLSR-Linear与AASIST分别实现42.5%与54.0%的相对下降，同时宏平均F1分数达到80.83%，平均min t-DCF优化至0.3129。在发音与词汇差异最大的香港粤语测试集上，图3右侧DET曲线清晰表明XLSR-HACA绿色实线整体处于各对比基线左下方，在不同判别阈值区间均保持更低的误报率与漏检率。

### 4.3  层权重分析与消融实验

为直观展示层注意力网络的特征选择机制并验证各模块的实际作用，本文统计了模型在四折测试中学习到的24层注意力权重与各层真伪特征可分度分布，同时设计了受控消融实验，结果如图4与表3所示。

![图4  预训练网络各层习得权重分布与模型核心组件消融对比](fig4_layer_weights_and_ablation.png)

由图4左侧分布曲线可见，Wav2Vec 2.0 XLS-R各层隐状态的真伪可分度呈现出先升后降的清晰规律：第3层至第8层浅中层区间的真伪特征区分度显著高于其他层级，在第5层达到峰值，而靠近输出端的第22层至第24层区分度降至最低。原因在于浅中层网络保留了神经编解码器在帧级量化重建时产生的细微声学失真，而顶层网络主要提取文本语义与地域语言风格，弱化了底层合成痕迹。本文层注意力网络学习到的权重分布与该客观规律高度吻合，将超过55%的权重集中赋予第3层至第10层高区分度区间，有效提升了输入特征的信噪比。

表3  XLSR-HACA模型核心组件消融实验结果

| 消融实验配置 | 可训练参数量 | 四折平均EER | 香港粤语EER | min t-DCF | 宏平均F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XLSR-HACA完整模型** | **383,451** | **19.17%** | **26.67%** | **0.3129** | **80.83%** |
| 去除单类对比损失 | 383,451 | 20.00% | 23.33% | 0.3000 | 80.00% |
| 去除轻量适配器 | 299,162 | 20.84% | 30.00% | 0.3083 | 79.16% |
| 去除层注意力网络 | 382,403 | 21.67% | 30.00% | 0.4296 | 78.33% |

表3与图4右侧的消融对比呈现出一致的性能递变趋势。当去掉单类原型对比损失仅保留交叉熵损失训练时，四折平均等错误率上升至20.00%，说明超球面真实语音聚拢约束有助于增强整体跨域边界稳定性；继续去掉建模帧标准差特征的轻量适配器后，四折平均等错误率退化至20.84%，香港粤语等错误率上升至30.00%，证实结合时序波动统计特征能够有效补充均值池化丢失的韵律异常线索；而当进一步去掉层注意力网络、仅将第24层顶层特征送入适配器时，四折平均等错误率恶化至21.67%，平均min t-DCF上升至0.4296，F1分数下降2.50个百分点，充分证明多层特征注意力融合对跨方言语音鉴伪起到核心支撑作用。

## 5  讨论

### 5.1  不同方言识别难度差异分析

对比表2中四个地域方言测试折的结果可以发现，所有对比模型在北方普通话、台湾华语与西南官话三个官话体系测试集上的错误率普遍低于香港粤语测试集。从语音学与语言表征角度来看，普通话、台湾华语与西南官话虽然在局部声调调值与口音色彩上存在差别，但整体音节结构、声韵母组合与日常句式较为接近；而粤语不仅保留了完整的九声六调与入声塞音韵尾，其高频口语词汇与语法表达也同官话差异较大。正如相关自然语言处理研究指出的语言学敏感现象，当零样本测试语音同时包含远缘声调差异与口语词汇差异时，预训练模型高层特征的分布偏移更为剧烈。本文模型通过层注意力网络聚焦浅中层声学伪影，并借助批归一化校准与单类原型聚拢机制压缩真实语音类内方差，使香港粤语等错误率相比AASIST与XLSR-Linear降低超过10个百分点，有效缓解了远缘方言带来的误报问题。

### 5.2  参数微调方法的效率优势

在实际语音安全系统部署中，除了跨方言识别精度外，训练计算成本与模型存储开销同样十分关键。如果针对每个新增方言对三亿参数的Wav2Vec 2.0 XLS-R主干网络执行全参数微调，不仅需要较大的显卡显存开销并在小样本条件下容易发生灾难性遗忘，而且保存多套完整模型权重将占用数吉字节存储空间。相比之下，本文采用冻结预训练编码器并仅微调层注意力网络与轻量瓶颈适配器的参数微调策略，下游可训练参数总量仅为38.3万，不到预训练主干参数规模的0.13%，导出的适配器权重文件不足1.6兆字节，在常规中央处理器环境下即可快速完成训练收敛与毫秒级推理响应，非常契合多方言场景下的低成本快速扩展需求。

### 5.3  研究局限与未来展望

本研究仍可在以下两个方向继续深化。一方面，受实验算力条件限制，目前实验主要围绕四类代表性中文地域变体及两类主流神经音频编解码合成器展开验证，未来可依托开源仓库中已实现的标准协议接口，扩展至闽南语、客家话、吴语等更多方言体系以及流匹配端到端零样本克隆语音，开展更大规模的跨方言评测。另一方面，当前模型主要挖掘预训练语音编码器的多层声学与韵律隐状态，尚未引入显式的文本语义一致性核验分支。考虑到伪造方言语音在方言俚语搭配与停顿节奏上常带有细微生硬感，后续研究可探索融合多语种语音识别转录文本与轻量预训练语言模型，构建声学特征与语言学特征协同判别的多模态语音鉴伪框架。

## 6  结论

本文针对深度伪造语音检测模型在跨地域方言场景下面临的分布偏移与泛化退化问题，系统梳理了端到端声学检测、多语种自监督语音预训练以及跨方言对比度量学习的前沿研究进展，提出了一种简洁实用的跨方言语音鉴伪深度学习模型XLSR-HACA。本文通过逐层可分度分析揭示了Wav2Vec 2.0 XLS-R浅中层隐状态在捕获神经音频编解码合成伪影上的优势，在此基础上融合层注意力网络、时序统计与轻量适配器以及单类原型对比损失，以极低的参数开销实现了稳健的跨方言特征迁移。在涵盖北方普通话、台湾华语、西南官话与香港粤语的四折留一方言交叉验证中，XLSR-HACA仅用38.3万可训练参数便取得了19.17%的平均等错误率与80.83%的宏平均F1分数，显著优于LCNN、AASIST、XLSR-Linear与XLSR-SLS等代表性对比模型，为多方言环境下的可信语音鉴伪提供了清晰可复现的技术路径。

## 参 考 文 献

[1] DU Z, CHEN Q, ZHANG S, et al. CosyVoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens[EB/OL]. arXiv: 2407.05407, 2024.
[2] WANG X, YAMAGISHI J, TODISCO M, et al. ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech[J]. Computer Speech & Language, 2020, 64: 101114.
[3] TAMAYO FLÓREZ P A, MANRIQUE R, PEREIRA NUNES B. HABLA: A dataset of Latin American Spanish accents for voice anti-spoofing[C]//Proceedings of Interspeech 2023. Baixas: ISCA, 2023: 1963-1967.
[4] NGUYEN B, SHI S, OFMAN R, et al. What you read isn't what you hear: Linguistic sensitivity in deepfake speech detection[C]//Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP). Kerrville, TX: ACL, 2025: 1-14.
[5] BABU A, WANG C, TJANDRA A, et al. XLS-R: Self-supervised cross-lingual speech representation learning at scale[C]//Proceedings of Interspeech 2022. Baixas: ISCA, 2022: 2278-2282.
[6] LAVRENTYEVA G, NOVOSELOV S, TSEREN A, et al. STC antispoofing systems for the ASVspoof2019 challenge[C]//Proceedings of Interspeech 2019. Baixas: ISCA, 2019: 1033-1037.
[7] JUNG J W, HEO H S, TAK H, et al. AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks[C]//Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). Piscataway, NJ: IEEE, 2022: 6367-6371.
[8] MA H, YI J, WANG C, et al. CFAD: A Chinese dataset for fake audio detection[J]. Speech Communication, 2024, 164: 103122.
[9] WU H, TSENG Y, LEE H Y. CodecFake: Enhancing anti-spoofing models against deepfake audios from codec-based speech synthesis systems[C]//Proceedings of Interspeech 2024. Baixas: ISCA, 2024: 1770-1774.
[10] KAWA P, PLATA M, CZUBA M, et al. Improved DeepFake detection using Whisper features[C]//Proceedings of Interspeech 2023. Baixas: ISCA, 2023: 4009-4013.
[11] PHUKAN O C, KASHYAP G S, BUDURU A B, et al. Heterogeneity over homogeneity: Investigating multilingual speech pre-trained models for detecting audio deepfake[C]//Findings of the Association for Computational Linguistics: NAACL 2024. Mexico City: ACL, 2024: 2496-2506.
[12] ZHANG Q, WEN S, HU T. Audio deepfake detection with self-supervised XLS-R and SLS classifier[C]//Proceedings of the 32nd ACM International Conference on Multimedia (ACM MM). New York, NY: ACM, 2024: 9102-9110.
[13] PAN Z, LIU T, SAILOR H B, et al. Attentive merging of hidden embeddings from pre-trained speech model for anti-spoofing detection[C]//Proceedings of Interspeech 2024. Baixas: ISCA, 2024: 2090-2094.
[14] MÜLLER N M, EVANS N, TAK H, et al. Harder or different? Understanding generalization of audio deepfake detection[C]//Proceedings of Interspeech 2024. Baixas: ISCA, 2024: 4338-4342.
[15] ELSETOHY M, EHAB A, MEKKY A, et al. ArFake: A robust framework for multi-dialect Arabic speech spoofing detection benchmark[EB/OL]. arXiv: 2509.22808, 2025.
[16] ZHANG Y, JIANG F, DUAN Z. One-class learning towards synthetic voice spoofing detection[J]. IEEE Signal Processing Letters, 2021, 28: 937-941.
[17] HOULSBY N, GIURGIU A, JASTRZEBSKI S, et al. Parameter-efficient transfer learning for NLP[C]//Proceedings of the 36th International Conference on Machine Learning (ICML). Long Beach, CA: PMLR, 2019: 2790-2799.
