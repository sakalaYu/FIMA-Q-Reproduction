"""Fill the retained university form; preserve all package parts except document.xml."""
from pathlib import Path
import copy, hashlib, json, zipfile
from lxml import etree as E

HERE = Path(__file__).resolve().parent
REF = HERE / 'reference.docx'
OUT = HERE / 'proposal_yumengfan.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}
def q(x): return '{'+W+'}'+x
with zipfile.ZipFile(REF) as z:
    original = {n:z.read(n) for n in z.namelist()}
doc = E.fromstring(original['word/document.xml'])
body = doc.find('w:body',NS)
paras = body.findall('w:p',NS)
tables = body.findall('w:tbl',NS)
def text(p): return ''.join(p.itertext())
def set_text(p, value):
    runs = p.findall('w:r',NS)
    template = copy.deepcopy(runs[0].find('w:rPr',NS)) if runs else None
    for child in list(p):
        if child.tag != q('pPr'): p.remove(child)
    run = E.SubElement(p,q('r'))
    if template is not None: run.append(template)
    for i,line in enumerate(value.split('\n')):
        if i: E.SubElement(run,q('br'))
        t=E.SubElement(run,q('t'));t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=line
def fill_cell(cell, lines):
    pattern = copy.deepcopy(cell.find('w:p',NS))
    # Keep the source heading and derive body typography from its 12-pt Song type.
    for old in list(cell):
        if old.tag != q('tcPr'): cell.remove(old)
    for line in lines:
        p=copy.deepcopy(pattern);set_text(p,line)
        pr=p.find('w:pPr',NS)
        if pr is None: pr=E.SubElement(p,q('pPr'))
        for key in ('keepNext','keepLines','pageBreakBefore'):
            for x in pr.findall('w:'+key,NS):pr.remove(x)
        jc=pr.find('w:jc',NS)
        if jc is not None:pr.remove(jc)
        sp=pr.find('w:spacing',NS)
        if sp is None:sp=E.SubElement(pr,q('spacing'))
        sp.set(q('before'),'0');sp.set(q('after'),'60');sp.set(q('line'),'300');sp.set(q('lineRule'),'auto')
        for rpr in p.findall('w:r/w:rPr',NS):
            for b in rpr.findall('w:b',NS):rpr.remove(b)
        if len(line)<55 and (line.startswith(('一、','二、','三、','四、','五、','六、','（一）','（二）','（三）','（四）','（五）','主要参考文献'))):
            for run in p.findall('w:r',NS):
                rp=run.find('w:rPr',NS)
                if rp is None:rp=E.SubElement(run,q('rPr'))
                E.SubElement(rp,q('b'))
        cell.append(p)
    row=cell.getparent()
    rp=row.find('w:trPr',NS)
    if rp is not None:
        for x in list(rp):
            if x.tag in (q('cantSplit'),q('trHeight')):rp.remove(x)
def cell(t,r,c):return tables[t].findall('w:tr',NS)[r].findall('w:tc',NS)[c]

title='面向低比特视觉Transformer的激活分布优化与自适应重建预算研究'
cover={2:'\t攻读学位级别： □博士        ☑硕士',3:'\t培养方式： ☑全日制      □非全日制',
4:'\t专业学位类别及领域： 软件工程',5:'\t学        院： 软件学院',6:'\t学        号： 202522090615',
7:'\t姓        名： 于梦凡',8:'\t论文题目： '+title,9:'\t校内指导教师： 许毅',11:'\t填表日期： 2026 年 12 月 8 日'}
cover[8]='\t论文题目： 面向低比特视觉Transformer的\n\t　　　　　激活分布优化与自适应重建预算研究'
for i,v in cover.items():set_text(paras[i],v)
# Research type/source remain unselected for the advisor to confirm.

content=[
'学位论文的研究目标、研究内容及拟解决的关键性问题（可续页）',
'一、研究目标',
'面向视觉Transformer（Vision Transformer，ViT）在有限算力和存储条件下的部署需求，研究权重与激活均为3比特（W3A3）的训练后量化方法。以最小二乘（Least Squares，LS）曲率指导的逐块重建为基座，结合逐头Hadamard正交变换与ReLU多层感知机重建，分析激活分布处理和曲率重建的互补性；进一步研究固定总更新预算下的模块自适应分配，形成可复现的量化与评估软件流程。W4A4作为扩展验证设置。',
'目标是在相同校准数据、位宽和明确核算的计算成本下，改善精度与离线量化成本的权衡，并揭示候选策略有效或失效的条件。研究不以必须超过所有公开方法为前提；是否取得稳定增益以多种子、跨模型及成本对照结果为准。',
'二、研究内容',
'（一）统一量化基线与分布优化。基于FIMA-Q代码框架建立LS曲率重建基线，固定预训练权重、128张初始化图与1024张重建图、数据增强、量化粒度、QDrop/AdaRound设置与评测流程。研究逐头QK/VO Hadamard变换和GELU到ReLU的MLP重建（MR），通过原LS、LS加旋转、LS加MR、LS加旋转与MR四组消融分析模块贡献。',
'（二）残差驱动的MR预算分配。以12个Transformer块为原型，每块先执行1000次MR更新，利用校准留出图上的A3模拟输出归一化误差描述短程重建难度。按残差排序给予2000、3000、4000步的总配额，各四块；试跑更新计入配额，保存并复用权重、Adam状态和采样状态，总计36000步。研究其相对均匀、打乱及按深度分配的价值。',
'（三）预算信号与成本改进。分析高残差是否对应可恢复误差，结合误差变化趋势和单位时间收益研究更合理的分配依据；将正式量化重建阶段的预算调度作为后续探索。明确区分MR预算与正式LS/DPLR重建预算，避免将某一阶段的正结果转用于另一阶段。',
'（四）评估工具与软件实现。实现参数化实验入口、指纹记录、状态续训、失败检查、汇总和可视化。先在ViT-S/ImageNet-1K完成W3A3多种子实验，再扩展DeiT-S等模型及W4A4。记录Top-1/Top-5、验证损失、残差、更新数、总耗时与峰值显存；有部署条件时另外测量支持的整数精度，避免用伪量化推断INT3加速。',
'三、拟解决的关键问题',
'1. 正交变换、激活替换和LS曲率目标如何共同影响低比特重建，增益是否源于模块互补而非额外训练量。',
'2. 在无验证标签参与选择的条件下，短程残差能否预测追加优化的价值，如何区分难以继续降低的误差与可恢复误差。',
'3. 如何把试跑、评分、特征提取、状态保存和正式重建纳入统一成本，避免依赖完整先验基线造成隐性双轮计算。',
'4. 如何保证跨种子、跨模型和不同预算策略比较的可复现性，并识别学习率调度、前缀误差和留出集复用造成的混杂。',
]
content=[
content[0], '一、研究目标',
'面向视觉Transformer在有限算力与存储条件下的部署需求，研究权重与激活均为3比特（W3A3）的训练后量化。以最小二乘（LS）曲率指导的逐块重建为基座，结合逐头Hadamard变换与ReLU多层感知机重建（MR），研究固定总更新预算下的块间优化资源分配，改善精度与离线量化成本的权衡。W4A4作为扩展验证设置。',
'二、研究内容',
'（一）量化基线与分布优化。基于FIMA-Q代码框架建立LS基线，固定浮点权重、128张初始化图和1024张重建图、数据增强与量化协议。比较原LS、LS加旋转、LS加MR、LS加旋转与MR，分析模块贡献及互补性。',
'（二）残差驱动MR预算。12个块各试跑1000步，利用局部留出图上的A3模拟输出误差进行排序，给予2000、3000、4000步总配额，各四块。复用试跑权重、Adam状态和采样状态；试跑计入总计36000步。与均匀、打乱及按深度分配进行比较。',
'（三）预算信号与成本改进。分析残差与可恢复误差的关系，研究误差下降趋势及单位时间收益，降低评分和特征提取开销。正式量化重建阶段的预算调度作为后续探索，分别验证MR与LS/DPLR阶段的收益。',
'（四）评估与软件实现。完成参数化入口、指纹记录、状态续训、结果汇总与可视化。先在ViT-S/ImageNet-1K开展W3A3多种子验证，再扩展DeiT-S及W4A4。报告Top-1/Top-5、验证损失、更新数、总耗时和显存，形成可复现量化软件原型。',
'三、拟解决的关键问题',
'1. 激活分布处理和LS曲率重建是否互补，如何分离模块贡献与额外优化投入。',
'2. 短程残差能否预测追加训练收益，如何识别误差较大但已难以改善的块。',
'3. 如何复用试跑并完整核算评分、特征提取和重建成本，避免隐性双轮计算。',
'4. 如何控制学习率调度、前缀误差及校准留出复用等混杂，验证跨种子与跨模型泛化。',
]
fill_cell(cell(0,2,1),content)

basis=[
'学位论文的选题依据和研究意义，国内外研究现状和发展态势；选题在理论研究或实际应用方面的意义和价值；主要参考文献，以及已有的工作积累和研究成果。',
'一、选题依据与研究意义',
'视觉Transformer通过自注意力建模长程依赖，在图像分类等任务中具有广泛应用，但多层线性投影和中间激活增加了存储与计算负担[1]。训练后量化利用少量校准样本压缩既有模型，适合数据和训练资源受限的软件部署场景。相比8比特，3比特量化的表示范围和分辨率更有限，激活异常值、非对称分布以及逐块误差累积更易造成精度下降。本课题聚焦统一线性量化框架下的W3A3重建，研究分布处理与优化资源配置的关系。',
'现有方法通常为不同块使用相同更新次数，但不同块的输出分布、曲率及重建进展存在差异。均匀配额可能对已充分拟合的块继续投入，对仍有恢复空间的块投入不足；另一方面，高残差也可能来自难以消除的量化误差，因此不能简单假定“误差越大，多训练越有效”。建立可观测、低成本且有对照证据的预算规则，是本课题拟研究的问题。其应用价值在于形成可配置、可追溯的量化软件流程，而不只获得某次实验的最高精度。',
'二、国内外研究现状与发展态势',
'优化式PTQ从舍入与局部重建出发。AdaRound通过优化权重舍入降低输出误差[2]；BRECQ以块为单位重建，兼顾层间关联与优化难度[3]；QDrop在重建中随机跳过部分激活量化，提高对量化扰动的适应性[4]。这些工作表明，位宽固定后，重建目标和优化路径仍显著影响模型质量，也构成当前实验流程的基础。',
'面向ViT特有分布，RepQ-ViT通过尺度重参数化协调校准表达能力与推理形式[5]。APHQ-ViT结合平均扰动Hessian损失与MLP重建，将GELU替换为ReLU后恢复MLP输出，缓解负尾分配量化等级的问题[6]。FIMA-Q采用对角加低秩Fisher近似刻画通道误差影响[7]；LS-ViT进一步以校准梯度和量化扰动的最小二乘关系估计代表性曲率[8]。本课题沿用LS核心估计，不把已有曲率公式或ReLU替换当作独立原创。',
'旋转方法利用浮点函数保持的坐标变换改善异常值分布。QuaRot将Hadamard旋转用于低比特Transformer推理[9]。GLF-Q进一步在ViT中结合离线Hadamard、ReLU MR和全局—局部特征监督，通过浮点后缀传递监督并采用STE优化[10]。该文表3还列出FIMA-Q加MR和Hadamard的直接组合。因此，“旋转加MR加重建”已有先例；本课题以LS重建与预算策略为研究对象，不能仅凭组合名称差异认定创新。GLF-Q当前按公开预印本引用，不将其视作已核实的正式录用论文。',
'自适应分配还需区分分配对象。MARR利用重建误差反馈调整各模块残差补偿强度[11]；其控制变量是残差系数，与本课题分配更新次数不同。上述研究说明根据误差信号调节模块处理已有相关思想，候选创新应具体落实到MR阶段的信号、固定总步数规则和试跑状态复用，并持续开展针对计算预算分配的查新。发展趋势是同时评价精度、校准成本与工程可复现性，而非只比较单一最高分。',
'三、已有工作积累与阶段成果',
'已在FIMA-Q工程框架内实现逐头QK/VO旋转、LS重建、ReLU MR、预算控制及实验汇总，保留浮点模型参数指纹、校准图片与增强张量哈希。ViT-S采用timm AugReg权重；128张用于量化初始化，1024张用于重建。MR拟合使用其中896张、128张用于局部诊断；后续正式重建仍使用全部1024张，故该128张不是整个流程的独立测试集。ImageNet验证集只用于最终报告。',
'已完成W3A3三种子实验。固定旋转加LS的GELU对照Top-1为65.328%、65.558%、65.308%；加入均匀预算MR后为66.582%、67.492%、66.436%，平均从65.398%提升至66.837%，配对平均提高1.439个百分点。单次最高67.492%来自均匀MR，不归因于残差预算。残差MR三种子结果为67.052%、67.016%、66.800%，均值66.956%；相对均匀MR分别提高0.470、降低0.476、提高0.364个百分点，平均提高0.119个百分点，尚未证明稳定增益。',
'现有单种子打乱MR预算为66.724%，低于对应残差策略67.052%，但仍需其他种子和深度对照。历史原LS无旋转结果为64.404%，独立固定旋转加LS控制为65.560%；其批次与后续MR控制不同，不能拼接为完全配对的因果结论。正式DPLR预算曾出现65.834%到66.224%的提升，但方法阶段不同且依赖完整先验基线，只作探索证据。当前新安排“LS加MR关闭旋转”与“MR按深度分配”两项实验，尚无结果。',
'四、预期价值',
'理论分析方面，研究激活分布变换、曲率加权误差和有限优化预算之间的关系，分析残差代理信号的可靠性及失效条件。软件工程方面，形成数据与模型可追溯、预算可配置、实验可复用的量化原型和评估工具。已有结果表明研究具有实施基础；候选策略的独立性、泛化与成本优势仍通过后续实验检验，不预设必然达到领域最优。',
'主要参考文献',
'[1] DOSOVITSKIY A, et al. An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale[C]. ICLR, 2021. arXiv:2010.11929.',
'[2] NAGEL M, et al. Up or Down? Adaptive Rounding for Post-Training Quantization[C]. ICML, 2020. arXiv:2004.10568.',
'[3] LI Y, et al. BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction[C]. ICLR, 2021. arXiv:2102.05426.',
'[4] WEI X, GONG R, LI Y, et al. QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization[C]. ICLR, 2022. arXiv:2203.05740.',
'[5] LI Z, XIAO J, YANG L, GU Q. RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers[C]. ICCV, 2023. arXiv:2212.08254.',
'[6] WU Z, ZHANG J, CHEN J, et al. APHQ-ViT: Post-Training Quantization with Average Perturbation Hessian Based Reconstruction for Vision Transformers[C]. CVPR, 2025. arXiv:2504.02508.',
'[7] WU Z, WANG S, ZHANG J, et al. FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation[C]. CVPR, 2025. arXiv:2506.11543.',
'[8] HWANG H, NGUYEN X T, LEE H J. LS-ViT: Least-Squares Hessian Based Block Reconstruction for Low-Bit Post-Training Quantization of Vision Transformers[C]. CVPR, 2026. CVF公开论文。',
'[9] ASHKBOOS S, et al. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs[C]. NeurIPS, 2024. arXiv:2404.00456.',
'[10] SUN P, LIANG G, TONG J, WU J. GLF-Q: Global-Local Feature-based Quantization for Vision Transformers[EB/OL]. 2026. https://arxiv.org/abs/2609.34564（访问日期：2026-12-08）.',
'[11] SU L, LUO X, JIN Z. MARR: Module-Adaptive Residual Reconstruction for Low-Bit Post-Training Quantization[EB/OL]. 2026. https://arxiv.org/abs/2605.17997（访问日期：2026-12-08）.',
]
basis.insert(basis.index('三、已有工作积累与阶段成果'),
'从误差机理看，正交变换主要改变异常值在通道中的分布，MR则改变激活函数及其可量化性；两者可能共同降低局部量化误差，但其收益仍受后续曲率估计与舍入更新影响。LS损失对输出扰动赋予不同权重，局部均方误差的下降不必然转化为分类准确率提升。因此，课题将同时分析激活范围、饱和比例、重建误差及最终任务指标，避免只凭某个局部指标判断方案优劣。')
basis.insert(basis.index('四、预期价值'),
'前期也开展过注意力关系约束、尺度蒸馏、Q/K编码修正及其他量化器适配，多项局部校准指标改善未转化为最终Top-1收益。这些负结果提示，研究应围绕可检验假设和配对控制展开。对于预算策略，计划先记录各块短程残差，再观察追加更新后的实际误差变化；通过排序相关、打乱分配与深度分配判断信号是否提供了超越简单结构先验的信息，而不是仅验证增加训练是否有用。')
basis.insert(basis.index('主要参考文献'),
'在实际应用中，量化通常属于离线模型交付环节，其耗时会影响模型版本迭代和适配成本。即使预算策略不改变推理算子，只要在固定精度目标下降低校准总时间，或在固定时间内提高模型质量，也具有工程价值。本课题因此采用精度与时间的联合评价，并保留配置、日志及检查点来源，使方法能够被其他模型和后续维护人员重复使用。')
fill_cell(cell(1,0,0),basis)

methods=[
'1.拟采取的主要理论、研究方法、技术路线和实施方案（可续页）',
'一、理论基础与总体路线',
'采用均匀仿射量化、函数保持的正交变换、局部教师重建、LS曲率近似及固定预算优化等理论。整体流程为：浮点权重与数据指纹锁定→按实验组应用逐头QK/VO变换→GELU教师到ReLU学生的MR→量化初始化→LS/QDrop/AdaRound逐块重建→完整验证与成本统计。原FIMA-Q DPLR仅作为比较路线，不与LS损失同时重复叠加。',
'对每头Q和K应用相同正交变换，以保持浮点注意力内积；对V及输出投影折叠互逆变换。实验检查浮点输出等价，记录旋转位置，不把逐头变换等同于GLF-Q的全部残差流处理。MR拟合普通输出与截断输出，恢复激活替换带来的功能偏差；其损失及超参数沿用现有配方，后续另做敏感性分析。',
'二、残差预算原型与改进',
'设第i块的GELU教师输出为Y_i，短程ReLU学生在fc2输入处施加A3网格后的输出为Yhat_i，使用r_i=Σ||Yhat_i−Y_i||²/ max(Σ||Y_i||²,ε)作为归一化残差。该信号只模拟fc2输入激活量化，权重及其余路径并非完整W3A3，不将其称为整网任务损失。网格拟合使用拟合图，评分使用局部留出图。',
'12块各试跑1000步后，将残差从小到大排序，低、中、高四块分别分配2000、3000、4000步，总预算为36000步。试跑计入各块总配额，并恢复权重、Adam矩、学习率与采样状态续训；不先完成一轮完整量化再启动预算组。记录评分、特征提取和状态搬运成本。',
'固定总更新数的对照为：每块3000步的均匀分配；将同一配额集合打乱的分配；前四块2000、中四块3000、后四块4000步的深度分配。深度组与残差组使用同样试跑和续训结构以控制程序开销。当前不同配额会改变续训调度，后续增加调度控制或明确将分配与调度作为整体策略评价，避免错误归因。',
'进一步考察残差、误差下降率和单位时间收益的预测关系。在开发种子上确定有限候选规则，再固定规则于其他种子和模型验证。正式LS阶段的在线追加预算属于后续探索，需评估前缀误差与状态缓存约束；不预先承诺其收益。',
'三、实验设计和评价',
'主任务为ImageNet-1K分类，ViT-S W3A3先完成模块与预算消融。已有种子为3407、3408、3409；先补关闭Hadamard和深度预算，再补必要配对与第二模型。扩展W4A4前检查现有W3A3专用接口并完成适配。记录卷积输入激活8比特等例外、首尾层处理、量化粒度和FP基线。',
'以同种子同数据的Top-1差值为主要指标，同时报告均值、样本标准差、Top-5、验证损失、总耗时与显存。只有3个种子时不作过强显著性结论；必要时追加独立种子及逐样本预测分析。至少在一个较低、一个当前及一个较高MR预算上绘制精度—时间曲线，预算信号的筛选不使用验证集标签。',
'对比原LS、原FIMA-Q、相同组合的均匀预算和GLF-Q。论文报告值与本地复现值分栏；GLF-Q先核对官方代码与权重可用性，再根据成本决定复现范围。效率比较计入初始化、试跑、评分和全部重建，统一设备及并发条件；不以不同机器日志直接比较速度。',
'四、软件实现与交付',
'基于Python/PyTorch实现参数化配置和任务入口，保存代码、模型、数据、依赖、阶段状态及最终指标。预算校验要求总更新数一致，MR权重加载核对旋转来源，阶段失败不得视为成功。单元测试覆盖分配总量、试跑续训、参数互斥和指纹隔离。形成配置示例、命令说明、实验汇总及可视化；成熟后按学院要求整理论文和软件成果。',
]
fill_cell(cell(2,0,0),methods)
feas=[
'2.研究计划可行性，研究条件落实情况，可能存在的问题及解决办法（可续页）',
'一、研究基础与条件',
'已建立ViT-S浮点模型、ImageNet目录、量化校准与完整验证流程，并有LS、旋转、MR、预算分配及多种子日志。服务器已有CUDA训练环境；本地CPU可完成配置和数值检查，完整量化需使用服务器GPU。以历史相近设置估计，单项完整LS/MR实验预留约3—4小时；实际时间受共享负载和读取影响，不将其作为硬件性能承诺。',
'已完成的三种子结果支持组合框架的可行性，但残差分配平均增益较小且正负并存。因此将主要研究问题设为“代理信号何时有效及其成本”，并保留不优于均匀策略的可能性。新增无旋转和深度分配实验可在写作期间并行开展，开题阶段不预设结果。',
'二、风险与解决办法',
'（1）候选策略泛化不足：固定配方后补种子，加入打乱和深度对照，分析饱和率、残差与恢复收益的关系；若无稳定收益，则报告失效条件并研究趋势信号，避免依靠反复验证集调参选出单次最高点。',
'（2）预算比较混杂：明确MR和正式重建的预算边界，统一更新量、教师、数据和调度协议；对于历史代码版本或权重来源不同的结果，仅作为参考。以同硬件实测时间补充步数对照，不把试跑成本遗漏。',
'（3）校准留出过拟合：记录128张图的来源和使用阶段，明确其不是整流程独立测试集；在方法确认阶段增加独立训练图诊断或新的校准抽样。数据划分变化后重新建立配对控制，测试标签只用于最终报告。',
'（4）模型扩展与工程成本：先完成ViT-S，再以DeiT-S验证，避免一次扩展全部架构。新架构检查维度、激活、权重和量化算子；以短程检查和CPU测试降低失败成本。COCO和真实INT3部署不作为当前必需目标。',
'（5）新颖性边界：明确引用LS、Hadamard、ReLU MR和GLF-Q，专项比较误差反馈、优化步数分配与早停等工作。组合适配是研究基础，预算信号及其实现机制为候选改进，最终贡献以查新和实验为准。',
'三、进度保障',
'采用文献与写作、代码与实验两条工作线同步推进。每阶段冻结配置并保存结果清单，根据对照结果决定是否扩模型或改规则。按2028年6月毕业倒排计划，预留方法修订、论文修改及答辩准备时间；具体送审与答辩节点服从学院安排。',
]
fill_cell(cell(2,1,0),feas)

schedule=[
('2026.12—2027.02','完成开题报告与查新；补无旋转、深度与打乱预算控制；整理现有数据与实验协议。'),
('2027.03—2027.05','分析残差预测能力、续训调度与成本；完成预算规则设计及ViT-S多种子配对。'),
('2027.06—2027.08','完成第二模型及W4A4适配；开展模块消融、预算敏感性与精度—时间评估。'),
('2027.09—2027.11','补充独立校准抽样、泛化与失效分析；完善可复现软件原型及测试。'),
('2027.12—2028.02','汇总实验，完成学位论文初稿；根据导师意见修订方法与补充实验。'),
('2028.03—2028.06','完成论文修改、预答辩、送审与答辩准备，提交论文和软件材料；具体时间服从学院安排。'),
]
for r,(date,task) in enumerate(schedule,2):
    fill_cell(cell(3,r,1),[date]);fill_cell(cell(3,r,2),[task])
fill_cell(cell(3,8,1),[
'拟创新点：研究LS曲率量化中正交变换与ReLU MR的互补性；重点设计固定总更新预算下的残差驱动MR步数分配，研究试跑状态复用及误差趋势信号。已有模块均注明来源，候选策略的新颖性与稳定收益待进一步验证。',
'预期成果：形成可复现量化软件原型、配置与测试、跨模型消融及成本评估报告，完成软件工程专业硕士学位论文；根据研究成熟度争取论文或软件著作权成果，不以未实现的发表承诺代替实际工作。'])

outxml=E.tostring(doc,xml_declaration=True,encoding='UTF-8',standalone=True)
with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in original.items():z.writestr(n,outxml if n=='word/document.xml' else b)
with zipfile.ZipFile(OUT) as z:
    assert all(z.read(n)==b for n,b in original.items() if n!='word/document.xml')
assert len(doc.findall('.//w:sectPr',NS))==len(E.fromstring(original['word/document.xml']).findall('.//w:sectPr',NS))
(HERE/'artifact.md').write_text('Reference: '+str(REF)+'\nSHA256: '+hashlib.sha256(REF.read_bytes()).hexdigest()+'\nOriginal: 6 pages; 3 A4 sections. Retain template cover (15-pt Song metadata, 28/23-pt title), page geometry, styles, borders, section headings, native merged tables, review/signature page and all package parts except document.xml. Body uses source 12-pt Song. Editable slots: cover 2–9,11; table0 research content; table1 basis and numeric references; table2 methods and feasibility; table3 schedule and expected outcomes. Unknown external advisor, source/type selections, approvals and signatures intentionally remain blank. Long research cells permit continuation pages; remove row non-splitting/minimum height only on filled content rows. Source headings and filled research text are allowed to reflow. No personal facts or approval opinions invented. Final is a copy; source file remains unchanged.\n',encoding='utf-8')
(HERE/'content.json').write_text(json.dumps(dict(title=title,content=content,basis=basis,methods=methods,feasibility=feas,schedule=schedule),ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT)
print('Basis body Chinese characters (excluding references):',sum('\u4e00'<=c<='\u9fff' for c in ''.join(basis[:basis.index('主要参考文献')])))
