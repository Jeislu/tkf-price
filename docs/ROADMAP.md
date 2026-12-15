# tkf-price 技术路线图

## 当前开发版本

- 只使用 PvE 数据。基础资料来自 tarkov.dev，公开挂单分布来自 Tarkovstammtisch。满 20 单时按价格升序计算挂单笔数第 5% 到 10% 区间的均价，跨界按比例计入。少单时优先取本机可靠区间价，其次用近期足量且稳定的公开历史均价估算。默认从区间价或历史价扣除[预估手续费](../README.md#跳蚤市场手续费)，商人价严格更高或没有可用报价时才选商人价。F2、F5 和扫描统计共用选定金额，保留来源和少单提示。技术细节见 [市场数据处理](../src/tkf_price/data/market_depth.py)。
- F5 显示 7 天与 30 天公开供给和历史金额来源。公开历史按时间去重。近 7 天至少 6 次足量且有汇总价的观测、跨度至少 24 小时、去掉两端各一个值后仍有两倍及以上差距，才提示历史挂牌明显波动。完整条件见 [使用指南](../README.md#少单时怎么看历史)。
- 扫描期间固定读取同一份价格索引，后台可同时刷新。显示前重估已识别物品，下一次识别才重判候选。普通金额变化不会重建 CTC 词表。出现或失去有效价格时，增量更新双语简称计数和旋转尺寸索引对应的计数，重建 CTC 候选。流式缓存遇到真实改价保守重算，只有时间或提示变化时复用。模型字符顺序、来源变化和故障恢复由离线回归覆盖。
- 扫描画面变化、切窗、暂停和清屏时废弃旧结果，历史保存当次快照。个人目标数量在本地手动维护，扫描不会自动累加。战局、局外仓库、未分组各自查看。
- 局内地图默认关闭，地图快捷键在已确认新战局且游戏前台时开启穿透小地图，尽快首次定位，随后默认每 5 秒请求游戏截图；再次按键展开大图，再按关闭，大图 M 回小图、Esc 关闭。切出或暂停临时隐藏，回到同一局可恢复；主动关闭不自动弹回，手动开启状态不跨局。进局自动显示仅按明确选择启用，已保存偏好保留。托盘及未确认战局仍可查看大图。只读模式停用发键，测试定位也只等手动截图。所有模式保留截图。楼层为推定，撤离指引依赖玩家确认。完整说明见 [使用指南](../README.md)。
- F2 对滚动边缘保留可见部分的几何位置，按可见纹理、边缘和颜色复核普通物资。可见部分过少、竞争者得分接近、同图异价或文字冲突时继续拒识。相似钥匙会有限次重读编号或简称，仍须通过原有融合检查。疑似资源比例、带符号或小数的数量文字会复核周围笔画，减少误乘。
- 如果一把钥匙的简称是另一把的前缀，且图标明显更像后者，F2 会复核完整标题。同名同图、底色不同的异价钥匙还会参考画面中其他已认准的钥匙，底色明显矛盾时留空，不能单凭颜色改价。
- 游戏币优先读取整行金额。纯数字读数与分离的数字轮廓不符时，F2 会复读金额，检查是否多读或漏读了连续相同的数字。笔画粘连时，字距只用于定位可能漏读的尾数。复读结果必须满足金额上限，且置信度至少为 0.95。
- 密集画面优先完成首轮读数和前排疑难格的精读。只有同一次扫描的只读文字概率、候选、词库和尺寸都一致时才复用 CTC 计算，后续融合与价格判断仍会执行。机器负载较高时，靠后的格子仍可能来不及复核。识别出商人交易页时跳过整页扫描。
- [公开物资识别集](../benchmarks/public_inventory/README.md) 保留单格、中文局部和全屏图，另用 `--community` 回放 80 张社区图片。分别核查物品、界面开关与详情窗结果。只有部分区域有标签，无法推断全屏准确率或用作价格发布判据。[数量专项](../benchmarks/stack_counts/README.md) 另测 360 个基础样本和 480 个不同字号、字体的合成文字变体，覆盖多件、货币、单件及易混淆字符。
- 正式 Windows 工作流默认[准备冻结的评测资源](../benchmarks/release/README.md)，用同一评分器与自动真值对照独立检出的旧版和候选。缺少材料时停止正式构建。本地试跑包必须带 trial 标识，无法替代发布评测。
- 后续验证优先级为 Windows 实机快捷键、前台变化、混合 DPI 显示和截图目录轮转，其次是带真实图像的自动识别回归、按分辨率区分冷启动与稳态时延。同步和回滚还要覆盖 Windows 原生进程与文件占用。已有单元测试和离屏交互测试不代表这些实测结果。

## 历史技术记录

下文保留早期版本的技术背景、规划与当时的测量结果。涉及价格、地图输入和发布条件时，以当前规则为准。历史性能数据不能当作当前版本验收结果。

> **核心工程原则（硬约束）**：
> 1. **全程自动化，零人工标注/人工复核**：真值构造、回归评测与发布门禁必须 100% 自动化。
> 2. **以“显示价格正确率”为核心目标**：优化指标围绕真实显示价格误差（含高价值加权与红/紫档分桶），而非可刷高的“贴签数 ÷ 检测数”代理转化率。
> 3. **严守许可合规与防过拟合**：仓库为 **MIT**，新引入模型必须使用纯 **Apache-2.0 / MIT** 代码与可商用权重；禁止在新增 `src/` 源码注释中点名具体测试样例，所有阈值与融合参数只能在 dev / 自动真值集上拟合。

---

## 1. 当前基线与实测诊断（Post-Phase-4A）

### 1.1 已落地能力（Phase 1 – Phase 4A）
- **模型安全分发（`data/model_registry.py`）**：`dinov2_small_q8.onnx` 与 `yolo11n_tarkov_grid.onnx` 统一由 `ModelRegistry` 管理，流式 SHA-256 校验 + 官方/镜像容灾 + 后台热加载（许可声明见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)）。
- **检视窗与孪生格耗时优化**：`read_inspect_title` 紧裁单行优先 `~4ms rec-only`（检视标题耗时从 `441–908ms` 压至 `14–33ms`）；1×1 强像素同模钥匙/弹药家族跳过无效 DINOv2 直入 OCR。
- **官方静态图谱融合（`json.tarkov.dev`）**：递归解析 `properties.slots`（565 把武器/预设合法配件闭包，搜索空间直降 `75%–88%`）、`defaultPreset` 原厂先验、`backgroundColor` 9 色入库与 `lastOfferCount` PvE 低流动性防虚标护栏。
- **OCR 识别升级**：`PP-OCRv4 Mobile Det` + **`PP-OCRv6 Small Rec`**（RapidOCR 3.10+ 内置，Apache-2.0，输出 `(B, T=W/8, 18710)` post-softmax 概率张量）。

### 1.2 当前已确认的核心瓶颈与隐患
1. **评测体系缺口（最高优先级前置）**：现有 `scripts/eval_all_cases.py` 缺少自动化 Ground-Truth，仅输出检测数与贴签数，且默认 `skip_state_gate=True`；旧 Holdout 68 例已被逐例分析过，**不再是真正盲测集**，需并入 dev 并从全新未见来源构建冻结封存集。
2. **代码审计确认的 4 处真实产品缺陷（直接导致实机错价/残影，须优先修复）**：
   - **P0（`main.py:270-308`）**：按 `F2` 锁屏展示后，玩家在背包内滚动或挪动物品时价签**不会自动失效**，会错贴到移动后的其他物品上；且 L305 存在裸 `except Exception: pass` 静默吞异常。
   - **P1（`pipeline.py:2981-2989`）**：禁售（`noFlea`）高穿弹药包仅在存在同名可上跳蚤兄弟项时才替换，无兄弟项时退回 `450₽` 商人价，未利用 `json.tarkov.dev` 的 `containsItems` 按“包内数量 × 单发价”计算。
   - **P1（`weapon_inspector.py:745-769`）**：识别出 `>= 2` 个配件就去掉 `>` 视为精确总价（对 14 槽步枪仅读出 3 个配件时明显偏低），且 `is_low_confidence=False` 写死未走低置信抑制。
   - **计价一致性**：F2、F5、颜色、区域统计与复制使用同一份 PvE 数据。早期的可选价格策略已停用，当前规则见文首。
3. **CPU 耗时热点分布（Mac ARM64 `cProfile` 实测，Windows 需在 4B-1 补实测日志）**：
   - **#1 OCR 链路（`51%–64%`）**：其中 Wave 2/3 拼图 DBNet 单帧占 **`287–816ms`**；
   - **#2 `_fuse_visual_and_shortname()`（`206–373ms`）**：`price_db.match_short_name()` 单帧被调 600+ 次且动态 `pool_uids` 绕过缓存、`pipeline._get_icon_fg_stats()` 热路径磁盘读 PNG（`33–53ms`）；
   - **#3 `DINOv2-Small`（`130–420ms`）** 与 **经典网格 `grid_detector.py`（`80–215ms`）**（12 帧消融显示 YOLO 已独自覆盖 97.8% 已标物，经典网格唯一增量仅 2.1%）。
4. **结构性漏标与剩余精度误差**：
   - 容器上下边界滚动截半导致实测尺寸缩小但 OCR 已读对（~44 格）；
   - 极小字单字符误读（含高置信读错 1 位如 `San.306/308`）；
   - 冻结 `DINOv2-Small`（预训练数据为 **LVD-142M**，非 ImageNet）对同模异色变体钝感；`background_color` 仅在 `~10.3%` 跨稀有度钥匙/卡片/臂带对上有区分度（`92.1%` 视觉近邻底色相同）。

---

## 2. 修正后的演进顺序（每步均在自动真值 dev 集验证零退化）

### Step 4B-0：全自动真值集与价格精度评分器（零人工标注，最高优先级前置）
1. **合成真值集（100% 精确标签，防退化回归门禁）**：
   - 用 `tarkov.dev` 官方透明图标按真实格距（1080p `63px`、2K `84px`）渲染到**真实空仓库/背包/舔包背景截图**上，叠塔科夫字体短名、堆叠数、角标、滚动截半、弹窗遮挡、H.264 压缩噪点与 ReShade 色偏；
   - 自动产出 `gt/<case>.json`（`bbox`、`uid`、`acceptable_price_uids`、`stack`、`expected_price_text`）。
2. **离线三路交叉标注真实真值集 + 全新冻结封存集**：
   - *注：“禁用 VLM”仅约束线上 `< 3s` 运行时；离线评测标注允许使用重型模型，但必须与线上管线完全独立。*
   - 三路独立信号：① `PP-OCRv6 medium/server` 精读高分辨短名；② 离线大型 VLM 识别物品；③ 高分辨图标模板/像素残差比对。
   - **三路一致的格子写入真值**；同时显式统计并暴露**三路分歧率/难例桶**（防止只测容易格掩盖真实难例盲区）。
   - 将已有历史 Holdout 并入 dev；从全新未见视频/实机截屏切出**冻结封存集（Frozen Holdout）**，仅在版本发布前运行一次。
3. **价格导向评分器与 CI 门禁**：
   - **主指标**：**显示价格错误率**（总体 + 价值加权 + 红档/紫档分桶；价格落入可接受区间即判正确，不被无价差近亲 ID 干扰）。
   - **辅助指标**：覆盖率、风险-覆盖曲线（Risk-Coverage Curve）、按尺寸/分辨率分层、Top-N 混淆对、置信区间。
   - `scripts/eval_all_cases.py` 同时支持并评测 `skip_state_gate=False`（端到端真实状态门控）与 `True`，作为后续所有优化的自动化回归基准。

---

### Step 4B-1：立即修复产品 P0/P1 缺陷 + 零风险 CPU 热点消除
1. **代码缺陷修复**：
   - **P0 锁屏失效机制（`main.py:270-308`）**：锁屏展示期间每 `0.45s` 对网格区域计算下采样灰度哈希/帧差，变化超阈值立即清空旧价签（避免滚动/挪动后错贴）；将 L305 `except Exception: pass` 改为分级告警日志。
   - **P1 禁售弹药包估价（`tarkov_api.py` / `price_db.py` / `pipeline.py`）**：解析 `json.tarkov.dev` 的 `containsItems`，对 `noFlea` 弹药包按 `包内发数 × 单发价` 计算真实价值。
   - **P1 武器检视 `>` 与低置信门控（`weapon_inspector.py:745-775`）**：仅当 `已识别配件数 == 已占用非空槽位数`（或覆盖全部有效占槽）时才移除 `>` 视为精确总价，否则保留 `>` 保底提示；检视标题与低置信配件接入正常低置信抑制。
   - **净额估算（`pricing.py`）** 按物品基准和报价估算单件挂单费，考虑情报中心及管理技能的减免，保留手动开关和原始毛价记录。
   - **Windows 实机可观测性**：日志输出逐阶段耗时、预算熔断次数与未识别格数，并在 Windows 真机建立首个真实延迟基线。
2. **零风险 CPU 热点消除（预计再省 `200–350ms`）**：
   - **`match_short_name()` 整桶分数缓存 + 子集过滤**（行为 100% 等价于现状，消除动态 `pool_uids` 绕过缓存导致的重复扫描）；若后续需要进一步压低高密帧首次查询开销，再在自动真值集上 A/B 验证 n-gram 倒排预筛；
   - **`fg_color_stats` 预计算入 `icon_index.npz`**（消除热路径磁盘读 PNG，向下兼容旧 `.npz`）。

---

### Step 4B-2：滚动截半格恢复 + `background_color` 软特征 + 检视窗原厂先验
- **滚动截半格恢复**：限定框贴近容器/视口上下边界、观测宽/高与旋转合理、且高置信 OCR 唯一命中时放宽尺寸门控。
- **`background_color` 软特征**：作为融合层特征或帧内中性白平衡参照（仅作轻微软加权，绝不硬过滤）。
- **武器检视原厂先验微调**：针对旧译名碰撞（如 `MCX/MPX`），优先核验该武器 `defaultPreset` 内的合法原厂配件（如 `SIG LSHA` / `SIG LPT`）。

---

### Step 4B-3：混合闭集 CTC 全格精打分 + 零训练对齐 Lab 色彩残差重排
1. **混合闭集 CTC 似然打分（修正版 4B-2）**：
   - **触发范围升级**：不再仅在 `greedy_conf < 0.85` 时触发；对**所有视觉孪生格、编号钥匙、弹药、钥匙卡以及未强锁定格**统一运行（专门捕获高置信单字符误读，如 `San.306` vs `San.308` 这类 P0/P1 风险！）。
   - **两级混合架构（兼顾 `< 0.6ms` 速度与精确似然差）**：
     1. 复用 `PP-OCRv6 Small` 已有 `(T, 18710)` post-softmax 矩阵，切片到塔科夫 ~1,000 字符集（缩减 `18.7×`），先用 **`0.36ms` 切片 Trie-CTC 束搜索** 召回 Top-10~15 文本候选；
     2. 合并视觉 Top-10 候选（合计 ~20–25 条，避免对 2,529 个 `1×1` 物品暴力循环），对 shortlist 逐条计算**精确 CTC forward 对数似然**，输出 **`top1_logp` 与 `top1 - top2` 似然差（margin）** 作为融合与拒识的核心概率特征！
2. **零训练对齐 Lab 色彩像素残差重排**：
   - 因为塔科夫图标本身是精确 2D 渲染，对视觉/文本 Top-K 同模异色候选（`MOE 绿/黑`、`M32 黑/白`、`Fast MT 沙/黑`、`M67/V40`）先做中心前景对齐 + 帧内白平衡，再计算逐像素 Lab 色差残差重排，零训练即可检验同模异色上限。
3. **零训练 OCR 档位 A/B（基于自动真值集）**：验证 `PP-OCRv6 tiny`（Wave 1 快筛）与 `PP-OCRv6 medium`（低置信精查兜底）相对 `PP-OCRv6 small` 的精度/延迟帕累托前沿。

---

### Step 4B-4：校准融合层 + 价格感知拒识 + 拆分 `pipeline.py`（从 4B-6 提前）
1. **模块化拆解 `vision/pipeline.py`（3,084 行）与 `_fuse_visual_and_shortname`（1,115 行）**：
   - `vision/precision_guards.py`：保留确定性硬安全护栏（0₽ 不可交易、槽位互斥、不合法尺寸、狗牌/空槽过滤），确保硬底线可单独单测；
   - `vision/fusion_matcher.py`：用**校准后的轻量分类/打分模型**（逻辑回归或极小 GBDT，输入特征：ZNCC、DINO/视觉余弦、精确 CTC 似然及 top1-top2 似然差、对齐 Lab 色彩残差、尺寸、`background_color` 距离、价格档）取代 1,115 行手写阈值面条代码，在自动真值 dev 集拟合校准，并让 `config.default.yaml` 阈值真正生效（清除 `pipeline.py` 中覆盖配置的硬编码常量）；
   - `vision/inspect_graph.py`：承接武器配件兼容图谱与原厂先验逻辑。
2. **价格感知拒识（Price-Aware Rejection）**：
   - 当高置信合理候选集合的价格全部落在 **`±10%` 以内且属于同一价值档位**时，直接安全展示价签（无需纠结价格一致的变体 UID）；反之价差显著且似然/残差无法拉开时果断抑制，直接对齐“显示出来的价格必须准确”的产品目标。

---

### Step 4B-5：纯 Apache-2.0 检测器 + `shortname_text` 类 + 退役热路径经典网格
1. **许可干净的检测器选型（彻底移出非商用的 `DEIMv2`！）**：
   - ⚠️ **`DEIMv2` 全系已于 2026-08 转为非商用自定义 "DEIMv2 License"，与 MIT 冲突，严禁采用。**
   - 仅从**纯 Apache-2.0 可商用**方案中在 **Windows CPU `1024×1024` ONNX 实测**择优：
     - **`RTMDet-tiny`**（OpenMMLab，代码与 COCO 权重均 Apache-2.0，4.9M / 8.1G，纯 CNN 零 Transformer 算子）；
     - **`D-FINE-N`**（`Peterande/D-FINE`，代码与 **`*_coco.pth` COCO 权重**为 Apache-2.0；⚠️ **严禁使用 `*_obj365.pth` / `*_obj2coco.pth` 学术限制权重**）；
     - 备选：`YOLOX-Tiny`（Apache-2.0，32.8 AP）/ `PicoDet` / `DEIM v1`（Apache-2.0）。
2. **架构级提速突破：新增 `shortname_text` 检测类（结构性取消 Wave 2/3 DBNet！）**：
   - 单次检测前向同步输出 `item_box`、`popup_window`、`inspect_window` 以及每个物品右上角的 **`shortname_text`** 紧凑文本框；
   - 将检测器直接给出的紧凑文字框直喂 `rec-only`（~3.8ms），从架构上砍掉目前单项最大耗时 **`287–816ms` 的 Wave 2/3 拼图 DBNet**（DBNet 仅保留作极少数未检出兜底）。
3. **训练数据升级与实测 INT8**：
   - 15,000–20,000 张零泄露高仿真合成图（补齐 ReShade、H.264、滚动截半、多层弹窗、窄长/大箱子）**+ 几百张经离线三路自动伪标注的真实帧**（与冻结封存集严格物理隔离）；
   - 在新 Apache-2.0 检测器上**实测校准静态 QDQ INT8 vs FP32** 的 Windows CPU 延迟与自动真值集精度，按数据决策是否启用 INT8；
   - 新检测器稳定覆盖后，退役 2,178 行 `grid_detector.py` 热路径（仅保留 `~8ms` 轻量轴线精吸附 + 无模型降级分支），并彻底移除对可选 AGPL-3.0 `YOLO11n` 的依赖。

---

### Step 4B-6：按剩余自动真值错误驱动的模型终局（不预设臆测指标，数据达标即止）
1. **细粒度同模异色诊断 → 按需替换 DINOv2**：
   - **先花 1 天在现有 `DINOv2-Small`（LVD-142M）特征上跑线性探针诊断**，检验冻结特征中是否仍保留颜色区分度（若主干已丢弃颜色信息，加 `<0.8MB` 投影头无法补回！）；
   - 优先验证 **4B-3 的零训练对齐 Lab 像素残差** 能消除多少同模异色错误；
   - 若残差仍不足，用度量学习（`Multi-Similarity` / `Sub-center ArcFace` + 色相保真硬负样本增强）端到端微调轻量 **`MobileNetV4-Conv-S`** **直接取代 DINOv2**（同时砍掉当前 `130–420ms/帧` 的 DINOv2 耗时；**否决在 CPU 逐格跑 `ConvNeXt-Tiny`**）。
2. **按剩余 OCR 误差决定是否微调 OCR**：
   - 待 4B-3 闭集 CTC + 4B-5 `shortname_text` 上线后，量化剩余 OCR 错误占比；确有显著收益再合成塔科夫字体微调 **`PP-OCRv6 Small`** 或 **`OpenOCR / RepSVTR`**（Apache-2.0，纯 CTC）。
3. **外围演进（低优先级按需推进）**：
   - 热更新从 `main.zip` 升级为 **GitHub Release Tag + SHA-256 校验**且不再静默执行 `pip install`；
   - 检测器稳定后再考虑增加 `weapon_mod_slot` 类；
   - 清理重复的 `opencv-python` / Dead DirectML 代码、将 RapidOCR 模型纳入 `ModelRegistry` 统一托管校验、按需提供 opt-in Intel `OpenVINO EP` 与任务/藏身处需求标记。

---

## 3. 明确的禁止项与暂缓待实测项

### 🚫 明确禁止（许可冲突 / 架构不符）
- **许可红线**：严禁引入 **`DEIMv2`**（非商用 DEIMv2 License）、**`D-FINE` Objects365 权重**（学术限制）、**`DINOv3`**（自定义门控许可）、**`YOLO26` / `YOLOv10`**（AGPL-3.0）。
- **运行时红线**：严禁把本地 VLM / VLM-OCR（`Qwen3-VL` / `PaddleOCR-VL` / `LightOnOCR` / `DeepSeek-OCR` / `Florence-2`）引入线上 `< 3s` CPU 链路（仅限离线自动标注）；严禁默认绑定 `DirectML`（已入维护期）或 `TensorRT-RTX`；严禁 CPU 逐格跑 `ConvNeXt-Tiny`；严禁使用 `PP-OCRv5 Server Rec`（81MB，慢 4.3× 且钥匙卡吐空）或把 CPU `rec_batch_num` 盲调至 16/32（慢 23%）。
- **数据源**：主通道坚守 `json.tarkov.dev/pve/items`（`api.tarkov.dev/graphql` 高频返回 HTTP 422）。

### ⏸ 暂缓、待实测（非永久禁令）
- **`PP-OCRv6 Small Det`**：此前在单张 24 格暗底拼图上漏检 43% 框（`13/24` vs `v4 Mobile Det` `23/24`），暂保留 `PP-OCRv4 Mobile Det`；待 4B-0 自动真值集就绪后再做多帧统计复测（且 4B-5 的 `shortname_text` 类有望从结构上淘汰 DBNet）。
- **静态 INT8 量化**：动态 INT8 对卷积占比 51%–70% 的 OCR/检测模型无效；**校准静态 QDQ INT8** 在 4B-5 的新 Apache-2.0 检测器上应于 Windows CPU 实测精度与延迟后再定夺。

---

## 4. Windows 独显开发机衔接清单

```powershell
git clone https://github.com/Jeislu/tkf-price.git
cd tkf-price
uv sync --extra windows --extra dev
uv run pytest -q
uv run ruff check src/ tests/ scripts/
uv run tkf-sync
uv run tkf-price
```

**Windows 机启动后的前 3 件事**：
1. 实机打开《逃离塔科夫》（无边框窗口 Borderless），记录 1080p / 2K 真实延迟与 DPI 对齐，验证 F2 锁屏滚动/挪动物品问题；
2. 启动 **Step 4B-0**（搭建合成真值集 + 离线三路交叉标注脚本 + 价格错误率评分器），告别无 GT 代理转化率；
3. 按 **4B-1（P0/P1 修复 + 桶缓存/前景预计算）→ 4B-2 → 4B-3 → 4B-4 → 4B-5 → 4B-6** 稳步迭代，每步在自动真值 dev 集保持零退化。

---

## 5. Phase 4B-0 ~ 4B-5 落地验收记录（`v0.4.0`）

- **已发布模型资产（`models-v2`）**：`rtmdet_tiny_tarkov_4cls.onnx`（Apache-2.0，FP32 `22,310,499` bytes，已清洗全部本机元数据/路径，SHA-256 `6ff193154e23767df6ed9a7a075be8fdf8b2a0481a5a044d7056d3afdc47ff02`）。
- **FP32 vs INT8 实测拍板**：Windows CPU 6 线程下 FP32 `36.8ms` / `AP_shortname_text=0.8415`，显著优于 Backbone-Only INT8（`0.7932`）与 Full QDQ-INT8（`0.7473`），采用 FP32。
- **Windows 单机独占 CPU 四套基准终检（vs 旧 YOLO11n 基线，全部 `CI Gate = PASS`）**：
  - `dev`（1,743 GT）：召回 `99.31%`、覆盖 `96.79%`、真实错率 `0.12%`（2/1701，0 P0）、`P50=1582.5ms` / `Max=2368.1ms`。
  - `dev_hard_v2`（1,785 GT）：召回 `99.16%`、覆盖 `96.64%`、真实错率 `0.06%`（1/1733，0 P0，`StackErr 4→0`）、`P50=1699.0ms` / `Max=2206.4ms`（`-806ms`）。
  - `real_live_cross_v2`（183 实机人工核验真 GT）：召回 **`100.00%`**（`+6.56%`）、覆盖 **`99.45%`**、展示价错率 **`0.00%`**（0/182，0 P0）、`Max=2690.0ms`、重复帧 `spread=0 / uid_diff=0`。
  - 全新独立盲测 `holdout_v2`（`seed=800000000`，1,722 GT）：覆盖 `95.76%`（`+1.68%`）、错率 `0.72%`（比基线 `-31%`）、`P50=1973.6ms`（`-259ms`）、`Max=2574.6ms`（比基线 `3434.3ms` 快 `-860ms`）。
- **工程门禁**：`pytest -q` **98 passed**、`ruff check src/ tests/ scripts/` 零告警、`pyproject.toml` 零 PyTorch/Ultralytics 依赖。
- **后续实机热修与独立版自更新补齐（`v0.4.1` / `v0.4.2`）**：
  - `v0.4.1`：上线通用 PvE 亏税虚标护栏（结合 `lastOfferCount` 与跳蚤净赚率过滤低流动性天价挂单），修复悬停/移动鼠标导致价签误清与左右闪烁、Scav 结算页及不可上跳蚤单品检视窗扫描失败问题，并在 [`maps/`](../maps/README.md) 收录 44 张高清中文地图（来源 `takefu.cn`）。
  - `v0.4.2`：为独立打包 `.exe` 补齐按 GitHub Releases 语义版本号检查、官方源 + 64 位 SHA-256 强校验流式下载、无黑框后台 PowerShell 原子替换（自动回滚 + 严格保留 `data/`、`maps/`、`config.yaml`）与自动重启的一键热更新闭环。

---

## 6. 战局实用功能升级落地记录（`v0.5.0`）

1. **单格价值（`₽/格`）与区域总价汇总**：
   - `DisplayConfig` 新增 `price_display_mode`（`"total"` / `"per_slot"`）、`tier_by_per_slot` 与 `show_region_totals`；
   - 基于现有 `grid_out.regions` 零视觉开销聚合计算 `RegionValueSummary`（按面积升序归属防顶层弹窗与底层仓库重复计数，过滤单格装备槽与检视窗卡片），在 Qt 悬浮窗与无头离线渲染器同步绘制紧凑区域总价条并在 `F2` 扫描横幅展示整屏总值。
2. **任务 / 藏身处需求角标（`任` / `藏`）**：
   - `TarkovApiClient` 复用 `https://json.tarkov.dev/pve/{tasks,hideout}` 静态 CDN（零 GraphQL 依赖），按单任务去重合并 `giveItem` / `findItem` 并跳过宽泛通配目标（`>8` 替代品）与货币；
   - `PriceDatabase` 新增向下兼容的 `item_requirements` 独立表与 `has_item_requirements()` 自愈检查，旧库启动后后台静默补全，在物品格左上角绘制超紧凑 `任`（默认 `quest_fir_only=True`）与 `藏` 微角标。
3. **快捷键悬浮中文地图查阅器（默认 `F4`）**：
   - 新增 `overlay/map_viewer.py`（`MapViewerWindow`），扫描 `maps/` 44 张高清中文地图并按标准塔科夫地图顺序分组，支持鼠标滚轮定点缩放、左键拖拽平移、双击放大还原、透明度调节、上次地图与窗口几何持久化（`data/ui_state.json`），以及 Win32 `WDA_EXCLUDEFROMCAPTURE` 防截屏保护；
   - 扩展 `WindowsCaptureBackend.poll_map_hotkey()` 与 `VisionWorker.map_toggle_requested`：仅游戏前台或地图已打开时响应 `F4`，绝不劫持桌面其他软件。
4. **图形化设置窗口**：
   - 新增 `overlay/settings_dialog.py`（`SettingsDialog`）与 `config.save_config()` 原子落盘，覆盖模式/快捷键/分辨率、挂单来源/手续费/情报中心/单格价/四档阈值取色器、任务与藏身处角标及地图目录；内置冲突校验并直连 `TarkovPriceApp._apply_config()` 即时热生效。
5. **回归门禁**：`pytest -q` **115 passed**、`ruff check src/ tests/ scripts/` 零告警。

---

## 7. Phase 4B-6 极速引擎与 21:9/4K 适配落地记录（`v0.6.0`）

1. **核心推理延迟压降（实机满仓 `2.1–2.7s → 0.7–1.2s`，提速 `2.1×–3.3×`）**：
   - **消除 RapidOCR DBNet `min-736` 宽条放大黑洞**：`RapidOCR 3.x` 默认 `Det.limit_type="min", Det.limit_side_len=736` 会把 Wave 2/3 宽长条拼图（`1000×92` ~ `1240×160`）强行放大 `4.6×–7.7×` 至最高 `7680×736`；改为 `Det.limit_type="max", Det.limit_side_len=1280` 并在 `read_short_names_batch_precise` 采用紧凑方阵排版（宽上限 `1240px`，保持 `44–48px` 原生 1:1 字高零缩放），DBNet 耗时骤降 `6×–15×`。
   - **PP-OCRv6 Small Rec 动态宽度**：放开 `_run_rec_only_with_probs` 与 `read_short_names_from_boxes_batch_with_probs` 强制 `320px` 固定右侧留白填充，按批内最大纵横比 `max(2.5, max(whs) + 0.40)` 动态构造张量（字形缩放比例与原逻辑严格一致，短词批推理提速 `2.84×`）。
   - **数据库检索 `O(1)` 与 100% 无损预筛**：`_DbSnapshot` 预构建 `dim_short_counts`（消除冷启动首次扫描 `301,229` 次 `normalize_text()` = `524ms` 热点并修复刷新 PvE 物价时的旧缓存隐患）与每尺寸桶字符倒排索引 `dim_char_uids`，叠加数学无损长度比上下界及 RapidFuzz C++ `score_cutoff` 早停；实测与穷举打分结果 100% 等价。
   - **DINOv2 CPU 线程对齐与死代码清理**：默认线程对齐 `min(6, max(2, cpu_count // 2))`（`238–259ms → 140–216ms`），移除已进入维护态且始终被回退的 `DmlExecutionProvider` 探活块。
   - **像素字体 OCR 纠偏**：新增 `"空日" → "空白"`（已核验全库 5,498 件物品零真实冲突）。
2. **21:9 带鱼屏与 4K 全链路原生适配**：
   - `grid_detector.py` 提升 `MAX_CELL_PX` 至 `140`（覆盖 4K `126px`），新增 `2560x1080`、`3440x1440`、`3840x2160` / `4k` / `2160p` 预设与共享视口计算函数 `compute_ui_horizontal_bounds(frame_w, frame_h)`（16:9/16:10/4:3 零行为变更，宽屏自动定位居中 16:9 仓库视口）。
   - `rtmdet_detector.py` 对 `aspect > 1.88` 宽屏自动裁切居中 16:9 UI 带（左右各留 `10% * fh` 边距兼容拖拽弹窗）并还原输出 X 坐标，将 21:9 检出数从 `57/69` 恢复至 `73/85`（与 1080p 持平）。
   - `state_detector.py`、`ocr_engine.py`、`pipeline.py`、`weapon_inspector.py`、`settings_dialog.py` 与 `config.default.yaml` 同步完成 21:9 与 4K 边界对齐。
3. **Windows CPU 验收数据（vs `v0.4.0/v0.5.0` 基线）**：
   - `real_live_cross_v2`（4 张实机满仓/武器检视，171 人工核验 GT）：冷启动首帧 `2740/2563/2320/1937ms → 1095/1196/705/842ms`；热态 **`P50 = 755.2ms` / `Max = 811.6ms`**（原 `2128ms / 2690ms`），覆盖 **`99.42%`**，UID 错率 **`0.00%`（0/170）**，`0` 次 OCR 预算截断。
   - `dev`（24 正 + 4 负，1,787 GT）：**`P50 = 650.4ms` / `Max = 1017.0ms`**（原 `1582.5ms / 2368.1ms`），`neg_fp = 0`，`cov = 95.08%`，`uid_err = 0.53%`。
   - `dev_hard_v2`（24 正 + 4 负，1,823 GT）：**`P50 = 618.9ms` / `Max = 767.6ms`**（原 `1699.0ms / 2206.4ms`），`neg_fp = 0`，`cov = 94.95%`，`real_price_err = 0.40%`（7/1731）。
   - 21:9 / 4K 端到端实测：`2560×1080` `975ms`（`72/85` 贴标、`cpx=64.0`）、`3440×1440` `954ms`（`73/85` 贴标、`cpx=86.0`）、`3840×2160` `983ms`（`73/81` 贴标、`cpx=127.0`，与 1080p 100% 持平）。
4. **回归门禁**：`pytest -q` **120 passed**、`ruff check src/ tests/ scripts/` 零告警、`pyproject.toml` 零 PyTorch/Ultralytics 依赖；无需额外替换 `DINOv2`（按本路线图「数据达标即止」原则收口）。

---

## 8. 开源分发轻量化与全模型安全托管落地记录（`v0.7.0`）

1. **RapidOCR 全模型统一接入 `ModelRegistry`（彻底解决 `.exe` 升级丢失 OCR 模型）**：
   - 将 Apache-2.0 `ch_PP-OCRv4_det_mobile.onnx`（`4,745,517` bytes，SHA-256 `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`）与 `PP-OCRv6_rec_small.onnx`（`21,234,383` bytes，SHA-256 `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884`）同步镜像至 GitHub Release `models-v2`，与官方 `modelscope.cn` 及国内加速镜像构成 4 路 SHA-256 强校验容灾链路。
   - `model_registry.py` 新增 `RAPIDOCR_DET_V4_SPEC` / `RAPIDOCR_REC_V6_SMALL_SPEC` 与本地旧缓存零流量原子迁移 `_try_adopt_local_seed()`；`OcrEngine(models_dir=...)` 透传 `Global.model_root_dir` 与校验后的 `Det.model_path` / `Rec.model_path`，`tkf-sync` 一次性预拉全套 4 份核心 ONNX 模型至 `data/models/`。
2. **独立 `.exe` 瘦身打包器与无窗口深度自检**：
   - 新增 [`scripts/build_windows_release.py`](../scripts/build_windows_release.py)：通过 PyInstaller `MERGE` + 单一 `COLLECT` 实现 `tkf-price.exe` 与 `tkf-sync.exe` 共享同一 `_internal/` 目录（彻底消除旧 `--onefile tkf-sync.exe` 约 100 MB 重复打包），精准裁剪未使用的 `PySide6` 模块与工具（`QtQml`/`QtQuick`/`QtOpenGL`/`QtDesigner`/`QtPdf`/`opengl32sw.dll`/`icudtl.dat` 等，`_internal/PySide6` 由 `217.5 MB → 43.8 MB`）、`opencv_videoio_ffmpeg*.dll`（`27 MB`）及 RapidOCR 非 ONNX 后端与缓存 `.onnx`。
   - 为 `tkf-price` 新增 `--version` 与无窗口 `--self-check` 深度自检（真实实例化 `PriceOverlayWindow`、`SettingsDialog`、`MapViewerWindow` 及校验 `cv2`、`onnxruntime`、`rapidocr`、`rapidfuzz`），实测压缩包体积由 **`263.12 MB` → `115.37 MB`（瘦身 `56.2%`）**，PE 导入表零缺失依赖。
3. **代码卫生与工程清理**：
   - 清除 `yolo_detector.py` 中最后残留的维护态 DirectML 探测死代码（全仓库 100% 统一为稳定 `CPUExecutionProvider`）；统一 `model_registry.py` / `tarkov_api.py` / `icon_index.py` / `updater.py` 全部硬编码旧版 `User-Agent` 为动态 `__version__`；更新 `一键启动.bat` 提示文本并保持 UTF-8 + CRLF。
4. **回归门禁**：`pytest -q` **125 passed**、`ruff check src/ tests/ scripts/` 零告警、`pyproject.toml` 零 PyTorch/Ultralytics 依赖。

---

## 9. 战局情报助手与个性化愿望单升级记录（`v0.8.0`）

1. **自定义愿望单金框 `★` 高亮**：
   - `DisplayConfig` 新增 `wishlist_enabled` / `wishlist_items`、`ColorConfig` 新增 `wishlist` / `badge_wishlist_*`、`BadgeConfig` 新增 `wishlist="★"`；`pricing.matches_wishlist()` 支持 UID 精确匹配与中/英文名及简称不区分大小写子串匹配。
   - `overlay/renderer.py` 与 `overlay/annotator.py` 同步绘制金色高亮外框（内缩 1px 防邻格重叠）、金边价格胶囊与左上角 `★` 微角标，并在 `F2` 扫描完成横幅实时提示 `★愿望单N`。
2. **`F5` 本地查价与手续费估算（历史版本）**
   - `BattleAssistantWindow` 与 `pricing.compute_price_breakdown()` 使用本地物品库和图标缓存，支持双语、常用缩写和模糊检索。当前版本另外按需查询公开 PvE 挂单，可在设置中关闭。
3. **常见枪械 `T0 / T1 / T2 / T3` 梯队库与改枪方案推荐**：
   - 新增 [`data/weapon_meta.py`](../src/tkf_price/data/weapon_meta.py)：内置 43 把主流武器（突击步枪 / 精确射手步枪 / 冲锋枪 / 栓动狙击 / 霰弹枪 / 轻机枪）的 `T0–T3` 梯队评级、推荐穿甲弹药与 1–2 套经典改枪方案（满改毕业 / 高性价比 / 近战泼水 / 静音潜行）；联动本地 `PriceDatabase` 实时算出当前 PvE 底枪与配件总价（43/43 武器、175/175 配件 100% 实库命中）。
   - 集成至 `F5` 战局助手窗第二标签页（支持梯队/枪种/关键词筛选、一键将整套改枪配件加入 `★ 愿望单` 与一键复制改枪清单），并在 `F5` 查价详情与 `F2` 武器检视卡片自动展示 `[T0–T3推荐]` 评级。
4. **100% 合规局内战术地图升级（`F4`）**：
   - 新增 [`overlay/in_raid_map.py`](../src/tkf_price/overlay/in_raid_map.py) 并升级 [`overlay/map_viewer.py`](../src/tkf_price/overlay/map_viewer.py)：
     - **局内小地图 HUD 穿透锁窗**（`M` 键或「小地图」按钮缩至右上角半透明常驻 + Win32 `WS_EX_TRANSPARENT` 鼠标穿透，边跑图开枪边盯地图绝不抢焦点；按 `F4` 一键恢复交互）；
     - **右键交互战术标点**（`当前位置 / 撤离点 / 任务目标 / 危险` 归一化坐标图钉，缩放与切小地图精准贴合）+ **10 大主图中文撤离点速查侧栏**；
     - **截图坐标与手动校准**。地图读取游戏截图文件名。当前版本的定时输入、只读选项与历史版本不同，行为以文首和 README 为准。
5. **本局 `F2` 扫描记录 & 大红榜**：
   - 新增 `ScanHistoryEntry` / `ScanHistoryItem`、`build_scan_history_entry()`（自动去重 `inspect_mod` 防重复计价）与 `format_scan_history_clipboard()`；每次 `F2` 扫描自动归档至 `F5` 助手窗第三标签页，展示本局最高单屏价值、大红/愿望单计数、分区汇总与排序明细，支持一键复制中文估价清单。
   - `WindowsCaptureBackend`、`TrayController`、`SettingsDialog`（4 键冲突校验 + 愿望单编辑框 + `PrtScr` 目录配置）与 `TarkovPriceApp`（含 `--self-check`）全链路打通，Win10 2004+ 默认启用 `WDA_EXCLUDEFROMCAPTURE` 防截屏干扰。
6. **回归门禁**：`pytest -q` **134 passed**、`ruff check src/ tests/ scripts/` 零告警、`pyproject.toml` 零 PyTorch/Ultralytics 依赖。
