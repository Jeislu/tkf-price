# `tkf-price` 技术演进路线图（Phase 4B-Lite → Phase 4B-Full）

本文档记录 `tkf-price` 在完成 **Phase 4A** 后的最新实测基线、瓶颈解剖、2025–2026 开源视觉/OCR/推理引擎选型结论，以及面向下一阶段（**Phase 4B-Lite + Phase 4B-Full**）的完整工程与训练规范，便于在 Windows 独显开发机与实机环境无缝延续迭代。

---

## 1. 当前基线（Post-Phase-4A 实测成绩）

### 已落地的核心能力（Phase 1 – Phase 4A）
- **模型安全分发（`data/model_registry.py`）**：`dinov2_small_q8.onnx` 与 `yolo11n_tarkov_grid.onnx` 统一由 `ModelRegistry` 管理，流式 SHA-256 强校验 + 官方/镜像容灾 + 后台自动补拉与热加载。
- **检视窗与孪生格耗时优化**：`read_inspect_title` 紧裁单行优先 `~4ms rec-only`（检视标题耗时从 `441–908ms` 压至 `14–33ms`）；1×1 像素强命中同模钥匙/弹药家族跳过无效 DINOv2 直入 OCR。
- **官方静态图谱融合（`json.tarkov.dev`）**：零额外请求递归解析 `properties.slots` 生成 565 把武器/预设的合法配件闭包（搜索空间直降 `75%–88%`）、`defaultPreset` 原厂先验、`backgroundColor` 9 色底色入库，以及 `lastOfferCount` PvE 低流动性防虚标护栏。
- **OCR 识别升级**：`PP-OCRv4 Mobile Det`（暗底高检出）+ **`PP-OCRv6 Small Rec`**（较 `v5 Mobile` 单条提速 `29%` 且小字精度反超）。

### 115 例离线评测基线（Phase 3.1 → Phase 4A）

| 评测集 | 命中标价 / 转化率 | 负样本误报 | P50 耗时 | P95 耗时 | Max 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Dev 42**（34 正 + 8 负） | `1,280 → 1,298`（TRUE Visual Recall **`84.89%`**） | `0 / 8` | `1,128ms` | `1,552ms` | `2,063ms` |
| **Blind Holdout 68**（43 正 + 25 负） | `1,126 → 1,173`（转化率 **`77.53%`**，`+3.06pp`） | `0 / 25` | `917ms` | `1,547ms` | `2,276ms` |
| **Weapon Inspect 5**（6 窗） | 原生 1080p/2K 配件 **`44/45 (97.8%)`**；总计 `56/67 (83.6%)` | — | `981ms` | — | `1,289ms` |

---

## 2. Post-Phase-4A 真实瓶颈解剖

### 2.1 剩余未标格根因分布（剔除 0₽ 物品与安全护栏后共 ~519 真实未标格）
1. **检测框与尺寸失配（`~48%–52%`）**：
   - 空 OCR + 暗底/ReShade 滤镜/多层嵌套背包框偏（`~33%`）与经典网格 `5×5`/`5×4` 超大粘连合并框（`~9.7%`）；
   - **关键新发现（44 格，占 `7.6%`）**：容器顶部/底部滚动截半导致实测框尺寸缩小（如 `2×2`/`3×3`/`4×4` 被裁成 `2×1`/`3×1`），**OCR 其实已经 100% 读对唯一简称**（`MBSS`、`M32`、`物品箱`、`Redut-M`、`中继器`、`6L31`、`MPPV`），却被尺寸硬门控拒杀。
2. **OCR 失真、左截断与旧译名（`~38%–40%`）**：
   - 极小字粘连/错字（`Prapital`、`Amamal`、`酸指环`、`止血齐`、`广量卡`、`别卡/例意卡`、`San124`）及 1 列格左截断（`gpita` → `Propital`）。
3. **剩余网格精度误差（0 P0，仅剩少量 P1/P2）**：
   - 约 **65%** 来自冻结 ImageNet `DINOv2-Small` 对**同模异色变体**天然钝感（`MOE 绿/黑`、`M32 黑/白`、`Fast MT 沙/黑`、`M67/V40`、`THICC 武器箱/物品箱`）。

### 2.2 耗时分布新发现（`cProfile` + 消融实测）
1. **OCR 链路仍是第一大户（占 `51%–64%`）**：高密满仓帧 `Wave1 rec + Wave2/3 拼图 DBNet` 约 `720–1,330ms`。
2. **隐藏 #2 耗时怪兽 — `_fuse_visual_and_shortname()` 单帧吃掉 `206–373ms`**：
   - `price_db.match_short_name()` 在 100 格高密帧被调用 **600+ 次**、纯 Python 消耗 **`~376ms`**（动态 `pool_uids` 绕过缓存 + 对 2,529 个 `1×1` 物品做 O(N) 线性扫描）；
   - `pipeline._get_icon_fg_stats()` 在热路径中从磁盘重复读取几十次 PNG（`33–53ms`）。
3. **经典网格 `grid_detector.py` 性价比已反转（12 帧 676 件已标物消融）**：
   - 经典网格平均耗 **`127ms`**（最高 `239ms`）vs YOLO 平均 **`37ms`**（慢 `3.4×`），但 YOLO 独自已覆盖 **`97.8%`（661/676）**，经典网格唯一增量仅 **`2.1%`（14 件）**。

---

## 3. Phase 4B-Lite：零训练工程收割（预计 Dev `88–90%` / Holdout `82–84%` / P50 `650–800ms`）

### Step 4B-1：消除隐藏 CPU 热点（零风险净省 `200–350ms`）
- **倒排索引重构 `PriceDatabase.match_short_name()`**（`src/tkf_price/data/price_db.py`）：
  - 在 `_DbSnapshot` 预建轻量内存倒排索引：精确归一化表、形近混淆表、中英文 2-gram / 3-gram 倒排桶（按 `(cols, rows)` 分桶或全局位集交集）；
  - 精确/混淆命中 O(1) 返回；模糊查询仅对共享至少一个 n-gram 的少量候选（通常 `< 40` 条，而非 `2,529` 条）跑 RapidFuzz；
  - 将动态 `candidate_uids` 集合规范化后也可安全命中短生命期帧内缓存。
- **预计算前景色彩统计进 `icon_index.npz`**（`src/tkf_price/data/icon_index.py` & `pipeline.py`）：
  - 在 `IconIndexBuilder.build_index()` 构建索引时顺带写入每个物品（含 90° 旋转态）的 6 维前景 Lab/HSV 统计向量 `fg_stats`，`pipeline.py` 运行时直接内存 O(1) 查表，彻底消除热路径 `np.fromfile` 磁盘读 PNG（向下兼容旧 `icon_index.npz` 自动回退原逻辑）。

### Step 4B-2：`0.36ms` 切片闭集 Trie-CTC 前缀束搜索（零新模型，召回 `+2.5~4pp`）
- **已验证架构可行性**：`RapidOCR 3.10+` 的 `eng.text_rec.session(norm_img_batch)` 直接返回 `(B, T=30, V=18710)` post-softmax 概率张量 `preds`，**无需任何新模型或二次推理**。
- **实现方案**（新增 `src/tkf_price/vision/ctc_trie_decoder.py` 并接入 `ocr_engine.py` / `pipeline.py`）：
  1. 提取 `PriceDatabase` 全量中英简称（~5,980 条）的唯一字符集（仅 **~1,000** 字符，映射西里尔同形字母 `сСхМТ → cCxMT` 后 100% 覆盖 `PP-OCRv6` 词表）；
  2. 按 `(cols, rows)` 构建紧凑前缀 Trie（并对 `cols == 1` 的 1 列窄格加入左截断后缀分支如 `Propital → pital`、合并常用历史别名如 `San.XXX`）；
  3. 仅当贪婪 CTC 解码低置信（`< 0.85`）或未能命中词库时，将已算好的 `(T, 18710)` 切片为 `(T, ~1000)`（缩减 `18.7×`）并跑 Top-K 裁剪前缀束搜索（单格实测 **`0.36ms`**，整帧 `< 10ms`）；
  4. **验收门禁**：保持 `0 P0` 与 `0` 负样本误报，重点验证 `Propital`、`gpita`、`显卡`、`止血剂`、`钥匙卡`、`San.xxx` 等顽固样本稳定救回，同时减少 Wave 2 拼图 DBNet 触发次数（再省 `~150–250ms`）。

### Step 4B-3：滚动截半格尺寸放宽 + `background_color` 软加权 + 检视窗原厂先验微调
- **滚动截半格恢复（解锁 ~44 格）**：
  - 仅针对位于容器/面板顶部或底部边界（可能被滚动条截断高度）的格子，当 OCR 以高置信（`>= 0.82`）精确命中全库唯一或极少数合理宽度的物品简称（如 `MBSS`、`M32`、`物品箱`、`Redut-M`、`中继器`、`6L31`），且观测宽高满足 `obs_cols == true_cols`（或旋转一致）且 `obs_rows < true_rows` 时，允许放宽高度匹配并通过局部视觉验证放行。
- **`background_color` 软 Tie-Break（`±0.03–0.05`，严禁硬过滤）**：
  - 实证统计：全库 `cos >= 0.85` 同尺寸视觉近邻中 **`92.1%`** 底色相同，因此 `background_color` 无法替代 Metric Learning 解决 `MOE`/`M32`/`Fast MT` 异色配件，但对 **`10.3%`** 跨稀有度同模钥匙/钥匙卡/臂带（如白卡 `blue` vs 彩卡 `violet` vs `#11SR` `green`）有明确区分度；
  - 需先用帧内空白暗灰格做中性白平衡校准抗 ReShade 色偏，再仅在视觉分接近时施加轻微 `±0.04` 软权重。
- **武器检视窗原厂先验精修**：
  - 对旧汉化通用简称（如 SPEAR 上的 `MCX/MPX` 槽），当某候选仅凭全名子串匹配且非原厂件，而原厂 `defaultPreset` 中存在高视觉相似的合法配件（如 `SIG LSHA` / `SIG LPT`）时，优先校验原厂件，冲击原生 1080p/2K `45/45 = 100%`。

---

## 4. Phase 4B-Full：纯 Apache-2.0 检测器 + 领域微调 + 架构减负（目标 Dev `92%+` / Holdout `87%+` / P50 `< 620ms` / 纯 MIT+Apache-2.0 合规）

> **为什么强烈建议在 Windows 独显机上推进 Phase 4B-Full？**  
> 本阶段包含 3 个离线合成训练任务，在 Windows NVIDIA/AMD 独显机上训练速度快 10–30×，且可直接同步采集团队真实 1080p/2K 游戏内无边框截屏反哺合成域真实感。

### Step 4B-4：纯 Apache-2.0 检测器替代 AGPL-3.0 YOLO + 退役热路径 `grid_detector.py`
- **开源协议目标**：彻底替换当前基于 Ultralytics AGPL-3.0 权重的 `yolo11n_tarkov_grid.onnx`（注意：`YOLO26n` 与 `THU-MIG/yolov10` 同样为 **AGPL-3.0**，不可用于去 AGPL 目标）。
- **2025–2026 纯 Apache-2.0 候选对比与选型**：
  1. **首选：`DEIMv2-Pico`（1.5M / 5.2G）或 `DEIMv2-N`（3.6M / 6.9G）**（`Intellindust-AI-Lab/DEIMv2`，Apache-2.0）：原生 **NMS-free**（天生适合紧邻 `1×1` 物品格不误抑）、Dense O2O 密集目标极强。
     - ⚠️ **两条硬约束**：① **只能选基于 HGNetv2 骨干的 `Pico` / `N`**，严禁选 `S/M/L`（其使用含自定义非 MIT 协议的 Meta DINOv3 骨干）；② 导出与训练需配置 **`num_queries >= 300`** 以覆盖 135+ 格满仓。
  2. **稳健纯 CNN 备选：`RTMDet-tiny`**（OpenMMLab，Apache-2.0，4.9M / 8.1G）或 **`YOLOX-Tiny`**（Apache-2.0）：零 Transformer 算子，在各种中低端 x86 CPU AVX2 上推理极其稳定。
  3. **选型门禁**：在同一份 v2 合成验证集上导出 `1024×1024` ONNX，在 Windows CPU ORT 上实测 **`< 80ms/帧`** 且 115 例集召回不低于 `YOLO11n`（目标 Holdout 难场景再 `+3~5pp`）者胜出。
- **v2 高仿真合成数据引擎（15,000 – 20,000 帧，严格零数据泄露）**：
  - 全部基于 `tarkov.dev` 官方透明图标 + 程序化塔科夫暗灰 UI 渲染，**绝不混入任何评估集真实截图**；
  - 重点补齐 v1 缺失的实机分布：ReShade / PostFX 色偏与暗室低对比度、H.264 / 视频流压缩块噪点、容器上下边缘滚动截半格、3 层以上嵌套背包/胸挂弹窗、窄长比例（`2×3` / `1×3` / `4×1`）与大箱子（`4×4` / `5×5`）、直播间 HUD/弹幕/装备栏标题文字负样本干扰，并增加第 4 类 **`weapon_mod_slot`**（武器检视窗底部 1×1 配件槽）。
- **退役热路径经典网格（净省 `~115–200ms/帧`）**：
  - 当新检测器覆盖掉最后 `2.1%` 唯一经典框后，将默认热路径改为 **「Apache-2.0 检测器主控 + ~8ms 轻量轴线精吸附 (`lock_axis_ticks`)」**，原 2,178 行 `grid_detector.py` 退居无模型降级分支。
- **Release 隐私清洗门禁**：导出新 ONNX 后必须清洗全部 `metadata_props` / `doc_string`，全字节扫描 0 本机路径与用户名，更新 `model_registry.py` SHA-256 后发布 `models-v2`。

### Step 4B-5：领域微调双终局（塔科夫小字 OCR + 硬负样本同模异色 Metric Head）
1. **塔科夫字体微调轻量化 OCR（目标 Wave 1 直通率 `90%+`，整帧 `< 1.0s`）**：
   - 使用塔科夫精确字体组合（英文/数字 Bender Condensed + 8–12px 微软雅黑/思源黑体）+ 塔科夫 9 色单元格底色 + 右下角数字/勾/耐久遮挡 + ReShade/JPEG 降质，离线合成 **~50 万条**短名训练行；
   - 微调 **`PP-OCRv6 Small`** 或 **`OpenOCR / SVTRv2 (RepSVTR)`**（均为 Apache-2.0、纯 CTC 架构，输出词表裁剪至塔科夫 ~1,100 字符），单格 CPU 推理压至 `~1.8–2.5ms`（体积仅 `~6–8MB` ONNX），可与 `4B-2` 的 Trie-CTC 无缝叠加，同时大幅精简 `ocr_engine.py` 中的 35 条手工错字表。
2. **硬负样本同模异色 Metric-Learning 视觉适配器（根治 80–90% 剩余网格 P1/P2）**：
   - 保持现有 **Apache-2.0 `DINOv2-Small INT8`** 底座冻结，仅在其 384 维空间加权特征后训练一个 **`< 0.8MB` 的 `384 → 256` 残差投影头**（或离线微调轻量 `ConvNeXt-Tiny` / `MobileNetV4-Small`）；
   - 训练数据：全库 5,498 个官方透明图标做强仿真增强（加背景色、右上角文字遮挡、右下角图标、90° 旋转、轻度亮度/压缩扰动但**严格保留色相保真**）；
   - 损失函数与采样：**`Multi-Similarity Loss` / `Sub-center ArcFace` + 显式 Hard-Negative Mining**，重点拉大视觉余弦 `>= 0.85` 的同模异色/近亲对间隔（如 `MOE 橄榄绿/黑/FDE`、`M32 黑/白`、`Fast MT 沙/黑`、`M67/V40`、`THICC 武器箱/物品箱`、`完好/损坏 LCD`、`ComTac IV/V/VI`）。

### Step 4B-6：架构模块化与 Windows 体验进阶
- **拆分 3,084 行单体 `vision/pipeline.py`**（含 1,115 行 `_fuse_visual_and_shortname`）：在全量单元测试保护下渐进拆出 `vision/fusion_matcher.py`、`vision/precision_guards.py`、`vision/inspect_graph.py`，外置旧别名与错字配置表。
- **可选 Intel `OpenVINO EP` 加速通道（opt-in）**：为 Intel Core / Core Ultra 玩家提供可选 OpenVINO 推理后端（CPU/核显提速 `1.5×–3×`，不抢占游戏独显），默认安装包仍保持轻量 `onnxruntime` CPU EP。
- **产品小增值（零额外网络请求）**：直接利用 `json.tarkov.dev` 已同步的数据，为任务/藏身处急需物品提供可选紧凑角标提示。

---

## 5. 明确避坑清单（已实测证伪，严禁浪费时间）

| 陷阱项 | 实测 / 第一性原理反证 |
| :--- | :--- |
| **升级 `PP-OCRv6 Small Det` / `PP-OCRv5 Det`** | 暗底塔科夫 24 格拼图实测漏检 43% 文本框（`13/24` vs `v4 Mobile Det` `23/24`）。必须坚守 `PP-OCRv4 Mobile Det`。 |
| **使用 `PP-OCRv5 Server Rec` (81MB)** | 比 `v6 Small` 慢 `4.3×` 且在钥匙卡裁条上高频吐空串。 |
| **调大 RapidOCR CPU `rec_batch_num` 至 16/32** | 实测反而**慢 23%**（按批最大宽 padding + 18k 类大头缓存抖动）。 |
| **引入本地小 VLM / VLM-OCR（`Qwen3-VL` / `PaddleOCR-VL` / `LightOnOCR` / `DeepSeek-OCR` / `Florence-2`）** | 内存 2–8GB、纯 CPU 单次 `3–20s+` 击穿 `< 3s` SLA、存在品名幻觉；仅适合离线数据质检，绝不进主链路。 |
| **换用冻结的 `DINOv3` / `PE-Core` / `SigLIP 2` / `MobileCLIP2`** | `DINOv3` 采用**非 MIT 自定义协议（含门控限制）**；所有通用冻结视觉基座均无法解决同模异色误差。 |
| **采用 `YOLO26n` / `YOLOv10` 或 `DEIMv2-S/M/L`** | 前两者为 **AGPL-3.0**；`DEIMv2-S/M/L` 内含非 MIT 的 `DINOv3` 骨干。纯 Apache-2.0 只选 `DEIMv2-Pico/N (HGNetv2)` 或 `RTMDet-tiny`。 |
| **对 `PP-OCRv6` / `PP-OCRv4 Det` / 检测器盲做 ORT INT8** | 算子 Profile 实测 `51%–70%` 为 `Conv`，动态量化几乎无效、静态量化伤 8–12px 中文小字区分度。 |
| **默认绑定 `TensorRT-RTX` 或 `DirectML`** | 游戏 PC 上会与《逃离塔科夫》抢占独显算力/DX12 队列引发掉帧微卡顿，小条 OCR 的 GPU dispatch 开销甚至高于 CPU。 |
| **依赖 `api.tarkov.dev/graphql` 拉图谱** | 实测经常返回 `HTTP 422`；主通道静态 CDN `json.tarkov.dev` 已内置全量 `properties.slots` / `defaultPreset` / `backgroundColor` / `lastOfferCount`。 |

---

## 6. Windows 开发机衔接与实机验证清单

在 Windows 电脑拉取仓库后，按以下顺序衔接即可立即进入实机验证与 **Phase 4B** 开发：

```powershell
# 1. 拉取最新代码并安装 Windows 完整环境（含 dxcam + dev）
git clone https://github.com/Jeislu/tkf-price.git
cd tkf-price
uv sync --extra windows --extra dev

# 2. 验证基线单元测试与代码规范
uv run pytest -q
uv run ruff check src/ tests/ scripts/

# 3. 首次同步 PvE 物价库（含 565 把武器配件图谱）、图标、视觉索引与 SHA-256 校验模型
uv run tkf-sync --mode pve

# 4. 启动悬浮窗实机体验（游戏设为「无边框窗口 Borderless」）
uv run tkf-price
```

**建议实机优先记录的 4 类真实反馈（直接反哺 4B-1 ~ 4B-5）：**
1. 不同 Windows 桌面 DPI 缩放（`100%` / `125%` / `150%`）下 1080p 与 2K 价签像素对齐精度；
2. 实机高密度仓库/舔包按 `F2` 的真实端到端延迟与游戏帧率波动（核验 CPU 线程数是否零掉帧）；
3. 游戏内自定义 PostFX / 暗光环境 / 滚动截半边缘 / 武器检视双窗的漏标或误标截屏样本；
4. 按 `docs/ROADMAP.md` 第 3–4 节顺序推进：**先用 1–2 天落地 4B-1 ~ 4B-3（零训练收割 `< 800ms`）**，再利用 Windows 独显训练 **4B-4（Apache-2.0 检测器）** 与 **4B-5（塔科夫小字 OCR + 硬负样本色度头）**。
