# 公开物资识别回归集

本版冻结 **139 个物资区域、82 种物品**，用来查找单格检索、窗口判断、物品定位和价签识别中的问题。物资外观来自公开数据。原图的游戏模式、版本和显示设置未经确认，应用只使用 PvE 物价。

| 入口 | 范围 | 样本 | 能回答的问题 |
|---|---|---:|---|
| 随仓库的 [cells.png](cells.png) | 13 种 1×1 物资 | 21 | 已知物资边框，索引前 1、前 5 个候选是否包含正确 UID |
| 两张中文物资箱局部图 | 39 + 21 个区域 | 60 | 局部图片进入识别流程后能否找对物品 |
| 两张中文仓库全屏图 | 50 + 8 个区域 | 58 | 正常 F2 能显示多少个已核对的物品，跳过界面判断又能显示多少 |

## 复现

从仓库根目录运行。首条只验清单、图集和已有缓存。第二条从固定的 GitHub 提交下载四张缺失的公开原图，逐一校验文件和物资区域。不会上传用户截图。后两条使用 `tkf-sync` 生成的本地图标或完整数据，评测前请准备好模型。支持指定 `--data-dir` 和 `--cache-dir`。

```bash
uv run python scripts/eval_public_inventory.py
uv run python scripts/eval_public_inventory.py --fetch
uv run python scripts/eval_public_inventory.py --icons
uv run python scripts/eval_public_inventory.py --run
```

默认缓存和报告在 `data/public_inventory/`。缺失原图会阻止 `--run`，损坏的已有缓存不会被自动覆盖。`--run` 在独立副本中读取数据库、索引、图标和模型。可用 [固定的评测资源](../release/README.md) 替代日常更新的本地数据，保持两次对照一致。

**如何读报告**　每个已核对的区域按 IoU 从高到低与实际显示的价签一对一匹配，要求 IoU ≥ 0.45。`correct` 计 UID 一致，`wrong` 计 UID 不符，`missed` 计未匹配。其余价签记作 `unscored`，其中可能包含重复价签或未标物品，无法据此判断误报。分别查看 `f2` 和 `ungated`。只对后者正确的区域，应先检查窗口判断。局部图不具备完整屏幕的界面特征。已知框检索跳过了界面判断、物品检测和完整识别流程。

这些区域是经过强信号筛选的部分自动标签。同一来源会包含类似画面，自动核对也可能共同犯错。请勿据此估算玩家实战准确率、全屏误报率、整体覆盖率、数量或报价准确率。该集已公开，不可充当盲测或价格发布门禁。

## 来源与许可

- [tarkov scanner · barter_items_clean v1](https://universe.roboflow.com/tarkov-scanner/barter_items_clean/dataset/1)，Roboflow Universe，随包标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。COCO 归档 SHA-256 为 `dc37249d5688d745fbb8829fbb8ba9d8ab76468a86f2bb9516113f35a7c1be1c`，保留 18 格。
- [tarkov scanner · new v1](https://universe.roboflow.com/tarkov-scanner/new-qnk0g/dataset/1)，Roboflow Universe，随包标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。COCO 归档 SHA-256 为 `72284effcf1febcfb3516a471fdea6f9fbf6602a8e5ddef8e300b8cfddba0ce6`，保留 3 格。
- 以上两份图像按公开 COCO 边框取整、裁切、筛选、去重，保留原分辨率并无损排列成图集。图集与对应的来源标注继续按 CC BY 4.0 提供。游戏原始美术和商标归其各自权利人所有，来源网站和作者未为本项目背书。
- [OatmeaILL/tarkov-mcp 的四张中文原图](https://github.com/OatmeaILL/tarkov-mcp/tree/7d657a12a041ee6f32e92c32f5a2c63aa51c8270/tests/samples) 只记录引用、SHA-256 和独立生成的普通物资标签，仓库不再分发原图。`--fetch` 从原仓库直接读取。
- [manifest.json](manifest.json) 记录 UID、名称、边框、来源和自动核对分数。`bbox` 为原图或图集左上角起算的 x、y、宽、高，单位为像素。`source_bbox` 指裁切前的原图坐标。`pixels` 为小端 uint32 宽、高后接逐行 BGR8 像素的 SHA-256。

## 标签形成过程

1. Roboflow 两个来源共有 11,125 和 2,113 个原始框。只取能唯一对应普通单格物资、边框完整且尺寸合适的条目。第二个来源排除增强的训练分区。同类中心区域近重复先去重，分来源限制重复类别频数，得到 140 和 56 个候选。外部类别必须与独立核对结果一致。第三个来源的母图有重合，未计入。原始训练和验证分区存在重复风险，不按这些分区报告泛化性能。
2. 先对四张中文图用几何格线和横纵周期提议 540 个框，267 个通过模板。再对包括这四张在内的 14 张公开图片补充局部四边格线提议。每图至多取 500 个局部峰值，连同其他来源常规格线共生成 2,792 个候选，排除与上一轮重叠的区域后新增 131 个通过模板。没有使用待测 F2 输出挑选标签。
3. 在固定普通物资库中，以每格 48 像素的透明度掩模 Lab 模板比对，要求首选得分 ≥ 0.56 且领先 ≥ 0.03。COCO 框允许有限尺度与平移校正，仅用于核对。原始裁片经独立的 PP-OCRv6 medium 读取，置信度 ≥ 0.65 且规范化中英文名称唯一精确匹配。再由本地 [Qwen3-VL-4B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-4bit/tree/2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b) 在随机打乱的 8 个同尺寸候选和未知选项中独立选择。模型看不到排名、报价和 OCR 答案。三路一致才保留。视觉模型只用于离线准备，运行插件无需安装。
4. 第一批公开原图 196 个进入最终核对，194 个一致。补充批次 57 个进入、56 个一致。按物品 UID 在所有来源内比较中心区域，先排除相同像素，再将内部区域缩放到 24×24 排除通道平均绝对差 < 4 的近重复。去重后每图至少要有 5 个标签。四张中文图从 244 个一致区域中剔除 7 个完全重复、119 个近重复，保留 118 个。其他来源每张只有 1–3 个一致区域，均未进入计分。
