# 普通物资数量文字专项

本集只生成纯色小块、通用数字和非数量文字，用于普通物资及游戏币的数量 OCR 开发回归。没有游戏图标、真实截图、线上价格或人工标注。它不衡量物品识别、整屏 F2、真实游戏准确率或 Windows 性能，也不能代替正式发布评测。

[`manifest.json`](manifest.json) 独立列出数量、上限、单价、总金额和应显示的单价文字。30 个语义输入按 1080/1440/2160 的裁片比例、sans/mono 两款字体、clean/dim_blur 两种外观展开为 **360 项**；180 个多件正例与 180 个单件/负例。字体由执行者显式提供，缺少字体或模型即阻塞，不联网下载或默默替换。

[补充集](additional.json) 使用另外 30 个语义输入、4 种裁片比例（1.125、1.5、1.75、2.25）、两款字体和两种外观，共 **480 项**。其中普通物资 416 项，游戏币 64 项。基础集与补充集共 60 组输入和 840 个变体，不能当作 840 张独立截图。

基础集普通数量覆盖 2、10、20、99、100、999，包含边界上限；游戏币覆盖 1037、10000、181664、236164、500000、千分空格/窄空格/逗号及 K 缩写。四个长数字在 dim_blur 变体中额外压低首位数字亮度，共 24 项。负对照包含显式单件、空白、V 笔画、资源比值、混合字母、越界数字、小数和负号；预期默认数量均为 1，禁止截尾或从非数量文字抽取倍率。

数量由真实 `OcrEngine.read_stack_count()` 读取，OCR 输出与裁片哈希透明记录。已知合成单价通过真实 `build_overlay_tag()`、区域汇总、扫描历史函数检查数量、单价文字、总金额与数量提醒。单价是测试 fixture，不能作为市场报价证据。区域的单件检查显式使用 `min_items=1`，默认双件汇总和每格显示另有单元测试。整个过程不启动游戏或 GUI。

从仓库目录运行，替换本地路径；两次 A/B 必须使用同一脚本、manifest、字体文件、模型、依赖和平台：

```sh
.venv/bin/python scripts/eval_stack_counts.py run \
  --repo . --models /path/to/local/models \
  --font-sans /path/to/sans.ttf --font-mono /path/to/mono.ttf \
  --out /path/to/new/output-directory
.venv/bin/python scripts/eval_stack_counts.py compare \
  --baseline /path/to/baseline --candidate /path/to/candidate \
  --out /path/to/new/comparison.json
```

运行补充集时，在 `run` 命令中加入 `--manifest benchmarks/stack_counts/additional.json`，在两次运行中使用相同的另一组字体和独立输出目录。本次补充集使用 Tahoma 和 Monaco，仓库不分发字体。

模型须是项目注册的 `ch_PP-OCRv4_det_mobile.onnx` 与 `PP-OCRv6_rec_small.onnx`，脚本逐文件校验 SHA-256，并要求真实 CPU session 和 small recognizer。Python socket 的 DNS/connect/sendto 被禁用；这不是内核网络隔离。输出目录必须不存在，保留每次失败和重试；样本、trace 和报告留在工作目录，不提交生成的图片或模型。

`run` 完成写入原始 `cases.jsonl`、独立 `manifest.json`、样本图片及 `report.json`。退出码 0 只表示评测完整执行，**不表示全部识别正确**。报告分别列 exact、漏多件为 1、错误多件、单件/负例虚增、至少 5 倍数量差和 F2 金额/显示错误，并按分支、比例、字体、外观、条件分组；初始化与数量阶段 P50/P95/Max 单列。

`compare` 重算原始证据和摘要、检查图像及真值一致，要求没有正确到错误退化、没有数量倍数误差加重、没有 F2 金额/显示退化；失败退出码为 1。相同失败仍可满足“未退化”，只有 `improvements` 非空才有这批可见 dev 样本上的改善证据。所有失败仍保留在分母中，默认 1 不等于确认了单件。

数量格式/置信策略及 OCR 到金额的隔离测试：

```sh
.venv/bin/python -m pytest -q tests/test_stack_reading.py tests/test_stack_benchmark.py
```

上述单元测试替换模型推理，不能用于声称真实 OCR 精度。对本集的任何调参都属于 dev 工作；本集没有冻结盲测性质。
