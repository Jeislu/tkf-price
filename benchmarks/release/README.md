# Windows 识别回归

[Windows 工作流](../../.github/workflows/build-windows.yml) 的正式路径在干净目录生成同一套自动真值，先用独立检出的旧版作为对照，再用当前代码调用 [正式构建脚本](../../scripts/build_windows_release.py)。基线提交固定在工作流的 `REFERENCE_SHA`。候选和基线使用同一个评分器、相同的图片和物资库，所有识别运行离线完成。脚本不接受本地试跑冒充正式成绩。

## 可复现的评测资源

从仓库根目录运行，输出必须是尚不存在的新目录。首次准备需要联网，命令会校验图标、模型和字体。所有文件留在开发机或 CI 工作目录。已有缓存时可以去掉 `--fetch` 禁止下载。

```bash
uv run python scripts/prepare_release_eval.py --cache build/asset-cache --output release-eval --fetch
uv run python scripts/eval_public_inventory.py --data-dir release-eval/data --fetch --run
```

- [catalog.jsonl](catalog.jsonl) 从 [tarkov.dev PvE 目录](https://json.tarkov.dev/pve/items) 及中英文本地化数据提取 586 种普通物资与 3 种货币的必要字段。每条包含公开图标的 SHA-256 和固定商人价。只用于复现，不能当作当前市场价格。图标从 `assets.tarkov.dev` 按 UID 获取，模型使用项目中已有的[校验清单](../../src/tkf_price/data/model_registry.py)。内容变更会停止准备，不能直接用新文件替代旧文件。
- 固定 [Noto Sans CJK SC Regular](https://github.com/notofonts/noto-cjk/blob/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf)（[SIL OFL 1.1](https://github.com/notofonts/noto-cjk/blob/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/LICENSE)）用于绘制中文、数字和英文。仅在生成测试数据时使用。
- 固定种子 `841723`。每类 4 帧，包含 1080p、2K、相似钥匙、滚动截断、窗口遮挡、压缩与色彩扰动共 24 个正例，另有菜单、商人、市场和室外场景共 4 个负例。固定合成样本可以复现已知条件，不能代表玩家实战。
- `--record-reference` 仅用于独立、干净的旧版检出目录。按工作流指定 `PYTHONPATH` 后从当前仓库调用评分脚本，核对加载的源码提交，记录基线，无发布判定。准备候选构建前须清除旧版路径。测试运行使用索引、实际模型状态和逐帧 SHA-256，记录在 Actions 的 `recognition-evidence` 中。
- 发布脚本还会运行单独的回归门禁、离线启动自检和随包地图校验。[公开物资集](../public_inventory/README.md) 的部分标签只供检查已核对的区域，不能用于全图计价。

## 覆盖率与同图钥匙

`all_visible` 保留全部可见、有价物品的数量、实际贴标数和覆盖率，包含同图钥匙。`primary.coverage` 沿用可区分物品的口径，比较前后版本时最多允许下降 1 个百分点。两项都应查看。显示出来的歧义价签始终参与价格错误、严重错误、数量和物品身份统计。

仅凭单格无法区分某些钥匙。生成器独立检查不可堆叠的 1×1 钥匙，要求原始 RGBA 像素及尺寸、绘制的中文简称、底色和影响角标的物品标签集合全部相同，且组内最高价至少是最低价的两倍。这类物品标记为 `is_exact_price_twin`，纳入歧义组，不扩大可接受的价格范围。单格回放中给这类物品猜价会阻止发布，包括碰巧猜对的情况。实际使用时可通过悬浮提示或详情页的全名消歧。
