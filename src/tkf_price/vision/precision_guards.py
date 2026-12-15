"""Step 4B-4 确定性高精度硬安全护栏（从 pipeline.py 独立拆出，100% 纯规则可独立单测）。

职责边界：
- 本模块仅负责**确定性硬底线安全规则**（零 ONNX 推理、零概率校准），任何候选违反本模块规则均被无条件拦截或清洗：
  1. 0₽ / 禁售克隆体、无标签活动重复克隆、以及存在高价跳蚤同名本体时的 <=1000₽ 过时弹药盒重复项淘汰；
  2. 装备栏槽位物理互斥（臂带槽、2×1 狗牌槽、1×1 玩家 ID 狗牌）；
  3. 局部切角与不合法占格防劫持（顶边 2 字符英文截断、单字中文泛称如「卡」严禁子串匹配多字高价钥匙卡、1×1 裸枪、大格防小件模糊劫持）；
  4. 空 OCR 纯视觉高价配件/枪管/钥匙/弹药 P0 硬拦截（杜绝 1,922₽ 枪管无 OCR 误标 110,000₽ 枪管）。
"""

from __future__ import annotations

import re

from tkf_price.data.icon_index import IconIndex, VisualCandidate
from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.models import GridCellBox, ItemRecord

# 旧版汉化/英文客户端简称别名映射
LEGACY_SHORTNAME_ALIASES: dict[str, str] = {
    "rr": "RedRebel",
    "军粮": "Iskra",
    "个人配给口": "Iskra",
    "个人配给": "Iskra",
    "威士": "威士忌",
    "nrg饮料": "MaxEnergy",
    "高级缓冲管": "ARE",
    "防毒": "呼吸面罩",
    "compass": "指南针",
    "gamma箱": "Gamma",
    "beta箱": "Beta",
    "6b3tm-01m": "6B3TM-01",
    "螺旋": "散热器",
    "t座": "T-Plug",
    "9bztgzh": "BZT",
    "9 bzt gzh": "BZT",
    "9pgzh": "P",
    "9 p gzh": "P",
    "9pezh": "P",
    "f-": "F-1",
    "f1": "F-1",
    "6p1sb1-2": "AKM导气",
    "6p1 sb.1-2": "AKM导气",
    "6p1sb.1-2": "AKM导气",
    "magex g30": "G30 MagEx",
}

# 旧版客户端纯类别通配简称 -> (限定标签, 最低视觉分, 最低领先幅度)
GENERIC_CATEGORY_TAGS: dict[str, tuple[str, float, float]] = {
    "战术背包": ("backpack", 0.65, 0.045),
    "防弹头盔": ("helmet", 0.68, 0.05),
    "战术耳机": ("headphones", 0.68, 0.05),
    "运动护目镜": ("glasses", 0.68, 0.05),
    "穿甲弹": ("ammo", 0.82, 0.04),
    "达姆弹": ("ammo", 0.82, 0.04),
}

# 局部切角保护的大装备标签集合
MAJOR_GEAR_TAGS: tuple[str, ...] = (
    "rig",
    "backpack",
    "helmet",
    "armor",
    "gun",
    "preset",
    "container",
)

# 严禁作为单字中文简称去模糊命中高价钥匙卡/多字配件的极泛化单字
NON_SPECIFIC_SINGLE_CJK: frozenset[str] = frozenset(
    {"卡", "箱", "弹", "枪", "头", "甲", "包", "镜", "键", "盒", "管", "托"}
)

# 空 OCR 纯视觉兜底时严禁无文本盲猜 >=10万高价的易混细长/同模类目
PURE_VISUAL_HIGH_VALUE_BLOCK_TAGS: frozenset[str] = frozenset(
    {"mods", "keys", "ammo", "ammoBox"}
)

_AMMO_BASE_CODES: frozenset[str] = frozenset(
    {"bt", "bp", "bs", "ps", "pp", "hp", "us", "prs", "sp", "p", "pst"}
)


def partial_key_prefix(title: str, text: str) -> str:
    """同一图标需要复核的编号前缀。输入为已归一化的标题和读数。"""
    if len(text) < 2 or text == title:
        return ""
    if title.startswith(text):
        suffix = title[len(text):]
        return text if len(suffix) >= 2 and suffix.isdigit() else ""
    # 房号前的区域名漏读时，另一个以相同数字开头的物品也可能成立。
    number = re.search(r"\d{2,}$", title)
    if number and number.start() > 0 and text.startswith(number.group()):
        return number.group()
    return ""


def key_number_evidence(item: ItemRecord, text: str) -> int | None:
    """返回同一名称中读到的编号位数。形近字只提示补读，不能当成具体数字。"""
    if not {"key", "keys"}.intersection(item.tags):
        return None
    observed = normalize_text(text)
    for short in (item.short_name, item.en_short_name):
        name = normalize_text(short)
        if not observed or not name:
            continue
        m = re.fullmatch(r"(\D+)(\d+)(\D*)", name)
        if not m:
            continue
        prefix, digits, suffix = m.groups()
        if not observed.startswith(prefix) or not observed.endswith(suffix):
            continue
        part = observed[len(prefix):len(observed) - len(suffix)]
        if not part or len(part) > len(digits) or not all(ch.isdigit() or ch in "ilosbz" for ch in part):
            continue
        count = sum(ch.isdigit() for ch in part)
        if not count:
            return 0
        # 编号不完整时无法判定缺字位置，保留旧结果。形近字不能掩盖明确的相反读数。
        if len(part) != len(digits) or any(ch.isdigit() and ch != d for ch, d in zip(part, digits, strict=True)):
            continue
        return count
    return None


def is_dogtag_item(item: ItemRecord | None) -> bool:
    """判断物品是否为 PMC 狗牌。"""
    if item is None:
        return False
    return "狗牌" in item.name or "dogtag" in item.en_name.lower()


def is_dogtag_2x1_slot_ocr(cell: GridCellBox, raw_lower: str) -> bool:
    """左侧装备栏 2×1 狗牌槽（USEC/BEAR）严禁误匹配成 1×2 旋转干员玩偶。"""
    return cell.cols == 2 and cell.rows == 1 and raw_lower in ("usec", "bear")


def is_dogtag_1x1_player_id_guard(
    cell: GridCellBox,
    raw_lower: str,
    top_visual_item: ItemRecord | None,
    top_visual_score: float,
) -> bool:
    """1×1 狗牌上印有任意玩家 ID，严禁将玩家名模糊匹配成高价臂带或弹药盒。"""
    return (
        cell.cols == 1
        and cell.rows == 1
        and is_dogtag_item(top_visual_item)
        and top_visual_score >= 0.72
        and raw_lower not in ("usec", "bear", "狗牌")
    )


def is_top_edge_short_english_clipped(
    cell: GridCellBox,
    frame_h: int,
    raw_stripped: str,
) -> bool:
    """滚动顶边截断局部宽格（仅露 <=2 字符英文）禁用模糊匹配防误标小配件。"""
    return (
        cell.y <= max(36, int(round(frame_h * 0.08)))
        and cell.rows == 1
        and cell.cols >= 2
        and len(normalize_text(raw_stripped)) <= 2
        and not any("\u4e00" <= ch <= "\u9fff" for ch in raw_stripped)
    )


def normalize_legacy_shortname(
    *,
    cell: GridCellBox,
    raw_stripped: str,
    top_visual_item: ItemRecord | None,
    top_visual_score: float,
    db: PriceDatabase,
    icon_index: IconIndex,
    bgr_crop: object,
) -> str:
    """归一化旧版客户端简称别名、枪管毫米前缀、俄系弹药 gs/gzh 后缀与自定义改枪预设后缀。"""
    raw_lower = raw_stripped.lower()
    if (
        cell.cols == 1
        and cell.rows == 1
        and raw_lower in ("f-", "f", "e", "if", "fl")
        and top_visual_item is not None
        and top_visual_item.short_name == "F-1"
        and top_visual_score >= 0.52
    ):
        clean_ocr_raw = "F-1"
    elif raw_lower == "m88" and cell.cols == 1 and cell.rows == 1:
        m80_uids = [it.uid for it in db.candidates_by_dims(1, 1) if it.short_name in ("M80", "M882")]
        m_sc = icon_index.score_specific_uids(bgr_crop, 1, 1, m80_uids)  # type: ignore[arg-type]
        best_m = max(m80_uids, key=lambda u: m_sc.get(u, -1.0)) if m80_uids else ""
        best_it = db.get(best_m) if (best_m and m_sc.get(best_m, -1.0) >= 0.45) else None
        clean_ocr_raw = "M80" if (best_it is not None and best_it.short_name == "M80") else raw_stripped
    else:
        clean_ocr_raw = LEGACY_SHORTNAME_ALIASES.get(raw_lower, raw_stripped)

    area_cells = cell.cols * cell.rows
    if area_cells >= 4 and raw_lower == "m2":
        clean_ocr_raw = "ANA M2"
    elif area_cells >= 2 and raw_lower == "f5":
        clean_ocr_raw = "F5 弹簧刀"

    # 枪管旧汉化毫米前缀剥离（如 "260毫米AR-15..." -> 'AR-15...'）
    if area_cells >= 2 and "毫米" in clean_ocr_raw:
        mm_stripped = re.sub(r"^\d*毫米\s*", "", clean_ocr_raw)
        if mm_stripped != clean_ocr_raw and len(mm_stripped) >= 4 and mm_stripped[0].isascii():
            clean_ocr_raw = mm_stripped

    # 剥离俄系弹药盒/散弹后缀 " gs" / " gzh"（如 "BT gS" -> "BT"）
    if area_cells <= 2 and not any("\u4e00" <= ch <= "\u9fff" for ch in clean_ocr_raw):
        norm_tmp = normalize_text(clean_ocr_raw)
        if len(norm_tmp) in (4, 5) and (norm_tmp.endswith("gs") or norm_tmp.endswith("gzh")):
            base_ammo = norm_tmp[:-3] if norm_tmp.endswith("gzh") else norm_tmp[:-2]
            if base_ammo in _AMMO_BASE_CODES:
                clean_ocr_raw = base_ammo.upper()

    # 玩家自定义改枪预设后缀剥离（保留官方预设，仅在整串未 >=94 命中时截断为武器名）
    if area_cells >= 4 and " " in clean_ocr_raw:
        toks = [t for t in clean_ocr_raw.split() if t]
        if len(toks) >= 2 and not db.match_short_name(
            clean_ocr_raw, candidate_uids=None, limit=1, min_score=94.0
        ):
            for cand_prefix in (" ".join(toks[:2]), toks[0]):
                if len(normalize_text(cand_prefix)) < 3:
                    continue
                g_hits = db.match_short_name(cand_prefix, candidate_uids=None, limit=4, min_score=98.0)
                if any(("gun" in it.tags or "preset" in it.tags) and it.best_price > 0 for it, _ in g_hits):
                    clean_ocr_raw = cand_prefix
                    break

    return clean_ocr_raw


def is_armband_slot_header(slot_hdr: str) -> bool:
    """判断格顶标题栏文本是否明确表示角色/尸体装备栏的『臂带』槽。"""
    hdr_clean = slot_hdr.strip(" >|:")
    return (
        "臂带" in hdr_clean
        or "armband" in hdr_clean.lower()
        or (
            "带" in hdr_clean
            and len(hdr_clean) <= 4
            and not any(k in hdr_clean for k in ("背包", "装备", "护甲", "武器", "胸挂", "安全", "口袋"))
        )
    )


def build_clone_filter_sets(
    matches: list[tuple[ItemRecord, float]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """收集同名规范/可交易/高价弹药包集合，供确定性克隆体淘汰使用。"""
    tradable_names = {
        it.name for it, _ in matches if it.best_price > 1000 and "noFlea" not in it.tags
    }
    tagged_canonical_names = {
        it.name for it, _ in matches if it.best_price > 0 and len(it.tags) > 0
    }
    tradable_en_shorts = {
        normalize_text(it.en_short_name)
        for it, _ in matches
        if it.best_price > 1000 and it.en_short_name
    }
    valued_ammo_box_names = {
        it.name for it, _ in matches if "ammoBox" in it.tags and it.best_price > 1000
    }
    return tradable_names, tagged_canonical_names, tradable_en_shorts, valued_ammo_box_names


def is_dead_clone_candidate(
    item: ItemRecord,
    *,
    tradable_names: set[str],
    tagged_canonical_names: set[str],
    tradable_en_shorts: set[str],
    valued_ammo_box_names: set[str],
) -> bool:
    """判定候选是否为应无条件淘汰的死克隆体（无标签活动克隆、0₽/禁售克隆、<=1000₽ 过时弹药盒重复项）。"""
    # 1) 存在同名带标签主体的无标签重复克隆（如活动任务版 U盘 tags=[] 10万 vs 真实 barter 2.4万）
    if not item.tags and item.name in tagged_canonical_names:
        return True
    # 2) 存在同名可交易本体的 0₽/禁售克隆体（含禁售弹药包拆包后仍优先同名可上跳蚤弹药包）
    if (
        "noFlea" in item.tags
        and "安全箱" not in item.name
        and (
            ((item.best_price <= 1000 or "ammoBox" in item.tags) and item.name in tradable_names)
            or (item.best_price == 0 and normalize_text(item.en_short_name) in tradable_en_shorts)
        )
    ):
        return True
    # 3) 过时 450₽ 弹药包重复条目（无 noFlea 标签但跳蚤价为 0，而库内存在同名 >1000₽ 有效弹药包，如 5.45 US/PS 120发装）
    if (
        "ammoBox" in item.tags
        and item.best_price <= 1000
        and item.flea_price <= 0
        and item.name in valued_ammo_box_names
    ):
        return True
    return False


def fails_hard_candidate_guard(
    *,
    item: ItemRecord,
    text_score: float,
    area_cells: int,
    norm_ocr_raw: str,
    has_cjk: bool,
    observed_ammo_stack: int,
    global_exact_major: list[ItemRecord],
    v_score: float,
    det_comb: float,
    abs_c: float,
    has_abs_c: bool,
    has_exact_in_matches: bool,
    is_promoted_prefix: bool,
    visual_cands: list[VisualCandidate],
) -> bool:
    """确定性候选硬安全护栏：任一不合法物理/维度/文本条件命中即淘汰，绝不参与后续打分。"""
    # 1) 同名弹药口径堆叠上限物理剪枝
    if observed_ammo_stack > 1 and "ammo" in item.tags and item.stack_max_size < observed_ammo_stack:
        return True
    # 2) 低分模糊或单字母英文严禁误中弹药盒/散弹（仅放行 1×1 散弹精确简称 "P" 且 text_score >= 99.0，严禁单字母命中弹药盒）
    if "ammoBox" in item.tags and text_score < 80.0:
        return True
    if (not has_cjk) and len(norm_ocr_raw) <= 1 and ("ammoBox" in item.tags or "ammo" in item.tags):
        is_exact_1char_p_ammo = (
            area_cells == 1
            and "ammo" in item.tags
            and "ammoBox" not in item.tags
            and text_score >= 99.0
            and normalize_text(item.short_name) == "p"
            and norm_ocr_raw == "p"
        )
        if not is_exact_1char_p_ammo:
            return True
    # 3) 1×1 格严禁模糊 OCR 命中裸枪机匣
    if area_cells == 1 and "gun" in item.tags and text_score < 98.0:
        return True
    # 4) 大格面积跨桶保护：>=4 格严禁被面积不足 55% 的小件在低视觉+低文本下劫持
    item_area = max(1, item.width * item.height)
    if area_cells >= 4 and item_area <= area_cells * 0.55 and v_score < 0.25 and text_score < 92.0:
        return True
    # 5) 局部切角保护：小格 OCR 精确命中 >=4 格大装备时，同简称小配件须强视觉证实 (>=0.55)
    if (
        global_exact_major
        and area_cells <= 2
        and any(k in item.name for k in ("臂带", "盔罩", "防尘盖", "导轨"))
        and max(v_score, det_comb) < 0.55
    ):
        return True
    # 6) 2 字符超短英文严禁模糊命中 >=4 字符物品
    if (
        (not has_cjk)
        and len(norm_ocr_raw) <= 2
        and text_score < 95.0
        and len(normalize_text(item.short_name)) >= 4
    ):
        return True
    # 7) 单字中文严格全等保护（彻底消灭 OCR 截断成「卡」借 partial_ratio=100 误中 90万「绿卡」P0！）：
    #    1 字中文只能匹配自身完整简称就是该单字的物品（如 斧/水/书/药/碱），绝不允许子串匹配多字高价物品！
    if has_cjk and len(norm_ocr_raw) == 1:
        item_norm_sn = normalize_text(item.short_name)
        if item_norm_sn != norm_ocr_raw:
            return True
        if norm_ocr_raw in NON_SPECIFIC_SINGLE_CJK and item.best_price >= 50_000:
            return True
    # 8) 旧版通用简称 "钥匙" 防误标具名高价钥匙
    if norm_ocr_raw == "钥匙":
        if normalize_text(item.short_name) != "钥匙":
            return True
        if has_abs_c and abs_c < 0.62:
            return True
    # 9) 通用简称 "臂带" 在装备栏暗影槽视觉呈负相关时严禁猜高价绝版臂带
    if norm_ocr_raw == "臂带" and det_comb < 0.05 and item.best_price >= 10_000:
        return True
    # 10) 候选池已有精确简称命中时，严禁低分模糊子串截胡
    if has_exact_in_matches and text_score < 90.0 and not is_promoted_prefix:
        return True
    # 11) 高视觉垄断防模糊文本反客为主
    eff_text_score = 99.5 if is_promoted_prefix else text_score
    if (
        eff_text_score < 96.0
        and visual_cands
        and visual_cands[0].score >= 0.85
        and visual_cands[0].uid != item.uid
        and (visual_cands[0].score - max(v_score, det_comb)) >= 0.20
    ):
        return True
    return False


def is_pure_visual_high_value_blocked(
    item: ItemRecord | None,
    top1: VisualCandidate | None,
    margin: float,
    ocr_text: str,
) -> bool:
    """无有效 OCR 证实时的纯视觉高价安全护栏：严禁标点/单字噪点或失败矛盾 OCR 绕过，拦截易混配件/枪管/钥匙/弹药 >=10 万盲猜。"""
    if item is None or top1 is None:
        return False
    if item.best_price < 100_000:
        return False
    # 仅当 OCR 规范化文本具备 >=2 位有效字符且与物品中英文简称存在真实子串印证时才视为 OCR 证实；
    # 空文本、标点符号（如 ">"）、单字母噪点（如 "t"）以及融合失败的矛盾文本一律不放行！
    norm_ocr = normalize_text(ocr_text)
    if len(norm_ocr) >= 2:
        sn_zh = normalize_text(item.short_name)
        sn_en = normalize_text(item.en_short_name)
        if (sn_zh and (norm_ocr in sn_zh or sn_zh in norm_ocr)) or (
            sn_en and (norm_ocr in sn_en or sn_en in norm_ocr)
        ):
            return False
    if any(t in PURE_VISUAL_HIGH_VALUE_BLOCK_TAGS for t in item.tags):
        return not (top1.score >= 0.94 and margin >= 0.18 and not top1.has_visual_twin)
    return False
