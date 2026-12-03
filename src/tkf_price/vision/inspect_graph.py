"""Step 4B-4 武器检视配件兼容图谱与原厂先验模块（从 weapon_inspector.py 拆出，独立可测）。

职责边界：
- 维护武器口径识别与通用弹匣口径家族映射（6.8x51↔7.62x51、.366↔7.62x39、.300↔5.56x45）；
- 提供武器配件 OCR 双语/单位规范化扩展（寸↔"、气道↔活塞、F/R↔准星/照门等）；
- 封装武器合法配件闭包（`legal_mods`）与原厂默认预设先验（`defaultPreset`）的候选召回与兼容性加权计算。
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from tkf_price.data.price_db import PriceDatabase, normalize_text
from tkf_price.models import ItemRecord

MOD_CONFUSABLE_TRANS = str.maketrans(
    {"0": "o", "q": "o", "1": "l", "i": "l", "5": "s", "8": "b", "7": "f"}
)
MOD_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
MAG_CAP_RE = re.compile(r"(\d{1,3})\s*(?:发|-?round)", re.IGNORECASE)

CALIBER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("9x19", re.compile(r"9\s*[x×]\s*19", re.IGNORECASE)),
    ("9x18", re.compile(r"9\s*[x×]\s*18", re.IGNORECASE)),
    ("9x21", re.compile(r"9\s*[x×]\s*21", re.IGNORECASE)),
    ("9x39", re.compile(r"9\s*[x×]\s*39", re.IGNORECASE)),
    (".45", re.compile(r"(?:\.45|45\s*acp|11\.43\s*[x×]\s*23)", re.IGNORECASE)),
    (".366", re.compile(r"(?:\.?366\s*tkm|\.366)", re.IGNORECASE)),
    ("5.56x45", re.compile(r"5\.?56\s*[x×]\s*45|556\b", re.IGNORECASE)),
    ("5.45x39", re.compile(r"5\.?45\s*[x×]\s*39|545\b", re.IGNORECASE)),
    ("7.62x39", re.compile(r"7\.?62\s*[x×]\s*39", re.IGNORECASE)),
    ("7.62x51", re.compile(r"7\.?62\s*[x×]\s*51|\.308\b", re.IGNORECASE)),
    ("7.62x54", re.compile(r"7\.?62\s*[x×]\s*54", re.IGNORECASE)),
    ("6.8x51", re.compile(r"6\.?8\s*[x×]\s*51", re.IGNORECASE)),
    (".300", re.compile(r"\.300\s*(?:blk|blackout)?", re.IGNORECASE)),
    ("4.6x30", re.compile(r"4\.?6\s*[x×]\s*30", re.IGNORECASE)),
    ("5.7x28", re.compile(r"5\.?7\s*[x×]\s*28", re.IGNORECASE)),
    ("12g", re.compile(r"(?:12\s*(?:铅径|gauge|ga|x70)|12/70)", re.IGNORECASE)),
    ("20g", re.compile(r"(?:20\s*(?:铅径|gauge|ga|x70)|20/70)", re.IGNORECASE)),
    (".338", re.compile(r"\.338", re.IGNORECASE)),
    (".50", re.compile(r"(?:\.50\s*(?:ae|bmg)|12\.7\s*[x×]\s*55)", re.IGNORECASE)),
)


def extract_calibers(text: str) -> set[str]:
    """从武器或配件中英文名称中提取标准化口径集合。"""
    out: set[str] = set()
    if not text:
        return out
    for cal, pat in CALIBER_PATTERNS:
        if pat.search(text):
            out.add(cal)
    return out


def expand_compatible_calibers(weapon_calibers: set[str], *, is_magazine: bool) -> set[str]:
    """按塔科夫真实通用弹匣口径家族扩展兼容口径集。"""
    eff = set(weapon_calibers)
    if is_magazine:
        if "6.8x51" in eff:
            eff.add("7.62x51")
        if ".366" in eff:
            eff.add("7.62x39")
        if ".300" in eff:
            eff.add("5.56x45")
    return eff


def expand_mod_ocr_queries(ocr_text: str) -> list[str]:
    """通用双语单位/后缀规范化扩展（英寸↔寸、毫米↔mm、前后准星 F/R、折叠托/导轨缩写）。"""
    raw = ocr_text.strip()
    variants: list[str] = [raw]
    if "寸" in raw:
        variants.append(raw.replace("英寸", '"').replace("寸", '"'))
    if "气道" in raw:
        variants.append(raw.replace("气道", "活塞"))
    elif "气" in raw:
        variants.append(re.sub(r"气.*$", "活塞", raw))
    low = raw.lower()
    if low.endswith(" f"):
        variants.append(raw[:-2].strip() + " 准星")
        variants.append(raw[:-2].strip() + " front")
    elif low.endswith(" r"):
        variants.append(raw[:-2].strip() + " 照门")
        variants.append(raw[:-2].strip() + " rear")
    if "fold" in low:
        variants.append(re.sub(r"fold\.?", "枪托", raw, flags=re.IGNORECASE))
    if "bot" in low:
        variants.append(re.sub(r"bot(?:tom)?", "底导轨", raw, flags=re.IGNORECASE))
    if "sid" in low:
        variants.append(re.sub(r"sid(?:e)?", "侧导轨", raw, flags=re.IGNORECASE))
    out: list[str] = []
    for v in variants:
        vs = v.strip()
        if vs and vs not in out:
            out.append(vs)
    return out


def resolve_weapon_mod_scope(
    db: PriceDatabase,
    weapon_item: ItemRecord,
    all_mod_uids: tuple[str, ...],
) -> tuple[tuple[str, ...], list[ItemRecord], frozenset[str]]:
    """查询目标武器的合法配件闭包 `legal_mods` 与原厂默认件集合 `default_mod_set`。"""
    legal_mod_set = (
        db.legal_mods_for_weapon(weapon_item.uid)
        if hasattr(db, "legal_mods_for_weapon")
        else frozenset()
    )
    default_mod_set = (
        db.default_preset_mods_for_weapon(weapon_item.uid)
        if hasattr(db, "default_preset_mods_for_weapon")
        else frozenset()
    )
    if legal_mod_set:
        allowed_set = set(legal_mod_set) | set(default_mod_set)
        scoped_uids = tuple(
            u
            for u in all_mod_uids
            if (u in allowed_set) or ((it := db.get(u)) is not None and "ammo" in it.tags)
        )
        mod_uids = scoped_uids if scoped_uids else all_mod_uids
    else:
        mod_uids = all_mod_uids
    mod_items_all = [it for u in mod_uids if (it := db.get(u)) is not None]
    return mod_uids, mod_items_all, frozenset(default_mod_set)


def recall_mod_candidates(
    *,
    db: PriceDatabase,
    ocr_text: str,
    mod_uids: tuple[str, ...],
    mod_items_all: list[ItemRecord],
    weapon_tokens: set[str],
    has_q_vec: bool,
    default_mod_set: frozenset[str] = frozenset(),
) -> tuple[list[tuple[ItemRecord, float]], float]:
    """四阶段武器配件槽候选召回（DB 简称 + 词序/形近补召 + 同平台词 + `defaultPreset` 原厂先验兜底）。"""
    queries = expand_mod_ocr_queries(ocr_text)
    cand_text: dict[str, tuple[ItemRecord, float]] = {}

    # A) DB 简称索引召回（跨全尺寸合法 mod_uids）
    for q in queries:
        for it, sc in db.match_short_name(q, candidate_uids=mod_uids, limit=14, min_score=58.0):
            prev = cand_text.get(it.uid)
            if prev is None or sc > prev[1]:
                cand_text[it.uid] = (it, float(sc))

    # B) 词序无关 + 形近字符混淆补召回
    q_low_main = ocr_text.strip().lower()
    q_space_main = re.sub(r"[/\\]+", " ", q_low_main).strip()
    q_norm_main = normalize_text(ocr_text)
    q_conf_main = q_norm_main.translate(MOD_CONFUSABLE_TRANS)
    q_tok_list = [t for t in re.findall(r"[a-z0-9\u4e00-\u9fff]+", q_space_main) if len(t) >= 2]
    q_conf_toks = [t.translate(MOD_CONFUSABLE_TRANS) for t in q_tok_list]
    top_sc_so_far = max((sc for _, sc in cand_text.values()), default=0.0)
    if top_sc_so_far < 94.0 and len(q_norm_main) >= 3:
        for it in mod_items_all:
            sn_raw = it.short_name or ""
            esn_raw = it.en_short_name or ""
            s_conf = 0.0
            for raw_sn in (sn_raw, esn_raw):
                ns = normalize_text(raw_sn)
                if ns and len(ns) == len(q_conf_main) and ns.translate(MOD_CONFUSABLE_TRANS) == q_conf_main:
                    s_conf = 96.5
                    break
            if s_conf > 0.0:
                prev = cand_text.get(it.uid)
                if prev is None or s_conf > prev[1]:
                    cand_text[it.uid] = (it, s_conf)
                continue
            if top_sc_so_far >= 90.0:
                continue
            hay = f"{sn_raw} {esn_raw} {it.name} {it.en_name}".lower()
            hay_conf = hay.translate(MOD_CONFUSABLE_TRANS)
            if q_conf_toks and not any(tk in hay_conf for tk in q_conf_toks):
                continue
            sn_sp = re.sub(r"[/\\]+", " ", sn_raw.lower()).strip()
            esn_sp = re.sub(r"[/\\]+", " ", esn_raw.lower()).strip()
            sn_norm_len = len(normalize_text(sn_raw))
            esn_norm_len = len(normalize_text(esn_raw))
            s1 = (
                fuzz.token_set_ratio(q_space_main, sn_sp)
                * min(1.0, sn_norm_len / float(max(1, len(q_norm_main))))
                if sn_sp
                else 0.0
            )
            s2 = (
                fuzz.token_set_ratio(q_space_main, esn_sp)
                * min(1.0, esn_norm_len / float(max(1, len(q_norm_main))))
                if esn_sp
                else 0.0
            )
            s3 = (
                fuzz.token_set_ratio(q_space_main, re.sub(r"[/\\]+", " ", it.name.lower())) * 0.90
                if (len(q_norm_main) >= 5 and it.name)
                else 0.0
            )
            s4 = (
                fuzz.token_set_ratio(q_space_main, re.sub(r"[/\\]+", " ", it.en_name.lower())) * 0.90
                if (len(q_norm_main) >= 5 and it.en_name)
                else 0.0
            )
            sc_t = max(s1, s2, s3, s4)
            if sc_t >= 76.0:
                prev = cand_text.get(it.uid)
                if prev is None or sc_t > prev[1]:
                    cand_text[it.uid] = (it, float(sc_t))

    # C) 同武器平台词补召回
    q_toks = {t for t in re.findall(r"[a-z0-9\u4e00-\u9fff]+", q_low_main) if len(t) >= 3}
    shared_plat = q_toks & weapon_tokens
    if shared_plat and has_q_vec and top_sc_so_far < 95.0:
        for it in mod_items_all:
            if it.uid in cand_text:
                continue
            nm_low = f"{it.short_name} {it.en_short_name} {it.name}".lower()
            if any(pt in nm_low for pt in shared_plat):
                cand_text[it.uid] = (it, 62.0)

    # D) 原厂默认预设配件兜底召回
    if default_mod_set and has_q_vec and top_sc_so_far < 95.0:
        for it in mod_items_all:
            if it.uid in default_mod_set and it.uid not in cand_text:
                cand_text[it.uid] = (it, 60.0)

    if not cand_text:
        return [], top_sc_so_far

    shortlist = sorted(cand_text.values(), key=lambda p: p[1], reverse=True)[:32]
    if default_mod_set and top_sc_so_far < 95.0:
        in_sl = {it.uid for it, _ in shortlist}
        for uid_d in default_mod_set:
            if uid_d not in in_sl and uid_d in cand_text:
                shortlist.append(cand_text[uid_d])
                in_sl.add(uid_d)
    return shortlist, top_sc_so_far


def compute_mod_graph_bonus(
    *,
    item: ItemRecord,
    ocr_text: str,
    weapon_calibers: set[str],
    weapon_tokens: set[str],
    default_mod_set: frozenset[str],
    exact_short_count: int,
    mag_cap: int = 0,
) -> float:
    """计算武器检视配件的图谱兼容性加减分（尺寸数字、口径约束、平台词、原厂默认先验与弹匣容量）。"""
    delta = 0.0

    # 1) 显式尺寸/型号数字一致性校验
    ocr_nums = {(n.lstrip("0") or "0") for n in MOD_NUM_RE.findall(ocr_text)}
    if ocr_nums:
        it_nums = {
            (n.lstrip("0") or "0")
            for n in MOD_NUM_RE.findall(f"{item.short_name} {item.en_short_name} {item.name} {item.en_name}")
        }
        ocr_nums_expanded = set(ocr_nums)
        for n in ocr_nums:
            if "." in n:
                head = n.split(".", 1)[0].lstrip("0") or "0"
                if head:
                    ocr_nums_expanded.add(head)
        if it_nums:
            if ocr_nums & it_nums:
                delta += 0.08
            elif ocr_nums_expanded & it_nums:
                delta += 0.04
            elif len(ocr_nums) == 1 and not any(float(n) >= 100.0 for n in ocr_nums):
                delta -= 0.22

    # 2) 口径上下文加权/冲突惩罚
    if weapon_calibers:
        it_cals = extract_calibers(f"{item.name} {item.en_name} {item.short_name}")
        if it_cals:
            is_mag_mod = "弹匣" in item.name or "弹鼓" in item.name or "mag" in item.en_name.lower()
            eff_weapon_cals = expand_compatible_calibers(weapon_calibers, is_magazine=is_mag_mod)
            if eff_weapon_cals & it_cals:
                delta += 0.04 if exact_short_count >= 2 else 0.12
            else:
                delta -= 0.22

    # 3) 武器平台词一致微幅加分
    if weapon_tokens:
        it_low = f"{item.name} {item.en_name}".lower()
        if any(tok in it_low for tok in weapon_tokens if len(tok) >= 3):
            delta += 0.04

    # 4) 原厂默认预设先验
    if default_mod_set and item.uid in default_mod_set:
        delta += 0.07

    # 5) 弹匣容量实读加权
    if mag_cap > 0:
        m_c = MAG_CAP_RE.search(f"{item.name} {item.en_name}")
        if m_c:
            delta += 0.25 if int(m_c.group(1)) == mag_cap else -0.25

    return delta
