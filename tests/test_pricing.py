"""比价逻辑、RPG 四档稀有度与中文 4 位直读 / 万字缩略单元测试。"""

from tkf_price.config import DisplayConfig, TierConfig
from tkf_price.data.pricing import (
    build_overlay_tag,
    classify_tier,
    compute_best_price,
    estimate_flea_fee,
    format_price_zh,
)
from tkf_price.models import GridCellBox, ItemRecord, PriceSource, RecognitionResult, ValueTier


def test_format_price_zh_four_digit_and_wan() -> None:
    assert format_price_zh(0) == ""
    assert format_price_zh(-100) == ""
    assert format_price_zh(650) == "650"
    assert format_price_zh(3200) == "3200"
    assert format_price_zh(8500) == "8500"
    assert format_price_zh(9999) == "9999"

    assert format_price_zh(10_000) == "1万"
    assert format_price_zh(15_400) == "1.5万"
    assert format_price_zh(20_000) == "2万"
    assert format_price_zh(185_600) == "18.6万"
    assert format_price_zh(999_990) == "100万"
    assert format_price_zh(1_254_000) == "125万"
    assert format_price_zh(3_800_000) == "380万"


def test_classify_tier_rpg_colors() -> None:
    tiers = TierConfig()  # 默认 PvE 阈值：3万 / 10万 / 50万
    assert classify_tier(5_000, tiers) == ValueTier.WHITE
    assert classify_tier(29_999, tiers) == ValueTier.WHITE
    assert classify_tier(30_000, tiers) == ValueTier.BLUE
    assert classify_tier(99_999, tiers) == ValueTier.BLUE
    assert classify_tier(100_000, tiers) == ValueTier.PURPLE
    assert classify_tier(499_999, tiers) == ValueTier.PURPLE
    assert classify_tier(500_000, tiers) == ValueTier.RED
    assert classify_tier(600_000, tiers) == ValueTier.RED


def test_compute_best_price_flea_vs_trader() -> None:
    # 跳蚤高于商人 -> 跳蚤
    assert compute_best_price(180_000, 170_000, 90_000, "avg24h") == (
        180_000,
        180_000,
        PriceSource.FLEA,
    )
    # 商人高于跳蚤 -> 商人
    assert compute_best_price(35_000, 32_000, 42_000, "avg24h") == (
        35_000,
        42_000,
        PriceSource.TRADER,
    )
    # 跳蚤禁售 -> 商人
    assert compute_best_price(0, 0, 493_000, "avg24h") == (0, 493_000, PriceSource.TRADER)
    # 两者均无价 -> NONE
    assert compute_best_price(None, None, None) == (0, 0, PriceSource.NONE)
    # 优先实时最低价策略
    assert compute_best_price(180_000, 120_000, 90_000, "last_low") == (
        120_000,
        120_000,
        PriceSource.FLEA,
    )


def test_build_overlay_tag_badges_and_low_confidence() -> None:
    cfg = DisplayConfig()
    cell = GridCellBox(x=100, y=200, w=63, h=63, cols=1, rows=1)

    ledx = ItemRecord(
        uid="ledx",
        name="LEDX皮肤透照仪",
        short_name="LEDX",
        best_price=571_865,
        best_source=PriceSource.FLEA,
    )
    tag = build_overlay_tag(
        RecognitionResult(cell=cell, item=ledx, confidence=0.95, is_low_confidence=False, matched_via="icon"),
        cfg,
    )
    assert tag is not None
    assert tag.price_text == "57.2万"
    assert tag.tier == ValueTier.RED
    assert tag.badge_text == "市"

    btc = ItemRecord(
        uid="btc",
        name="实体比特币",
        short_name="比特币",
        best_price=493_454,
        best_source=PriceSource.TRADER,
    )
    # 默认 show_low_confidence_tags=False：隐藏低置信度估算，保证屏幕上无满屏 "?" 干扰
    assert (
        build_overlay_tag(
            RecognitionResult(cell=cell, item=btc, confidence=0.52, is_low_confidence=True, matched_via="icon"),
            cfg,
        )
        is None
    )

    cfg_show_low = DisplayConfig(show_low_confidence_tags=True)
    tag_btc = build_overlay_tag(
        RecognitionResult(cell=cell, item=btc, confidence=0.52, is_low_confidence=True, matched_via="icon"),
        cfg_show_low,
    )
    assert tag_btc is not None
    assert tag_btc.price_text == "?49.3万"
    assert tag_btc.badge_text == "商"
    assert tag_btc.is_low_confidence is True

    # 搜索中跳过渲染
    searching_cell = GridCellBox(x=100, y=200, w=63, h=63, cols=1, rows=1, is_searching=True)
    assert (
        build_overlay_tag(
            RecognitionResult(cell=searching_cell, item=ledx, confidence=0.9, is_low_confidence=False, matched_via="searching"),
            cfg,
        )
        is None
    )


def test_build_overlay_tag_stack_unit_price_bottom_left() -> None:
    cfg = DisplayConfig()
    cell = GridCellBox(x=100, y=200, w=63, h=63, cols=1, rows=1)
    ammo_7n39 = ItemRecord(
        uid="7n39",
        name="5.45x39毫米 7N39“针刺”",
        short_name="7N39",
        stack_max_size=80,
        best_price=689,
        best_source=PriceSource.TRADER,
    )
    tag = build_overlay_tag(
        RecognitionResult(
            cell=cell,
            item=ammo_7n39,
            confidence=0.92,
            is_low_confidence=False,
            matched_via="icon+ocr",
            stack_count=60,
        ),
        cfg,
    )
    assert tag is not None
    # 文本仅显示紧凑单价放左下角（不遮挡右上角商品名和右下角原生数量），颜色仍按总价 689*60=41,340 升为蓝档
    assert tag.price == 41_340
    assert tag.unit_price == 689
    assert tag.price_text == "689"
    assert tag.anchor == "bottom_left"
    assert tag.tier == ValueTier.BLUE
    assert tag.badge_text == "商"
    assert tag.stack_count == 60


def test_pricing_spike_guard_and_question_mark_flags() -> None:
    # 跳蚤挂单操纵防护：avg24h > 3.5 * last_low 自动回落 last_low
    flea, best, src = compute_best_price(106_000, 2_060, 1_500, "avg24h")
    assert (flea, best, src) == (2_060, 2_060, PriceSource.FLEA)

    # 反向操纵防护：last_low 模式下 last_low > 2.5 * avg24h 自动回落 avg24h
    flea2, best2, src2 = compute_best_price(50_000, 300_000, 10_000, "last_low")
    assert (flea2, best2, src2) == (50_000, 50_000, PriceSource.FLEA)

    cell = GridCellBox(x=100, y=200, w=63, h=63, cols=1, rows=1)
    item = ItemRecord(
        uid="test",
        name="测试物品",
        short_name="测试",
        best_price=50_000,
        best_source=PriceSource.FLEA,
    )
    # show_low_confidence_tags=True 且 show_low_confidence_hint=False 时关闭 "?" 前缀
    cfg_no_hint = DisplayConfig(
        show_low_confidence_tags=True,
        show_low_confidence_hint=False,
        show_unknown_question_mark=False,
    )
    tag_no_hint = build_overlay_tag(
        RecognitionResult(cell=cell, item=item, confidence=0.5, is_low_confidence=True, matched_via="icon"),
        cfg_no_hint,
    )
    assert tag_no_hint is not None
    assert tag_no_hint.price_text == "5万"

    # show_unknown_question_mark=False 默认不画无价格纯 "?" 噪点标签
    unknown_rec = RecognitionResult(cell=cell, item=None, confidence=0.2, is_low_confidence=True, matched_via="unknown")
    assert build_overlay_tag(unknown_rec, DisplayConfig(show_unknown_question_mark=False)) is None
    unknown_shown = build_overlay_tag(
        unknown_rec, DisplayConfig(show_low_confidence_tags=True, show_unknown_question_mark=True)
    )
    assert unknown_shown is not None and unknown_shown.price_text == "?"


def test_weapon_base_price_greater_than_prefix() -> None:
    """整枪在背包全屏扫描下无法确认改配时，统一展示 '>基础价格'；1×1 裸机匣或详查后显示精确价。"""
    cfg = DisplayConfig()
    gun = ItemRecord(
        uid="ak74m_default",
        name="AK-74M 5.45x39 突击步枪 默认",
        short_name="AK-74M 默认",
        tags=["gun", "preset"],
        width=5,
        height=2,
        best_price=48_000,
        best_source=PriceSource.FLEA,
    )
    # 1) 全屏扫描 5×2 整枪 -> ">4.8万"
    tag_grid = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=100, y=600, w=315, h=126, cols=5, rows=2),
            item=gun,
            confidence=0.92,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg,
    )
    assert tag_grid is not None
    assert tag_grid.price_text == ">4.8万"
    assert tag_grid.is_weapon_base_estimate is True
    assert tag_grid.badge_text == "市"

    # 2) 1×1 裸下机匣（无改装配件）-> 精确价 "4.3万"（无 ">"）
    lower = ItemRecord(
        uid="m4a1_lower",
        name="柯尔特 M4A1 5.56x45 卡宾枪",
        short_name="M4A1",
        tags=["gun"],
        width=1,
        height=1,
        best_price=42_811,
        best_source=PriceSource.FLEA,
    )
    tag_lower = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=1100, y=472, w=64, h=63, cols=1, rows=1),
            item=lower,
            confidence=0.88,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg,
    )
    assert tag_lower is not None
    assert tag_lower.price_text == "4.3万"
    assert tag_lower.is_weapon_base_estimate is False

    # 3) 经“完整改配检视”子功能识别后 (matched_via="inspect_weapon") -> 精确价（无 ">"）
    tag_inspected = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=100, y=600, w=315, h=126, cols=5, rows=2),
            item=gun,
            confidence=0.98,
            is_low_confidence=False,
            matched_via="inspect_weapon",
        ),
        cfg,
    )
    assert tag_inspected is not None
    assert tag_inspected.price_text == "4.8万"
    assert tag_inspected.is_weapon_base_estimate is False

    # 4) 护甲默认预设（tags=['noFlea','preset']）与信号棒（tags=['gun','specialSlot']）不加 ">"
    armor_preset = ItemRecord(
        uid="6b13m_default",
        name="6B13 M 突击甲（Killa 版） 默认",
        short_name="6B13 Killa 默认",
        tags=["noFlea", "preset"],
        width=3,
        height=4,
        best_price=108_000,
        best_source=PriceSource.TRADER,
    )
    tag_armor = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=100, y=300, w=189, h=252, cols=3, rows=4),
            item=armor_preset,
            confidence=0.90,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg,
    )
    assert tag_armor is not None
    assert tag_armor.price_text == "10.8万"
    assert tag_armor.is_weapon_base_estimate is False

    flare = ItemRecord(
        uid="rsp30_red",
        name="RSP-30 反应式信号弹（红色）",
        short_name="红色信号棒",
        tags=["gun", "noFlea", "specialSlot"],
        width=1,
        height=2,
        best_price=14_000,
        best_source=PriceSource.TRADER,
    )
    tag_flare = build_overlay_tag(
        RecognitionResult(
            cell=GridCellBox(x=200, y=300, w=63, h=126, cols=1, rows=2),
            item=flare,
            confidence=0.90,
            is_low_confidence=False,
            matched_via="icon+ocr",
        ),
        cfg,
    )
    assert tag_flare is not None
    assert tag_flare.price_text == "1.4万"
    assert tag_flare.is_weapon_base_estimate is False


def test_compute_best_price_low_liquidity_mod_guard() -> None:
    """Tier S-3 回归：1-2 单 PvE 孤单天价垃圾配件自动回退商人价，高基价/多单稀有件不受误伤。"""
    # 1) 1 单挂 30,000₽ 的 360₽ AK-74 木制护木 -> 拦截虚标，回退商人 360₽
    flea, best, src = compute_best_price(
        flea_avg24h=30_000,
        flea_last_low=30_000,
        trader_price_rub=360,
        base_price=801,
        last_offer_count=1,
        is_mod=True,
    )
    assert flea == 30_000
    assert best == 360
    assert src == PriceSource.TRADER

    # 2) 正常高流动性配件（offers=12）或高底价昂贵镜子（base=25,000）绝不拦截
    _, best_liq, src_liq = compute_best_price(
        flea_avg24h=45_000,
        flea_last_low=42_000,
        trader_price_rub=1_200,
        base_price=2_000,
        last_offer_count=12,
        is_mod=True,
    )
    assert best_liq == 45_000 and src_liq == PriceSource.FLEA

    _, best_rare, src_rare = compute_best_price(
        flea_avg24h=180_000,
        flea_last_low=175_000,
        trader_price_rub=8_000,
        base_price=15_000,
        last_offer_count=1,
        is_mod=True,
    )
    assert best_rare == 180_000 and src_rare == PriceSource.FLEA

    # 3) 真实高底价稀缺神秘钥匙（如 RB-PKPM base=250,000, offers=1, 300万手续费远低于售价）绝不拦截
    _, best_key, src_key = compute_best_price(
        flea_avg24h=3_000_000,
        flea_last_low=2_900_000,
        trader_price_rub=127_500,
        base_price=250_000,
        last_offer_count=1,
        is_mod=False,
    )
    assert best_key == 3_000_000 and src_key == PriceSource.FLEA


def test_compute_best_price_universal_pve_impossible_fee_spike_guard() -> None:
    """v0.4.1 回归：全品类 PvE 亏税孤单天价虚标护栏，拦截假大红同时 100% 保护真实高价钥匙卡。"""
    # 1) Team Wendy EXFIL 盔罩：base=1,500, trader=750, 1 单标 529,444₽ (光手续费 714,478₽ > 售价!) -> 必须回退商人 750₽
    _, best_exfil, src_exfil = compute_best_price(
        flea_avg24h=529_444,
        flea_last_low=888_888,
        trader_price_rub=750,
        base_price=1_500,
        last_offer_count=1,
        is_mod=False,
    )
    assert best_exfil == 750 and src_exfil == PriceSource.TRADER

    # 2) C-3 舱室钥匙卡：base=660,000, trader=336,600, 2 单标 7100 万 (手续费 4197 万占 59%) -> 回退商人 336,600₽
    _, best_c3, src_c3 = compute_best_price(
        flea_avg24h=70_999_999,
        flea_last_low=55_555_555,
        trader_price_rub=336_600,
        base_price=660_000,
        last_offer_count=2,
        is_mod=False,
    )
    assert best_c3 == 336_600 and src_c3 == PriceSource.TRADER

    # 3) 真实空白 RFID 钥匙卡：base=700,000, trader=357,000, 56 单均价 493,333₽ (手续费仅 37,160₽) -> 完整保留跳蚤价
    _, best_rfid, src_rfid = compute_best_price(
        flea_avg24h=493_333,
        flea_last_low=495_000,
        trader_price_rub=357_000,
        base_price=700_000,
        last_offer_count=56,
        is_mod=False,
    )
    assert best_rfid == 493_333 and src_rfid == PriceSource.FLEA

    # 4) 真实 RB-PKPM 符号钥匙：base=250,000, trader=127,500, 1 单 1723 万 (手续费占比 44% < 55%) -> 保留跳蚤价
    _, best_pkpm, src_pkpm = compute_best_price(
        flea_avg24h=17_238_955,
        flea_last_low=12_500_000,
        trader_price_rub=127_500,
        base_price=250_000,
        last_offer_count=1,
        is_mod=False,
    )
    assert best_pkpm == 17_238_955 and src_pkpm == PriceSource.FLEA


def test_build_overlay_tag_unsellable_inspect_item() -> None:
    """v0.4.1 回归：单品检视窗命中不可售活动/任务物品 (best_price=0) 时显式输出“不可售”提示，普通仓库格不受影响。"""
    cfg = DisplayConfig()
    unsellable = ItemRecord(
        uid="bp_event",
        name="蓝图与技术文档",
        short_name="蓝图",
        slots=4,
        width=2,
        height=2,
        best_price=0,
        best_source=PriceSource.NONE,
        tags=["noFlea"],
    )
    cell = GridCellBox(x=572, y=324, w=774, h=198, cols=6, rows=3)
    rec_inspect = RecognitionResult(
        cell=cell,
        item=unsellable,
        confidence=0.92,
        is_low_confidence=False,
        matched_via="inspect_item",
        override_price=0,
        detail_text="不可出售",
    )
    tag_inspect = build_overlay_tag(rec_inspect, cfg)
    assert tag_inspect is not None
    assert tag_inspect.price == 0
    assert tag_inspect.price_text == "不可售"

    # 普通仓库格仍不给 0₽ 物品贴标
    rec_grid = RecognitionResult(
        cell=GridCellBox(x=100, y=100, w=126, h=126, cols=2, rows=2),
        item=unsellable,
        confidence=0.92,
        is_low_confidence=False,
        matched_via="icon+ocr",
    )
    assert build_overlay_tag(rec_grid, cfg) is None


def test_estimate_flea_fee_and_optional_net_price_deduction() -> None:
    """Step 4B-1 回归：跳蚤手续费估算、情报中心 3 级减免及可选净价防倒挂比价。"""
    assert estimate_flea_fee(0, 10_000) == 0
    assert estimate_flea_fee(10_000, 0) == 0

    fee_lv0 = estimate_flea_fee(10_000, 10_000, intel_center_level=0)
    fee_lv3 = estimate_flea_fee(10_000, 10_000, intel_center_level=3)
    assert fee_lv0 == 600
    assert fee_lv3 == 420

    # 1) 默认 deduct_fee=False 维持毛价：跳蚤 10,000 > 商人 9,500 -> 市
    flea_g, best_g, src_g = compute_best_price(
        10_000, 10_000, 9_500, base_price=10_000, deduct_fee=False
    )
    assert (flea_g, best_g, src_g) == (10_000, 10_000, PriceSource.FLEA)

    # 2) 开启 deduct_fee=True（无情报中心 3 级）：净价 9,400 < 商人 9,500 -> 自动切为商 9,500
    flea_n0, best_n0, src_n0 = compute_best_price(
        10_000, 10_000, 9_500, base_price=10_000, deduct_fee=True, intel_center_level=0
    )
    assert (flea_n0, best_n0, src_n0) == (10_000, 9_500, PriceSource.TRADER)

    # 3) 情报中心 3 级减免 30% 手续费：净价 9,580 > 商人 9,500 -> 保持市并输出净价 9,580
    flea_n3, best_n3, src_n3 = compute_best_price(
        10_000, 10_000, 9_500, base_price=10_000, deduct_fee=True, intel_center_level=3
    )
    assert (flea_n3, best_n3, src_n3) == (10_000, 9_580, PriceSource.FLEA)



