"""比价逻辑、RPG 四档稀有度与中文 4 位直读 / 万字缩略单元测试。"""

from tkf_price.config import DisplayConfig, TierConfig
from tkf_price.data.pricing import (
    build_overlay_tag,
    classify_tier,
    compute_best_price,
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
