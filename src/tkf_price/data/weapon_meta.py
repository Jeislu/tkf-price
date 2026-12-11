"""内置《逃离塔科夫》常见武器梯队评级（T0/T1/T2/T3）与主流改枪推荐数据库。

特性：
1. 覆盖 40+ 把主流突击步枪 / 精确射手步枪 (DMR) / 冲锋枪 / 栓动狙击 / 霰弹枪 / 轻机枪；
2. 每把武器提供实战评级（T0–T3）、口径与推荐穿甲弹药、核心优缺点及 1–2 套改枪方案（满改毕业 / 高性价比）；
3. 支持与本地 `PriceDatabase` 实时联动，自动解析底枪与每个推荐配件的当前 PvE / PvP 市场价并估算整套改枪成本；
4. 与 `F5` 战局助手窗与 `F2` 武器检视卡片无缝联动，支持一键将改枪方案中的高价值配件批量加入愿望单（金框 ★）。
"""

from __future__ import annotations

from dataclasses import dataclass

from tkf_price.data.price_db import PriceDatabase
from tkf_price.data.pricing import format_price_zh
from tkf_price.models import ItemRecord


@dataclass(frozen=True, slots=True)
class WeaponModSlot:
    """改枪方案中的单个推荐配件条目。"""

    slot: str
    display_name: str
    query: str
    note: str = ""


@dataclass(frozen=True, slots=True)
class WeaponBuildPlan:
    """单套改枪方案（如满改毕业 / 高性价比实战）。"""

    title: str
    style: str  # "满改毕业" | "高性价比" | "静音潜行" | "近战泼水" | "经济开荒"
    ammo: str
    mods: tuple[WeaponModSlot, ...]
    tips: str = ""


@dataclass(frozen=True, slots=True)
class WeaponTierProfile:
    """单把常见武器的 T0–T3 梯队定位与改枪方案集。"""

    key: str
    tier: str  # "T0" | "T1" | "T2" | "T3"
    name: str
    category: str  # "突击步枪" | "精确射手步枪" | "冲锋枪" | "栓动狙击" | "霰弹枪" | "轻机枪"
    caliber: str
    recommended_ammo: str
    base_query: str
    match_keywords: tuple[str, ...]
    summary: str
    builds: tuple[WeaponBuildPlan, ...]


@dataclass(slots=True)
class ResolvedBuildMod:
    """结合当前 PvE/PvP 物价库解析出的单件推荐配件实时价格。"""

    slot: str
    display_name: str
    note: str
    item: ItemRecord | None
    price: int


@dataclass(slots=True)
class ResolvedWeaponBuild:
    """实时估价后的完整改枪方案。"""

    base_item: ItemRecord | None
    base_price: int
    mods: list[ResolvedBuildMod]
    mods_total_price: int
    total_estimated_price: int


# 梯队配色（供 F5 界面与徽标复用）
WEAPON_TIER_COLORS: dict[str, tuple[str, str]] = {
    "T0": ("#7F1D1D", "#FCA5A5"),  # 红底浅红字（版本答案）
    "T1": ("#581C87", "#E9D5FF"),  # 紫底浅紫字（一线主力）
    "T2": ("#1E3A5F", "#7DD3FC"),  # 蓝底浅蓝字（中坚过渡）
    "T3": ("#1F2937", "#CBD5E1"),  # 灰底白字（前期开荒/娱乐）
}


WEAPON_TIER_PROFILES: tuple[WeaponTierProfile, ...] = (
    # ==================== T0：版本答案 / 顶级统治 ====================
    WeaponTierProfile(
        key="spear_68",
        tier="T0",
        name="SIG MCX SPEAR 6.8",
        category="突击步枪",
        caliber="6.8×51",
        recommended_ammo="SIG Hybrid (47穿/72伤) · FMJ (36穿)",
        base_query="SIG MCX SPEAR 6.8x51",
        match_keywords=("spear 6.8", "mcx spear"),
        summary="全距离数值怪，800RPM 配 SIG Hybrid 兼顾超高穿甲与激光般可控后座，自带原厂套件免大改即毕业。",
        builds=(
            WeaponBuildPlan(
                title="满改全距离毕业",
                style="满改毕业",
                ammo="6.8x51 SIG Hybrid",
                mods=(
                    WeaponModSlot("枪口/消音", "SLX68-MG-QD 6.8 消音器", "SLX68-MG-QD", "原厂直装专用消音"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "兼顾人机与后座"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "中远全能 1-6 倍"),
                    WeaponModSlot("战术装置", "MAWL-C1+ 战术激光", "MAWL-C1+", "大幅提升腰射精度"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "高人机加成"),
                    WeaponModSlot("弹匣", "Lancer L7AWM AR-10 25发弹匣", "L7AWM 7.62x51 AR-10 25", "可选原厂20发或25发"),
                ),
                tips="SPEAR 原厂护木/枪托属性已极强，优先配齐 SLX68 消音 + 高人机握把 + 1-6 倍镜即可拉满实战手感。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="m4a1",
        tier="T0",
        name="柯尔特 M4A1",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M995 / SSA AP / M855A1 (高性价比)",
        base_query="柯尔特 M4A1 5.56x45",
        match_keywords=("m4a1",),
        summary="全能步枪常青树，800RPM + 60发弹鼓 + 海量顶级配件生态，满改后后座极低、人机充沛，全图通吃。",
        builds=(
            WeaponBuildPlan(
                title="SAI QD 满改激光毕业",
                style="满改毕业",
                ammo="5.56x45 M855A1 / M995",
                mods=(
                    WeaponModSlot("护木", "SAI 14.5 英寸 QD 导轨护木", "SAI 14.5", "高人机低后座满改首选"),
                    WeaponModSlot("消音器", "SilencerCo SAKER ASR 556 消音", "SAKER ASR 556", "顶级减后座消音（配 ASR 制退）"),
                    WeaponModSlot("前握把", "Zenit RK-1 B-25U 斜握把", "B-25U", "极致压后座+人机平衡"),
                    WeaponModSlot("枪托", "KRISS Defiance DS150 枪托", "DS150", "低后座高人机兼顾"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "+15 人机"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "中近远通吃"),
                    WeaponModSlot("战术装置", "MAWL-C1+ / DBAL-PL", "DBAL-PL", "手电+激光一体"),
                    WeaponModSlot("弹匣", "Magpul PMAG D-60 60发弹鼓", "PMAG D-60", "大火力持续压制"),
                    WeaponModSlot("拉机柄", "Rainier Avalanche MOD2", "Avalanche", "+3 人机"),
                ),
                tips="室内地图（实验室/宿舍）可将 1-6 倍镜替换为 EOTech EXPS3-0 全息并改用 10.3/14.5 寸管提升人机。",
            ),
            WeaponBuildPlan(
                title="LVOA / RC2 高性价比实战",
                style="高性价比",
                ammo="5.56x45 M856A1 / M855A1",
                mods=(
                    WeaponModSlot("护木", "War Sport LVOA-C 护木", "LVOA-C", "性价比高且颜值/属性均衡"),
                    WeaponModSlot("消音器", "Surefire SOCOM556-RC2 消音", "SOCOM556-RC2", "价格亲民、过热低"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "平价高属性"),
                    WeaponModSlot("枪托", "Magpul MOE AR-15 枪托", "Magpul MOE AR-15", "配橡胶托底垫极划算"),
                    WeaponModSlot("手枪握把", "Magpul MIAD 握把", "Magpul MIAD", "便宜好买"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 全息", "EXPS3-0", "视野通透"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "经典手电激光"),
                ),
                tips="成本约满改一半但保留 90% 压枪手感，PvE 刷图与 PvP 日常起装首选。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="hk416a5",
        tier="T0",
        name="HK 416A5",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M855A1 / M995 / SSA AP",
        base_query="HK 416A5 5.56x45",
        match_keywords=("hk 416", "416a5"),
        summary="850RPM 高射速 5.56 近中距离爆发之王，对枪 TTK 极短，适合实验室、街区与宿舍楼刚枪。",
        builds=(
            WeaponBuildPlan(
                title="TROY 13 寸高人机满改",
                style="满改毕业",
                ammo="5.56x45 M855A1 / M995",
                mods=(
                    WeaponModSlot("护木", "TROY M-LOK HK 416 13 英寸护木", "TROY M-LOK HK 416", "人机极佳、减重明显"),
                    WeaponModSlot("消音器", "Surefire SOCOM556-RC2 消音", "SOCOM556-RC2", "高射速下控过热与压枪稳"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "弥补 416 人机短板"),
                    WeaponModSlot("枪托", "KRISS Defiance DS150 枪托", "DS150", "低后座+人机"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉满人机"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / Vudu 1-6", "EXPS3-0", "近战全息或 1-6 倍"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "腰射激光"),
                    WeaponModSlot("弹匣", "Magpul PMAG D-60 60发弹鼓", "PMAG D-60", "850RPM 必须大弹容"),
                ),
                tips="HK 416 天生人机偏低，务必优先堆高人机护木（TROY/Midwest）与 Ergo 握把，否则开镜慢。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mdr_762",
        tier="T0",
        name="沙漠科技 MDR 7.62×51",
        category="突击步枪",
        caliber="7.62×51",
        recommended_ammo="M61 / M62 / M80 (高性价比)",
        base_query="沙漠科技 MDR 7.62x51",
        match_keywords=("mdr 7.62", "black mdr"),
        summary="全游戏综合最舒服的大口径全自动步枪：无托短枪身不易卡墙、高人机、650RPM 极其跟手，插 4 个件即毕业。",
        builds=(
            WeaponBuildPlan(
                title="极简四件套毕业",
                style="满改毕业",
                ammo="7.62x51 M80 / M62 / M61",
                mods=(
                    WeaponModSlot("枪口/消音", "KAC QDC 7.62 制退 + PRS/QDC 消音", "QDC 7.62", "或者直接上 Lantac BMD 极致减后座"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "高人机高稳"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "中远点射+近战1倍扫射"),
                    WeaponModSlot("战术装置", "MAWL-C1+ / X400 Ultra", "X400 Ultra", "室内腰射必备"),
                ),
                tips="黑色 7.62 MDR 几乎无需更换护木枪托，落地 4 个核心配件即达 T0 毕业战力，记得多带 25 发弹匣。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="rd704",
        tier="T0",
        name="Rifle Dynamics RD-704",
        category="突击步枪",
        caliber="7.62×39",
        recommended_ammo="BP gzh / MAI AP / PP gzh",
        base_query="RD-704 7.62x39",
        match_keywords=("rd-704", "rd704"),
        summary="7.62×39 综合手感第一梯队：原厂短管自带高人机，满改后后座极小、准星回正快，配 BP 弹穿甲致命。",
        builds=(
            WeaponBuildPlan(
                title="静音满改全能方案",
                style="满改毕业",
                ammo="7.62x39 BP gzh / PP gzh",
                mods=(
                    WeaponModSlot("枪口/消音", "KAC PRS/QDC 7.62 消音器（或 Lantac BMD 套件）", "QDC 7.62", "静音稳压，近战可换 Lantac BMD"),
                    WeaponModSlot("前握把", "Zenit RK-1 B-25U 斜握把", "B-25U", "后座压制最强"),
                    WeaponModSlot("枪托", "KRISS Defiance DS150 枪托", "DS150", "兼容 AR 托芯"),
                    WeaponModSlot("手枪握把", "Aeroknox Scorpius AK 握把", "Aeroknox", "AK 顶级人机握把"),
                    WeaponModSlot("瞄准镜", "EOTech Vudu 1-6x24", "Vudu 1-6x24", "清晰简洁 1-6 倍"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "激光+手电"),
                    WeaponModSlot("弹匣", "Magpul PMAG 30 GEN M3 AK", "PMAG 30 GEN M3 7.62x39", "高人机 30 发弹匣"),
                ),
                tips="配 KAC QDC 消音套件隐蔽且后座极稳；近中纯突击可换 Lantac BMD 7.62 制退套。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mk47_mutant",
        tier="T0",
        name="CMMG Mk47 Mutant",
        category="突击步枪",
        caliber="7.62×39",
        recommended_ammo="BP gzh / MAI AP / PP gzh",
        base_query="CMMG Mk47 Mutant",
        match_keywords=("mk47", "mutant"),
        summary="650RPM 高射速 7.62×39 重锤，配合 BP 弹中近距离秒杀 5/6 级甲，爆发力略高于 RD-704。",
        builds=(
            WeaponBuildPlan(
                title="长管稳压满改",
                style="满改毕业",
                ammo="7.62x39 BP gzh",
                mods=(
                    WeaponModSlot("枪口/消音", "Lantac BMD 7.62 爆炸缓冲套 / KAC QDC 消音", "Lantac BMD 7.62x51", "极致控垂直后座"),
                    WeaponModSlot("前握把", "Zenit RK-2 / SE-5 Express", "RK-2", "极致减后座选 RK-2"),
                    WeaponModSlot("枪托", "Magpul PRS GEN3 / DS150", "DS150", "拉低后座"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉高人机"),
                    WeaponModSlot("瞄具", "SIG Sauer TANGO6T 1-6x24", "TANGO6T", "低预算高清晰 1-6 倍"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "红外/可见激光"),
                    WeaponModSlot("弹匣", "Magpul PMAG 30 GEN M3 AK", "PMAG 30 GEN M3 7.62x39", "稳定供弹高人机"),
                ),
                tips="短管 (254mm) 人机更高适合近战；长管 (409mm) 弹道平直且后座更低。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="sr25",
        tier="T0",
        name="KAC SR-25",
        category="精确射手步枪",
        caliber="7.62×51",
        recommended_ammo="M61 / M62 / M80",
        base_query="SR-25 7.62x51",
        match_keywords=("sr-25", "sr25"),
        summary="半自动精确射手步枪天花板：极高人机、快开镜、指哪打哪，配 M61/M80 全图通杀，性价比完胜多数满改全自动。",
        builds=(
            WeaponBuildPlan(
                title="16 寸高人机消音毕业",
                style="满改毕业",
                ammo="7.62x51 M80 / M62 / M61",
                mods=(
                    WeaponModSlot("枪管", "16 英寸 SR-25 枪管", "SR-25 16", "16寸人机极高，20寸远程更稳"),
                    WeaponModSlot("消音器", "KAC QDC 7.62 制退 + PRS/QDC 消音", "QDC 7.62", "经典低后座消音"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "兼顾开镜速度与回正"),
                    WeaponModSlot("枪托", "Magpul PRS GEN3 / MOE 枪托", "PRS GEN3", "点射极稳"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "高人机快开镜"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "DMR 黄金搭档"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "近距离遭遇应急腰射"),
                ),
                tips="16寸管开镜如步枪般迅捷，配 20 发弹匣与 Razor 1-6 倍镜，海关/海岸线/森林/灯塔神枪。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="rsass",
        tier="T0",
        name="雷明顿 R11 RSASS",
        category="精确射手步枪",
        caliber="7.62×51",
        recommended_ammo="M61 / M62 / M80",
        base_query="R11 RSASS 7.62x51",
        match_keywords=("rsass",),
        summary="极低基础后座与超高精度（MOA 极小）的顶级半自动 DMR，远距离快速双点头部极度顺滑。",
        builds=(
            WeaponBuildPlan(
                title="远程静音精准点射",
                style="满改毕业",
                ammo="7.62x51 M61 / M62",
                mods=(
                    WeaponModSlot("枪口/消音", "KAC QDC 7.62 / AAC 762-SDN-6", "762-SDN-6", "经典静音消音"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "提升人机"),
                    WeaponModSlot("枪托", "Magpul PRS GEN3 枪托", "PRS GEN3", "后座压到极致"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉高人机"),
                    WeaponModSlot("瞄准镜", "EOTech Vudu 1-6x24 / Razor 1-6", "Vudu 1-6x24", "大倍率狙击镜亦佳"),
                    WeaponModSlot("战术装置", "MAWL-C1+ 战术装置", "MAWL-C1+", "兼顾近战腰射"),
                ),
                tips="与 SR-25 同属 T0 DMR，RSASS 连续快速点射准星跳动更小。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="as_val",
        tier="T0",
        name="AS VAL 巨浪 / MOD.4",
        category="突击步枪",
        caliber="9×39",
        recommended_ammo="BP gs / SPP gs / SP-6 (主流)",
        base_query="AS VAL",
        match_keywords=("as val", "巨浪"),
        summary="900RPM 内置一体消音室内融化之王：配 SP-6/BP 弹近距离 0.2 秒蒸发 6 级重甲，实验室与宿舍噩梦。",
        builds=(
            WeaponBuildPlan(
                title="室内满改融甲方案",
                style="近战泼水",
                ammo="9x39 SP-6 / BP gs",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 / Strike Cobra 前握把", "SE-5 Express", "配 B-3 夹具导轨安装"),
                    WeaponModSlot("手枪握把", "Zenit RK-3 AS VAL 握把", "RK-3 AS VAL", "或 Rotor 43 转接 AR 枪托"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / SIG ROMEO8T", "XPS3-0", "纯室内近战全息"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "极便宜高显眼腰射激光"),
                    WeaponModSlot("弹匣", "SR3M.130 9x39 30发弹匣", "SR3M.130", "30发弹匣是 VAL 质变核心"),
                ),
                tips="9x39 弹道下坠明显且易过热，专注 50 米内中近距离连射，切忌无脑拉长点射超过 2 个弹匣。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mp7",
        tier="T0",
        name="HK MP7A2 / MP7A1",
        category="冲锋枪",
        caliber="4.6×30",
        recommended_ammo="AP SX / FMJ SX (高性价比神弹)",
        base_query="HK MP7A2 4.6x30",
        match_keywords=("mp7a1", "mp7a2", "mp7"),
        summary="950RPM 冲锋枪之王！零改枪成本、极小占格、超高人机与近乎无后座，配 FMJ SX / AP SX 全期强势。",
        builds=(
            WeaponBuildPlan(
                title="极简满战力三件套",
                style="高性价比",
                ammo="4.6x30 FMJ SX / AP SX",
                mods=(
                    WeaponModSlot("消音器", "B&T Rotex 2 MP7 消音器", "Rotex 2", "直装静音压枪"),
                    WeaponModSlot("前握把", "Stark SE-5 / Magpul RVG（MP7A2）", "Magpul RVG", "MP7A1 自带折叠握把免装"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / Leupold DeltaPoint", "EXPS3-0", "高视野不挡视"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra / TBL", "X400 Ultra", "室内腰射核心"),
                    WeaponModSlot("弹匣", "HK MP7 40发弹匣", "HK MP7 4.6x30 40", "950RPM 强烈建议 40 发"),
                ),
                tips="买一把 MP7A2 装个红点+激光+40发弹匣就能直接进实验室，全游戏性价比最高的 T0 枪械。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mk18",
        tier="T0",
        name="Mk-18 雷霆之锤 (.338 LM)",
        category="精确射手步枪",
        caliber=".338 Lapua Magnum",
        recommended_ammo=".338 LM AP / FMJ",
        base_query="Mk-18 .338 LM",
        match_keywords=("mk-18", "雷霆之锤", "mjölnir"),
        summary="全游戏单发毁伤巅峰的半自动 .338 炮狙，FMJ/AP 一枪胸口直接秒杀绝大多数目标，威慑力拉满。",
        builds=(
            WeaponBuildPlan(
                title="远程重炮满改",
                style="满改毕业",
                ammo=".338 LM FMJ / AP",
                mods=(
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "或高倍远狙镜"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "提升开镜人机"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉满人机"),
                    WeaponModSlot("枪托", "Magpul PRS GEN3 枪托", "PRS GEN3", "稳重减后座"),
                    WeaponModSlot("战术装置", "MAWL-C1+ 战术激光", "MAWL-C1+", "应急近距离腰射"),
                ),
                tips="枪身重、开镜耗体力快，打远架点为主并配随身副手冲锋枪/手枪。",
            ),
        ),
    ),

    # ==================== T1：一线主力 / 极高性价比 ====================
    WeaponTierProfile(
        key="mcx_300",
        tier="T1",
        name="SIG MCX .300 BLK",
        category="突击步枪",
        caliber=".300 Blackout",
        recommended_ammo=".300 Blackout AP / CBJ (极高性价比)",
        base_query="SIG MCX .300 Blackout",
        match_keywords=("mcx .300", "mcx"),
        summary="800RPM 高射速中近距离神器，CBJ 弹药容易获取且穿甲优秀，改枪花费比 M4 低一大截。",
        builds=(
            WeaponBuildPlan(
                title="静音高性价比主力",
                style="高性价比",
                ammo=".300 Blackout CBJ / AP",
                mods=(
                    WeaponModSlot("消音器", "SIG SRD762Ti / AAC 762-SDN-6", "762-SDN-6", "或原厂消音直装"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "提升操控"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉高人机"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / TANGO6T", "EXPS3-0", "中近战推荐全息"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "手电+激光"),
                    WeaponModSlot("弹匣", "Magpul PMAG D-60 60发弹鼓", "PMAG D-60", "兼容 5.56 弹匣/弹鼓"),
                ),
                tips="兼容大量 AR-15 弹匣与握把，.300 CBJ 肉伤与穿甲都非常可观，中近距压制极强。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="sa58",
        tier="T1",
        name="DS Arms SA-58",
        category="突击步枪",
        caliber="7.62×51",
        recommended_ammo="M80 / M62 / M61",
        base_query="SA-58 7.62x51",
        match_keywords=("sa-58", "sa58"),
        summary="700RPM 重火力 7.62×51 全自动步枪，50发弹鼓近中距离火力倾泻无敌，缺点是满改成本较高且人机偏低。",
        builds=(
            WeaponBuildPlan(
                title="中近火力压制满改",
                style="满改毕业",
                ammo="7.62x51 M80 / M62",
                mods=(
                    WeaponModSlot("枪口/消音", "Lantac BMD 7.62 制退套 / KAC QDC 7.62", "Lantac BMD 7.62x51", "大幅降低垂直跳动"),
                    WeaponModSlot("前握把", "Zenit RK-2 / B-25U RK-1", "B-25U", "强力减后座"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / Vudu 1-6", "Vudu 1-6x24", "全距离兼顾"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "必装以弥补开镜速度"),
                ),
                tips="16寸管平衡后座与人机，11寸超短管仅适合纯近战腰射。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="scar_h",
        tier="T1",
        name="FN SCAR-H (Mk 17)",
        category="突击步枪",
        caliber="7.62×51",
        recommended_ammo="M80 / M62 / M61",
        base_query="FN SCAR-H 7.62x51",
        match_keywords=("scar-h", "mk 17", "mk17"),
        summary="600RPM 稳重型大口径全自动步枪，射速偏慢但全自动可控度极佳、准星回正非常舒服，唯独受限于 20 发弹匣。",
        builds=(
            WeaponBuildPlan(
                title="稳健全能改枪",
                style="高性价比",
                ammo="7.62x51 M80 / M62",
                mods=(
                    WeaponModSlot("消音器", "KAC QDC 7.62 / AAC 762-SDN-6", "QDC 7.62", "配制退器直装"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "手感舒适"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "提升人机"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 1-6x24", "Razor HD Gen.2", "中远压制极佳"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "激光手电"),
                ),
                tips="原厂自带优良枪托与导轨，只需补齐消音+前握把+手枪握把+瞄具即可发挥 T1 战力。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="m1a",
        tier="T1",
        name="春田 M1A",
        category="精确射手步枪",
        caliber="7.62×51",
        recommended_ammo="M80 / M62 / M61",
        base_query="春田 M1A 7.62x51",
        match_keywords=("m1a",),
        summary="老牌经典 7.62×51 半自动步枪，支持 30/50 发大弹匣，换装 SASS 机匣后稳定度极高，且任务刚需极多。",
        builds=(
            WeaponBuildPlan(
                title="SASS 战术满改",
                style="满改毕业",
                ammo="7.62x51 M80 / M62",
                mods=(
                    WeaponModSlot("枪口/消音", "Lantac BMD / KAC QDC 7.62", "QDC 7.62", "静音点射"),
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "提升人机"),
                    WeaponModSlot("枪托", "KRISS Defiance DS150 枪托", "DS150", "配 SASS 机匣安装"),
                    WeaponModSlot("手枪握把", "Tactical Dynamics Hexgrip AR-15 握把", "Hexgrip", "配 SASS 机匣改善开镜速度"),
                    WeaponModSlot("瞄准镜", "SIG Sauer TANGO6T 1-6x24", "TANGO6T", "清晰性价比高"),
                ),
                tips="预算有限时可用 Archangel 聚合物枪托直接加导轨上镜，性价比极高。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="vss",
        tier="T1",
        name="VSS 绞丝机",
        category="精确射手步枪",
        caliber="9×39",
        recommended_ammo="SP-6 / BP gs / SPP gs",
        base_query="VSS",
        match_keywords=("vss", "绞丝机"),
        summary="平价版 AS VAL：同样 900RPM 内置消音，跳蚤裸枪便宜且无需任何枪口配件，低成本融化重甲首选。",
        builds=(
            WeaponBuildPlan(
                title="低预算近战融甲",
                style="高性价比",
                ammo="9x39 SP-6 / SPP",
                mods=(
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "配 B-3 夹具安装"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / SIG ROMEO8T", "ROMEO8T", "配燕尾槽侧镜架"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "极低成本腰射加成"),
                    WeaponModSlot("弹匣", "SR3M.130 9x39 30发弹匣", "SR3M.130", "必带 30 发大弹匣"),
                ),
                tips="非常适合预算 15–20 万内直接进工厂/储备站地堡/宿舍抓大金。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="sr3m",
        tier="T1",
        name="SR-3M 紧凑突击步枪",
        category="突击步枪",
        caliber="9×39",
        recommended_ammo="SP-6 / BP gs / SPP gs",
        base_query="SR-3M 9x39",
        match_keywords=("sr-3m", "sr3m"),
        summary="900RPM 9×39 新锐紧凑步枪，过热控制与人机表现优于传统 VSS，配 30 发专用弹匣近战极猛。",
        builds=(
            WeaponBuildPlan(
                title="近中机动满改",
                style="近战泼水",
                ammo="9x39 SP-6 / BP gs",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "稳定压枪"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 全息", "EXPS3-0", "视野清爽"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "室内腰射"),
                    WeaponModSlot("弹匣", "SR3M.130 9x39 30发弹匣", "SR3M.130", "满火力持续输出"),
                ),
                tips="装专用快拆消音器后兼顾隐蔽与低后座，是 VAL 的优秀平替。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="p90",
        tier="T1",
        name="FN P90",
        category="冲锋枪",
        caliber="5.7×28",
        recommended_ammo="SS190 / L191",
        base_query="FN P90 5.7x28",
        match_keywords=("p90",),
        summary="900RPM + 50发超大弹容 + 激光般零后座，几乎不用改枪即满战力；唯一短板是 50 发弹匣装弹略慢。",
        builds=(
            WeaponBuildPlan(
                title="即插即用静音激光",
                style="高性价比",
                ammo="5.7x28 SS190 / L191",
                mods=(
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / Leupold DeltaPoint", "DeltaPoint", "配低矮皮轨不遮视野"),
                    WeaponModSlot("战术装置", "NcSTAR TBL / X400 Ultra", "TBL", "侧轨激光"),
                ),
                tips="尽量多带几个提前压满的 50 发透明弹匣进图，避免局内慢速手压子弹。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="vector_45",
        tier="T1",
        name="KRISS Vector .45 ACP",
        category="冲锋枪",
        caliber=".45 ACP",
        recommended_ammo=".45 ACP AP / RIP (修脚)",
        base_query="Vector Gen.2 .45 ACP",
        match_keywords=("vector .45", "vector gen.2 .45"),
        summary="1100RPM 恐怖射速的近战绞肉机，.45 AP 穿 4/5 级甲极快、RIP 修脚瞬间融化，几乎无垂直后座。",
        builds=(
            WeaponBuildPlan(
                title="室内闪电近战",
                style="近战泼水",
                ammo=".45 ACP AP / RIP",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "极快开镜"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / DeltaPoint", "XPS3-0", "近战全息"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "手电致盲+腰射"),
                ),
                tips="射速 1100RPM 瞬间清空 30 发弹匣，务必多带 4–5 个备用弹匣，专注 30 米内室内交火。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="vector_9",
        tier="T1",
        name="KRISS Vector 9×19",
        category="冲锋枪",
        caliber="9×19",
        recommended_ammo="PBP (7N31) / AP 6.3 / RIP",
        base_query="Vector Gen.2 9x19",
        match_keywords=("vector 9x19", "vector gen.2 9x19"),
        summary="950RPM 配 50 发大弹鼓，零后座精准扫头与修脚兼优，PvE 清场与刷工厂/实验室非常解压。",
        builds=(
            WeaponBuildPlan(
                title="50 发弹鼓静音扫射",
                style="近战泼水",
                ammo="9x19 PBP / AP 6.3",
                mods=(
                    WeaponModSlot("前握把", "Magpul RVG / SE-5 Express", "Magpul RVG", "轻量稳压"),
                    WeaponModSlot("瞄具", "SIG Sauer ROMEO8T / EXPS3-0", "ROMEO8T", "视野开阔"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "腰射锁头"),
                ),
                tips="配 50 发弹鼓持久火力惊人，打高甲敌人优先瞄面罩或换 PBP 穿甲弹。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="ak12",
        tier="T1",
        name="AK-12",
        category="突击步枪",
        caliber="5.45×39",
        recommended_ammo="7N40 / BS / BP / BT",
        base_query="AK-12 5.45x39",
        match_keywords=("ak-12", "ak12"),
        summary="700RPM 现代高精度 5.45 AK，自带全长皮卡汀尼导轨，无需复杂改枪即具备极佳的压枪手感，60 发弹匣易得。",
        builds=(
            WeaponBuildPlan(
                title="极简高性价比满战",
                style="高性价比",
                ammo="5.45x39 BP / BT / 7N40",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "极佳综合手感"),
                    WeaponModSlot("瞄准镜", "SIG Sauer TANGO6T / EXPS3-0", "TANGO6T", "直装防尘盖导轨"),
                    WeaponModSlot("战术装置", "Steiner DBAL-PL", "DBAL-PL", "激光手电"),
                    WeaponModSlot("弹匣", "6L31 5.45 60发弹匣", "6L31", "极高性价比大弹容"),
                ),
                tips="原厂自带制退与皮轨，预算充足装原厂专用 AK-12 消音即可成为 5.45 顶级步枪。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="nl545",
        tier="T1",
        name="NL545 (DI / GP)",
        category="突击步枪",
        caliber="5.45×39",
        recommended_ammo="7N40 / BS / BP / BT",
        base_query="NL545",
        match_keywords=("nl545",),
        summary="采用 AR-15 现代化架构的 5.45×39 新锐步枪，高射速与顶级人机兼备，5.45 口径当前综合最强平台之一。",
        builds=(
            WeaponBuildPlan(
                title="现代化 AR 生态满改",
                style="满改毕业",
                ammo="5.45x39 BP / BS / 7N40",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "高人机稳压"),
                    WeaponModSlot("枪托", "KRISS Defiance DS150 枪托", "DS150", "AR 托芯直装"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "拉高人机"),
                    WeaponModSlot("瞄准镜", "EOTech Vudu 1-6x24", "Vudu 1-6x24", "全距离通吃"),
                    WeaponModSlot("弹匣", "6L18 5.45x39 45发弹匣", "6L18", "高可靠 45 发大弹匣"),
                ),
                tips="DI 版本更轻快、GP 版本更稳健，均可直接吃满 5.45 高穿弹药库。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="aug_a3",
        tier="T1",
        name="Steyr AUG A3",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M855A1 / M856A1 / SOST",
        base_query="Steyr AUG A3 5.56x45",
        match_keywords=("aug a3", "aug a1", "steyr aug"),
        summary="新手与老手都爱不释手的 5.56 神枪：裸枪自带极低水平后座，装个瞄具+消音就稳如激光，改枪花销几乎为零。",
        builds=(
            WeaponBuildPlan(
                title="零烦恼超值消音激光",
                style="高性价比",
                ammo="5.56x45 M856A1 / M855A1",
                mods=(
                    WeaponModSlot("消音器", "Surefire SOCOM556-RC2 / 原厂消音", "SOCOM556-RC2", "静音极稳"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / TANGO6T 1-6", "TANGO6T", "A3 自带顶部皮轨"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "提升近距离腰射"),
                ),
                tips="务必选 AUG A3（带皮轨可自由换镜），不要买固定 1.5x 镜的 AUG A1。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="svds",
        tier="T1",
        name="德拉贡诺夫 SVDS",
        category="精确射手步枪",
        caliber="7.62×54R",
        recommended_ammo="SNB / BT / PS (高穿)",
        base_query="SVDS 7.62x54R",
        match_keywords=("svds", "德拉贡诺夫"),
        summary="7.62×54R 强穿连狙，SNB/BT 弹轻松洞穿 6 级重甲，也是「惩罚者6」等核心任务必用武器。",
        builds=(
            WeaponBuildPlan(
                title="静音高人机惩罚者满改",
                style="满改毕业",
                ammo="7.62x54R PS / BT / SNB",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 / Strike Cobra 握把", "SE-5 Express", "配 SAG MK1 护木大幅加人机"),
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 / Vudu 1-6", "Vudu 1-6x24", "中远精准击杀"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "弥补近战遭遇"),
                ),
                tips="SVDS 原厂人机很低且枪身长，装 SAG 护木 + 消音器后手感质变。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="axmc",
        tier="T1",
        name="AI AXMC (.338 LM)",
        category="栓动狙击",
        caliber=".338 Lapua Magnum",
        recommended_ammo=".338 LM FMJ / AP",
        base_query="AXMC .338 LM",
        match_keywords=("axmc",),
        summary="栓动狙击步枪绝对王者，.338 FMJ/AP 超远距离一枪毙命，森林/灯塔/海岸线远程狙击统治者。",
        builds=(
            WeaponBuildPlan(
                title="远程静音栓狙",
                style="静音潜行",
                ammo=".338 LM FMJ / AP",
                mods=(
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 / 高倍狙击镜", "Razor HD Gen.2", "高倍清晰测距"),
                    WeaponModSlot("手枪握把", "Tactical Dynamics Hexgrip AR-15 握把", "Hexgrip", "配 GTAC 转接器拉高开镜持久力"),
                ),
                tips="解锁后极适合单人远狙与刷 BOSS，记得带轻便冲锋枪防近身。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="saiga12_fa",
        tier="T1",
        name="Saiga-12K FA (全自动)",
        category="霰弹枪",
        caliber="12/70",
        recommended_ammo="箭形弹 (Flechette) / 食人鱼 / AP-20",
        base_query="Saiga-12K 12 铅径自动霰弹枪",
        match_keywords=("saiga-12k fa", "saiga-12k 12 铅径自动霰弹枪", "saiga-12k 12ga automatic"),
        summary="全自动 12G 霰弹炮，配 20 发弹鼓与箭形弹/食人鱼在工厂与室内转角拥有绝对火力压制。",
        builds=(
            WeaponBuildPlan(
                title="工厂清场全自动喷子",
                style="近战泼水",
                ammo="12/70 箭形弹 / 食人鱼",
                mods=(
                    WeaponModSlot("前握把", "Zenit RK-2 / Magpul RVG", "Magpul RVG", "稳定压制连喷"),
                    WeaponModSlot("手枪握把", "Zenit RK-3 AK 握把", "Zenit RK-3", "提升人机"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / ROMEO8T", "ROMEO8T", "近战快瞄"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "手电致盲"),
                ),
                tips="20 发弹鼓需要 2×2 胸挂格（如 Alpha/TV-110/Bagariy），常规作战也可带 10 发长弹匣。",
            ),
        ),
    ),

    # ==================== T2：中坚实用 / 高性价比过渡 ====================
    WeaponTierProfile(
        key="ak74n",
        tier="T2",
        name="AK-74N",
        category="突击步枪",
        caliber="5.45×39",
        recommended_ammo="BP / BT / PP / BS",
        base_query="AK-74N 5.45x39",
        match_keywords=("ak-74n", "ak-74m", "ak-74", "aks-74"),
        summary="塔科夫中前期国民步枪，裸枪与配件遍地可捡、60 发弹匣极其便宜，满改华夫消音后压枪非常稳健。",
        builds=(
            WeaponBuildPlan(
                title="Waffle 华夫满改方案",
                style="满改毕业",
                ammo="5.45x39 BP / BT",
                mods=(
                    WeaponModSlot("消音器", "Hexagon Wafflemaker 5.45 消音", "Wafflemaker", "5.45 减后座神级消音"),
                    WeaponModSlot("护木", "VLTOR CMRD / Zenit B-30 护木", "VLTOR CMRD", "高属性护木"),
                    WeaponModSlot("防尘盖", "Zenit B-33 AK 防尘盖", "Zenit B-33", "顶部全长皮轨装镜"),
                    WeaponModSlot("枪托", "Magpul Zhukov-S / Zenit PT-3", "Zhukov-S", "极佳减后座枪托"),
                    WeaponModSlot("前握把", "Zenit RK-1 B-25U / SE-5", "SE-5 Express", "兼顾人机"),
                    WeaponModSlot("手枪握把", "Zenit RK-3 AK 握把", "Zenit RK-3", "实用高人机"),
                    WeaponModSlot("弹匣", "6L31 5.45 60发弹匣", "6L31", "必带大弹匣"),
                ),
                tips="若预算有限，换 JMAC RRD-4C 制退器 + Zhukov 枪托 + 侧镜架即可半价成型。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="akm",
        tier="T2",
        name="AKM / AKMN",
        category="突击步枪",
        caliber="7.62×39",
        recommended_ammo="PP gzh / PS gzh / BP gzh",
        base_query="AKMN 7.62x39",
        match_keywords=("akmn", "akms", "akm"),
        summary="前中期高性价比 7.62 步枪，海岸线「惩罚者」等任务必打，换装 Zhukov 托 + RRD-4C 后操控大幅改善。",
        builds=(
            WeaponBuildPlan(
                title="高性价比任务实战改",
                style="高性价比",
                ammo="7.62x39 PS / PP gzh",
                mods=(
                    WeaponModSlot("枪口", "JMAC RRD-4C 7.62 制退器", "JMAC RRD-4C 7.62x39", "性价比最高压枪制退"),
                    WeaponModSlot("枪托", "AKM/AK-74 Magpul Zhukov-S 枪托", "Zhukov-S", "核心减后座件"),
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "便宜好用"),
                    WeaponModSlot("手枪握把", "Zenit RK-3 AK 握把", "Zenit RK-3", "补人机"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / 侧镜架红点", "XPS3-0", "清晰不抖"),
                ),
                tips="优先买带侧镜槽的 AKMN（而不是光板 AKM），省掉昂贵防尘盖就能直接上镜。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="scar_l",
        tier="T2",
        name="FN SCAR-L (Mk 16)",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M855A1 / M856A1",
        base_query="FN SCAR-L 5.56x45",
        match_keywords=("scar-l", "mk 16", "mk16"),
        summary="650RPM 极其稳健的 5.56 步枪，几乎零改装即非常准，唯独射速低于 M4/416，近战对枪略吃亏。",
        builds=(
            WeaponBuildPlan(
                title="平价精准步枪",
                style="高性价比",
                ammo="5.56x45 M856A1 / M855A1",
                mods=(
                    WeaponModSlot("消音器", "Surefire SOCOM556-RC2 消音", "SOCOM556-RC2", "静音极稳"),
                    WeaponModSlot("前握把", "Magpul RVG / SE-5 Express", "Magpul RVG", "轻量稳压"),
                    WeaponModSlot("瞄具", "SIG Sauer TANGO6T / EXPS3-0", "TANGO6T", "中距离架枪极稳"),
                ),
                tips="适合偏爱中距离稳点爆头的玩家，低后座零上手门槛。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mdr_556",
        tier="T2",
        name="沙漠科技 MDR 5.56×45",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M855A1 / M856A1 / SOST",
        base_query="沙漠科技 MDR 5.56x45",
        match_keywords=("mdr 5.56",),
        summary="沙色无托 5.56 步枪，免改枪即插即用、人机高、手感好，中前期替代高改 M4 的极佳过渡选择。",
        builds=(
            WeaponBuildPlan(
                title="即插即用三件套",
                style="高性价比",
                ammo="5.56x45 M856A1 / M855A1",
                mods=(
                    WeaponModSlot("消音器", "Surefire SOCOM556-RC2", "SOCOM556-RC2", "平价静音"),
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "便宜加人机"),
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 全息", "EXPS3-0", "开镜极快"),
                ),
                tips="买来装镜+前握把+激光就能直接进图，非常适合前期不想花大价钱改 M4 时使用。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="g36",
        tier="T2",
        name="HK G36",
        category="突击步枪",
        caliber="5.56×45",
        recommended_ammo="M856A1 / M855A1",
        base_query="HK G36 5.56x45",
        match_keywords=("g36",),
        summary="750RPM 经济型 5.56 突击步枪，价格低廉、自带皮轨，前期解锁后性价比出众。",
        builds=(
            WeaponBuildPlan(
                title="经济实用 5.56",
                style="经济开荒",
                ammo="5.56x45 M856A1 / SOST",
                mods=(
                    WeaponModSlot("消音器", "Daniel Defence WAVE QD / RC2", "WAVE QD", "静音稳压"),
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "基础控枪"),
                    WeaponModSlot("瞄具", "SIG Sauer ROMEO8T / EXPS3-0", "ROMEO8T", "换掉原厂高架镜更顺手"),
                ),
                tips="优先把原厂高提把换成低矮顶轨再装全息/倍镜，视线高度更舒服。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mpx",
        tier="T2",
        name="SIG MPX",
        category="冲锋枪",
        caliber="9×19",
        recommended_ammo="PBP (7N31) / AP 6.3 / RIP",
        base_query="SIG MPX 9x19",
        match_keywords=("mpx",),
        summary="850RPM 高颜值激光 9×19 冲锋枪，改装上限极高，长管满改后几乎零后座，专打面罩与修脚。",
        builds=(
            WeaponBuildPlan(
                title="零后座激光扫头",
                style="高性价比",
                ammo="9x19 AP 6.3 / PBP",
                mods=(
                    WeaponModSlot("前握把", "Stark SE-5 Express 握把", "SE-5 Express", "极稳控枪"),
                    WeaponModSlot("手枪握把", "HK Ergo PSG-1 握把", "Ergo PSG-1", "高人机"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / ROMEO8T", "XPS3-0", "室内锁头"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "腰射神器"),
                ),
                tips="配 41 发弹匣兼顾续航与高人机，机械师前期还能低成本换购长管预设。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="rfb",
        tier="T2",
        name="Kel-Tec RFB",
        category="精确射手步枪",
        caliber="7.62×51",
        recommended_ammo="M80 / BCP FMJ",
        base_query="Kel-Tec RFB",
        match_keywords=("rfb",),
        summary="前期最便宜的大口径 7.62×51 半自动步枪，Skier 2 级即可购买，低成本越级击杀重甲大佬的利器。",
        builds=(
            WeaponBuildPlan(
                title="极简穷人战神",
                style="经济开荒",
                ammo="7.62x51 BCP FMJ / M80",
                mods=(
                    WeaponModSlot("消音器", "AAC 762-SDN-6 消音", "762-SDN-6", "低成本静音"),
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "补人机"),
                    WeaponModSlot("瞄准镜", "SIG Sauer TANGO6T / Burris TAC30", "TANGO6T", "中远精准打击"),
                ),
                tips="RFB 无法安装侧面战术激光，定位偏中远距离开镜点射，性价比无敌。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mp155",
        tier="T2",
        name="MP-155 霰弹枪",
        category="霰弹枪",
        caliber="12/70",
        recommended_ammo="箭形弹 / 食人鱼 / Magnum 鹿弹 / AP-20",
        base_query="MP-155 12铅径",
        match_keywords=("mp-155", "mp155"),
        summary="前期最好用的半自动喷子，解锁 Ultima 套件后外观炫酷且高人机，工厂/立交桥「配置」任务必备。",
        builds=(
            WeaponBuildPlan(
                title="半自动近战清场",
                style="高性价比",
                ammo="12/70 食人鱼 / 箭形弹",
                mods=(
                    WeaponModSlot("瞄具", "Leupold DeltaPoint / ROMEO8T", "DeltaPoint", "轻便快瞄"),
                    WeaponModSlot("战术装置", "SureFire X400 Ultra", "X400 Ultra", "工厂手电激光必备"),
                ),
                tips="升级 8 发加长弹仓管，装食人鱼/箭形弹可快速打碎 4/5 级护甲。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="dvl10",
        tier="T2",
        name="DVL-10 栓动狙击",
        category="栓动狙击",
        caliber="7.62×51",
        recommended_ammo="M61 / M62 / M80",
        base_query="DVL-10 7.62x51",
        match_keywords=("dvl-10", "dvl10"),
        summary="全游戏最安静的一体消音栓狙（Saboteur 管），极高人机且极轻，完成「射手天成」爆头任务体验最好。",
        builds=(
            WeaponBuildPlan(
                title="幽灵静音爆头狙",
                style="静音潜行",
                ammo="7.62x51 M80 / M62 / M61",
                mods=(
                    WeaponModSlot("瞄准镜", "Vortex Razor HD Gen.2 / Vudu 1-6", "Vudu 1-6x24", "视野大、测距清"),
                ),
                tips="换装 500mm 一体消音枪管后 40 米外几乎听不到枪声，单排狙击神枪。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="m700",
        tier="T2",
        name="雷明顿 Model 700",
        category="栓动狙击",
        caliber="7.62×51",
        recommended_ammo="M80 / M62 / M61",
        base_query="Model 700 7.62x51",
        match_keywords=("m700", "model 700"),
        summary="改装自由度最高的 7.62×51 栓狙，经济实惠，可极简上镜亦可换 MOD X 机匣堆满人机。",
        builds=(
            WeaponBuildPlan(
                title="静音轻量栓狙",
                style="高性价比",
                ammo="7.62x51 M80 / M62",
                mods=(
                    WeaponModSlot("消音器", "AAC 762-SDN-6 / KAC QDC 7.62", "762-SDN-6", "平价消音"),
                    WeaponModSlot("瞄准镜", "SIG Sauer TANGO6T / Vudu 1-6", "TANGO6T", "清晰高性价比"),
                ),
                tips="前期低预算跑狙首选，配合 10 发弹匣续战省心。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="rpd_m60",
        tier="T2",
        name="RPD / M60E6 / PKM 轻机枪",
        category="轻机枪",
        caliber="7.62×39 / 7.62×51",
        recommended_ammo="7.62x39 PP/BP · 7.62x51 M80",
        base_query="RPDN 7.62x39",
        match_keywords=("rpd", "m60e6", "m60e4", "pkm"),
        summary="100 发大弹链火力压制机器，PvE 防守卡点与清剿成群 AI 极其爽快，架设两脚架后几乎零后座。",
        builds=(
            WeaponBuildPlan(
                title="100 发弹链架点清潮",
                style="近战泼水",
                ammo="7.62x39 PP / 7.62x51 M80",
                mods=(
                    WeaponModSlot("瞄具", "EOTech EXPS3-0 / TANGO6T", "EXPS3-0", "RPDN/M60E6 支持装镜"),
                ),
                tips="重量大、耗体快，适合卡门/趴姿架设两脚架收割，提前打绿针/力量针体验更佳。",
            ),
        ),
    ),

    # ==================== T3：前期开荒 / 预算娱乐 / 任务专用 ====================
    WeaponTierProfile(
        key="op_sks",
        tier="T3",
        name="OP-SKS 卡宾枪",
        category="精确射手步枪",
        caliber="7.62×39",
        recommended_ammo="PS gzh / PP gzh",
        base_query="OP-SKS 7.62x39",
        match_keywords=("op-sks", "sks"),
        summary="1 级商人开荒神枪！极低成本即可发射 7.62×39 PS 弹，配合 20 发弹匣与 PSO 镜平稳度过 1–15 级。",
        builds=(
            WeaponBuildPlan(
                title="15 级前极简开荒",
                style="经济开荒",
                ammo="7.62x39 PS gzh",
                mods=(
                    WeaponModSlot("消音器", "Hexagon SKS 7.62 消音器", "Hexagon SKS", "可选静音狙击"),
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / 燕尾槽 PSO", "XPS3-0", "OP-SKS 带侧镜槽"),
                ),
                tips="买 Jaeger 1 级 OP-SKS + 20 发弹匣即可，不要在 SKS 上过度砸钱大改，有钱直接换 RFB/AKMN。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mp5",
        tier="T3",
        name="HK MP5 / MP5SD",
        category="冲锋枪",
        caliber="9×19",
        recommended_ammo="PST gzh / AP 6.3 / QuakeMaker",
        base_query="HK MP5 9x19",
        match_keywords=("mp5",),
        summary="前期极低后座开荒冲锋枪，800RPM 极其稳健，适合前期爆头打 Scav 与近距离任务。",
        builds=(
            WeaponBuildPlan(
                title="开荒静音 MP5",
                style="经济开荒",
                ammo="9x19 PST / AP 6.3",
                mods=(
                    WeaponModSlot("瞄具", "Leupold DeltaPoint / EXPS3-0", "DeltaPoint", "配顶轨直装"),
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光", "TBL", "廉价腰射辅助"),
                ),
                tips="Peacekeeper 1 级用小刀即可换购，前期零风险练枪与清 Scav 神器。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="pp19",
        tier="T3",
        name="PP-19-01 勇士",
        category="冲锋枪",
        caliber="9×19",
        recommended_ammo="PST gzh / AP 6.3",
        base_query="PP-19-01 勇士",
        match_keywords=("pp-19", "勇士"),
        summary="Prapor 1 级就能买到的极稳 9×19 冲锋枪，通用大量 AK 配件，前期极佳的头眼扫射过渡枪。",
        builds=(
            WeaponBuildPlan(
                title="低成本开荒扫头",
                style="经济开荒",
                ammo="9x19 PST / AP 6.3",
                mods=(
                    WeaponModSlot("瞄具", "EOTech XPS3-0 / 侧镜架红点", "XPS3-0", "稳定瞄头"),
                    WeaponModSlot("前握把", "Magpul RVG 前握把", "Magpul RVG", "便宜实用"),
                ),
                tips="极易满保回仓，前期做海关/工厂击杀任务极其省钱。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="kedr",
        tier="T3",
        name="PP-91 雪松 (Kedr / Klin)",
        category="冲锋枪",
        caliber="9×18PM",
        recommended_ammo="SP7 / SP8 / PBM (极致修脚)",
        base_query="PP-91 雪松",
        match_keywords=("pp-91", "雪松", "kedr", "klin"),
        summary="全游戏最强 2 万块修脚暗杀神器！900–1000RPM 配 SP7 肉伤弹 0.3 秒打黑双腿直接带走全装大佬。",
        builds=(
            WeaponBuildPlan(
                title="工厂极速修脚套",
                style="经济开荒",
                ammo="9x18PM SP7 (高肉伤)",
                mods=(
                    WeaponModSlot("战术装置", "NcSTAR TBL 蓝色激光（雪松-B 可省）", "TBL", "直瞄膝盖腰射"),
                ),
                tips="务必选内置消音的 PP-91-01 雪松-B 或高射速 Klin，切记只打腿不打甲！",
            ),
        ),
    ),
    WeaponTierProfile(
        key="mosin",
        tier="T3",
        name="莫辛-纳甘步枪",
        category="栓动狙击",
        caliber="7.62×54R",
        recommended_ammo="LPS / PS / BT / SNB",
        base_query="莫辛-纳甘 7.62x54R",
        match_keywords=("莫辛", "mosin"),
        summary="前期「塔科夫射手」系列任务核心用枪，3 万块就能打穿 4 级甲，一枪爆头人人平等。",
        builds=(
            WeaponBuildPlan(
                title="塔科夫射手任务套",
                style="经济开荒",
                ammo="7.62x54R LPS / PS",
                mods=(
                    WeaponModSlot("瞄具", "PU 3.5x 经典狙击镜（狙击型）", "PU 3.5x步枪瞄准镜", "原厂廉价倍镜"),
                ),
                tips="近距离任务买步兵短管，远程任务买狙击型配 PU 镜，性价比拉满。",
            ),
        ),
    ),
    WeaponTierProfile(
        key="ks23m",
        tier="T3",
        name="TOZ KS-23M",
        category="霰弹枪",
        caliber="23×75mm",
        recommended_ammo="Shrapnel-10 (一喷修脚秒杀) · 星星闪光弹",
        base_query="TOZ KS-23M",
        match_keywords=("ks-23", "ks23"),
        summary="娱乐与阴人上限极高的 4 号口径炮管喷子，Shrapnel-10 贴脸打腿一枪秒杀，配星星闪光弹令对手彻底失明。",
        builds=(
            WeaponBuildPlan(
                title="工厂修脚/闪光娱乐",
                style="近战泼水",
                ammo="23x75 Shrapnel-10 / 星星闪光弹",
                mods=(),
                tips="裸枪即满战力无需任何配件，仅 4 发弹容切记打完缩掩体换弹。",
            ),
        ),
    ),
)


def lookup_weapon_tier(item_or_name: ItemRecord | str) -> WeaponTierProfile | None:
    """根据物品记录或武器名称快速反查其 T0–T3 推荐梯队档案（非枪械返回 None）。"""
    if isinstance(item_or_name, ItemRecord):
        # 仅匹配枪械或枪械预设，避免“M4A1 护木/弹匣”误标为 T0 武器
        tags = item_or_name.tags or []
        if tags and ("gun" not in tags) and ("preset" not in tags):
            return None
        haystack = " ".join(
            (
                item_or_name.name or "",
                item_or_name.short_name or "",
                item_or_name.en_name or "",
                item_or_name.en_short_name or "",
            )
        ).lower()
    else:
        haystack = (item_or_name or "").strip().lower()
    if not haystack:
        return None

    # 特殊区分 MDR 7.62 (T0) 与 MDR 5.56 (T2)
    if "mdr" in haystack:
        if "7.62" in haystack:
            return next((p for p in WEAPON_TIER_PROFILES if p.key == "mdr_762"), None)
        if "5.56" in haystack:
            return next((p for p in WEAPON_TIER_PROFILES if p.key == "mdr_556"), None)

    # 特殊区分 Vector .45 vs Vector 9x19
    if "vector" in haystack:
        if "9x19" in haystack:
            return next((p for p in WEAPON_TIER_PROFILES if p.key == "vector_9"), None)
        if ".45" in haystack or "45" in haystack:
            return next((p for p in WEAPON_TIER_PROFILES if p.key == "vector_45"), None)

    # 特殊区分 Saiga-12K FA（T1 全自动）与半自动版（严禁把中文“半自动”误判为全自动！）
    if "saiga-12" in haystack:
        is_semi = ("半自动" in haystack) or ("semi-automatic" in haystack) or ("semi-auto" in haystack)
        if ("fa" in haystack) or ((not is_semi) and ("自动" in haystack or "automatic" in haystack)):
            return next((p for p in WEAPON_TIER_PROFILES if p.key == "saiga12_fa"), None)
        return None

    # 优先最长关键字匹配（防 "mcx" 抢走 "mcx spear"）
    best_match: tuple[int, WeaponTierProfile] | None = None
    for prof in WEAPON_TIER_PROFILES:
        for kw in prof.match_keywords:
            kw_low = kw.lower()
            if kw_low in haystack:
                if best_match is None or len(kw_low) > best_match[0]:
                    best_match = (len(kw_low), prof)
    return best_match[1] if best_match is not None else None


def filter_weapon_profiles(
    *,
    tier: str = "ALL",
    category: str = "全部",
    query: str = "",
) -> list[WeaponTierProfile]:
    """按梯队、枪种与搜索词筛选内置武器推荐档案。"""
    t_norm = (tier or "ALL").strip().upper()
    c_norm = (category or "全部").strip()
    q_low = (query or "").strip().lower()
    out: list[WeaponTierProfile] = []
    for p in WEAPON_TIER_PROFILES:
        if t_norm != "ALL" and p.tier != t_norm:
            continue
        if c_norm != "全部" and p.category != c_norm:
            continue
        if q_low:
            blob = f"{p.tier} {p.name} {p.category} {p.caliber} {p.recommended_ammo} {p.summary} {' '.join(p.match_keywords)}".lower()
            if q_low not in blob:
                continue
        out.append(p)
    return out


def _match_best_db_item(
    items: list[ItemRecord],
    query: str,
    *,
    want_gun: bool,
    allowed_uids: frozenset[str] | None = None,
) -> ItemRecord | None:
    ql = (query or "").strip().lower()
    if not ql or not items:
        return None
    tokens = [tok for tok in ql.split() if tok]
    cands: list[tuple[int, int, int, int, ItemRecord]] = []
    for it in items:
        tags = it.tags or []
        is_gun = "gun" in tags
        is_preset = "preset" in tags
        if want_gun:
            if not is_gun or is_preset:
                continue
        else:
            if is_gun or is_preset:
                continue
        joined = f"{it.name} {it.short_name} {it.en_name} {it.en_short_name}".lower()
        if ql in joined:
            score = 2
        elif len(tokens) > 1 and all(tok in joined for tok in tokens):
            score = 1
        else:
            continue
        is_legal = 1 if (allowed_uids is not None and it.uid in allowed_uids) else 0
        has_price = 1 if it.best_price > 0 else 0
        cands.append((is_legal, score, has_price, -len(it.name), it))
    if not cands:
        return None
    cands.sort(key=lambda r: (r[0], r[1], r[2], r[3]), reverse=True)
    return cands[0][4]


def _resolve_default_preset_price(all_items: list[ItemRecord], base_item: ItemRecord) -> int:
    """对 noFlea 裸机匣底枪（如 SPEAR 6.8 / SCAR-H / RPDN），回退读取官方默认整枪预设价避免成本严重低估。"""
    base_price = int(base_item.best_price or 0)
    tags = base_item.tags or []
    if base_price >= 25_000 or "noFlea" not in tags:
        return base_price
    b_name = (base_item.name or "").strip().lower()
    b_en = (base_item.en_name or "").strip().lower()
    best_preset_price = base_price
    for it in all_items:
        it_tags = it.tags or []
        if "preset" not in it_tags or it.best_price <= best_preset_price:
            continue
        nm = (it.name or "").lower()
        en = (it.en_name or "").lower()
        if not (("默认" in nm) or ("default" in en)):
            continue
        if (b_name and b_name in nm) or (b_en and b_en in en):
            best_preset_price = int(it.best_price)
    if best_preset_price > int(base_price * 1.5):
        return best_preset_price
    return base_price


def resolve_weapon_build_pricing(
    profile: WeaponTierProfile,
    build: WeaponBuildPlan,
    db: PriceDatabase,
) -> ResolvedWeaponBuild:
    """结合当前 PvE/PvP 物价库，实时解析底枪与推荐改枪配件的市场价格（优先遵循官方合法配件图谱）。"""
    all_items = db.all_items()
    base_item = _match_best_db_item(all_items, profile.base_query, want_gun=True)
    base_price = _resolve_default_preset_price(all_items, base_item) if base_item is not None else 0
    legal_mods = db.legal_mods_for_weapon(base_item.uid) if base_item is not None else frozenset()
    allowed = legal_mods if legal_mods else None

    resolved_mods: list[ResolvedBuildMod] = []
    mods_total = 0
    for m in build.mods:
        matched = _match_best_db_item(all_items, m.query, want_gun=False, allowed_uids=allowed)
        p = int(matched.best_price) if matched is not None else 0
        mods_total += p
        resolved_mods.append(
            ResolvedBuildMod(
                slot=m.slot,
                display_name=matched.name if matched is not None else m.display_name,
                note=m.note,
                item=matched,
                price=p,
            )
        )
    return ResolvedWeaponBuild(
        base_item=base_item,
        base_price=base_price,
        mods=resolved_mods,
        mods_total_price=mods_total,
        total_estimated_price=base_price + mods_total,
    )


def format_weapon_build_clipboard(
    profile: WeaponTierProfile,
    build: WeaponBuildPlan,
    resolved: ResolvedWeaponBuild,
    *,
    mode: str = "PVE",
) -> str:
    """将武器梯队与改枪方案格式化为简洁中文清单，便于一键复制分享或照单配枪。"""
    lines = [
        f"[{profile.tier} · {profile.category}] {profile.name} — {build.title} ({build.style})",
        f"口径/推荐弹药：{profile.caliber} · {build.ammo}",
        f"实时预估总价 ({mode.upper()})：{format_price_zh(resolved.total_estimated_price) or '未知'}"
        f"（底枪 {format_price_zh(resolved.base_price) or '-'} + 配件 {format_price_zh(resolved.mods_total_price) or '0'}）",
    ]
    if resolved.mods:
        lines.append("推荐核心配件：")
        for m in resolved.mods:
            p_str = format_price_zh(m.price) if m.price > 0 else "按需购买"
            note_str = f"（{m.note}）" if m.note else ""
            lines.append(f"  - [{m.slot}] {m.display_name} — {p_str}{note_str}")
    if build.tips:
        lines.append(f"配枪建议：{build.tips}")
    return "\n".join(lines)
