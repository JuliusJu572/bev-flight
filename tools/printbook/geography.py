"""Separate navigation, fixed-camera search and matched word swaps."""

from __future__ import annotations

from article.closing import ledger_rows, switches

from .layout import Book, h, metrics, note, p, read, source, table


def new_area(b: Book):
    t = b.t
    tracks, outcomes = ledger_rows(t)
    alternatives, q, w = switches(t)
    r = outcomes["all"]
    m = r["motion"]
    n = w["overall"]
    b.page(
        t("把同一套方法带到新区", "Three tests in unfamiliar districts"),
        t("地理迁移  /  三个独立分母", "Geographic transfer  /  Separate panels"),
        t(
            "西、南和东南三片共 24 km² 的地块独立于训练和选型。保留拒飞和负例。每条指令只计一次，同起点的模型对照单列。",
            "Three blocks covering 24 km² lay outside training and model selection. Counts include declined launches and negative controls. Each comparison uses the same requests.",
        ),
        metrics(
            (
                f"{r['combined']} / {r['requests']}",
                t("巡测辅助 · 含连续复核", "Survey · full route audit"),
            ),
            (f"{q['strict']} / {q['n']}", t("双相机 · 严格定位", "Two cameras · strict")),
            (
                f"{w['strict_pairs']} / {n['n']}",
                t("成对换词 · 严格通过", "Word swaps · strict pairs"),
            ),
        ),
        h(t("给定终点，每类 24 条任务", "Known endpoints, 24 requests per family")),
        table(
            t(
                "复测区用于开发。新区两行对照局部感知和先前的自动巡测。",
                "The review set informed development. New routes compare local sensing with prior survey support.",
            ),
            t(
                ["策略", "请求", "起飞", "到达", "任务", "含复核", "改线/km"],
                ["Policy", "Asked", "Flew", "Arrived", "Mission", "Audited", "Replans/km"],
            ),
            tracks,
            css="dense",
            focus=2,
        ),
        p(
            t(
                f"新区巡测组安全到达的轨迹共 {m['km']:.1f} km，改线 {m['replans']} 次。走廊任务还要检查连续轨迹上的覆盖率。安全违规 {len(r['unsafe'])} 次。连续复核中边界存疑也算未通过。",
                f"Survey-assisted safe arrivals in the new area covered {m['km']:.1f} km with {m['replans']} replans. The route audit adds continuous corridor checks. Uncertain cases count as misses. Safety violations in this arm numbered {len(r['unsafe'])}.",
            )
        ),
        h(t("不给终点，只看机载画面", "No goal coordinates or survey prior")),
        table(
            t(
                "有框和无框按严格通过的正例计。正确停车的负例也计入总数。",
                "Box counts cover strict positive passes. Totals include correct stops on absence controls.",
            ),
            t(
                ["识别", "任务", "严格", "有框", "无框", "误转"],
                ["Reader", "Mission", "Strict", "With box", "No box", "False turns"],
            ),
            alternatives,
            css="dense",
            focus=4,
        ),
        p(
            t(
                f"混合方案有 {q['positive_precise']} 条正例通过严格检查，要求至少三个机位且不少于三分之二的投票机位能在 5 m 内确认同类表面。接触 {q['contacts']} 次，触及禁区 {q['incursions']} 次。",
                f"Hybrid passed {q['positive_precise']} positive requests with a correct surface within 5 m at three or more poses representing at least two thirds of votes. It recorded {q['contacts']} contacts and {q['incursions']} fence breaches.",
            )
        ),
        note(
            t("换一个词，还会在原地转弯吗", "Would changing one word suppress the turn?"),
            t(
                f"同一次搜索只替换河、湖或池这个词。五帧版本 {n['both']}/{n['n']} 对均做对动作，加入更严的定位条件后有 {w['strict_pairs']} 对。辨认水体细类仍是难点。",
                f"Replace only river, lake or pool. The five-frame model passed both commands on {n['both']}/{n['n']} pairs, with {w['strict_pairs']} passing the position audit. The subtype remains difficult.",
            ),
            True,
        ),
        read(
            (t("逐趟记录", "Route ledger"), b.site("missions/?panel=transfer")),
            (
                t("搜索对照", "Search rows"),
                source("reports/transfer24/onboard/columns/comparison.csv"),
            ),
            (
                t("水体名词", "Water pairs"),
                source("reports/transfer24/water/transfer-temporal.json"),
            ),
        ),
        css="tight",
    )
