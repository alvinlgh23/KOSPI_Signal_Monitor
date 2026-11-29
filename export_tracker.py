"""
Korea export composition tracker.

Reads official MOTIR monthly export figures for the 20 major items
(data/motir_exports.json) and computes each industry's share of total goods
exports, its YoY change, its contribution to headline growth, and how
concentrated the export base is.

Prior-year values are implied from the published YoY rates
(prior = value / (1 + yoy/100)), so they inherit the rounding of the release.
"""

import json
from pathlib import Path
from typing import Optional

DATA_PATH = Path(__file__).resolve().parent / "data" / "motir_exports.json"

# (Korean name used in releases, key, English label, group)
ITEMS = [
    ("반도체", "semiconductors", "Semiconductors", "ICT"),
    ("컴퓨터", "computers", "Computers / SSD", "ICT"),
    ("무선통신기기", "wireless", "Wireless devices", "ICT"),
    ("디스플레이", "display", "Displays", "ICT"),
    ("가전", "appliances", "Home appliances", "ICT"),
    ("자동차", "autos", "Automobiles", "Transport"),
    ("자동차부품", "auto_parts", "Auto parts", "Transport"),
    ("선박", "ships", "Ships", "Transport"),
    ("석유제품", "petroleum", "Petroleum products", "Energy & materials"),
    ("석유화학", "petrochem", "Petrochemicals", "Energy & materials"),
    ("철강", "steel", "Steel", "Energy & materials"),
    ("비철금속", "nonferrous", "Non-ferrous metals", "Energy & materials"),
    ("일반기계", "machinery", "General machinery", "Machinery & electrical"),
    ("전기기기", "electrical", "Electrical equipment", "Machinery & electrical"),
    ("이차전지", "batteries", "Secondary batteries", "Machinery & electrical"),
    ("바이오헬스", "biohealth", "Bio-health", "Consumer & other"),
    ("화장품", "cosmetics", "Cosmetics", "Consumer & other"),
    ("농수산식품", "agrifood", "Agri-food & seafood", "Consumer & other"),
    ("섬유", "textiles", "Textiles", "Consumer & other"),
    ("생활용품", "household", "Household goods", "Consumer & other"),
]
ITEM_META = {ko: {"key": key, "label": en, "group": group} for ko, key, en, group in ITEMS}
OTHERS_KEY = "others"


def load_dataset(path: Path = DATA_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _implied_prior(value: Optional[float], yoy: Optional[float]) -> Optional[float]:
    if value is None or yoy is None or yoy <= -100:
        return None
    return value / (1 + yoy / 100)


def _r(x: Optional[float], nd: int = 2) -> Optional[float]:
    return None if x is None else round(x, nd)


def validate_month(month: dict) -> list[str]:
    """Return human-readable data-quality warnings for one month's record."""
    warnings = []
    total = (month.get("total") or {}).get("v")
    if not total or total <= 0:
        return ["Missing or non-positive total exports."]
    items = month.get("items") or {}
    unknown = sorted(set(items) - set(ITEM_META))
    if unknown:
        warnings.append(f"Unknown item names ignored: {', '.join(unknown)}.")
    missing = [ko for ko in ITEM_META if (items.get(ko) or {}).get("v") is None]
    if missing:
        warnings.append(f"No value published for: {', '.join(missing)}.")
    listed = sum((items.get(ko) or {}).get("v") or 0 for ko in ITEM_META)
    if listed > total * 1.005:
        warnings.append(
            f"Listed items sum to {listed:.1f}, above total {total:.1f}; check the source figures."
        )
    return warnings


def month_composition(month: dict) -> dict:
    """Share, YoY, implied prior-year share and growth contribution per item."""
    total = month["total"]["v"]
    total_yoy = month["total"].get("yoy")
    prior_total = _implied_prior(total, total_yoy)
    raw_items = month.get("items") or {}

    rows = []
    listed_value = 0.0
    listed_prior = 0.0
    prior_complete = prior_total is not None
    for ko, meta in ITEM_META.items():
        rec = raw_items.get(ko) or {}
        value = rec.get("v")
        if value is None:
            continue
        yoy = rec.get("yoy")
        prior = _implied_prior(value, yoy)
        listed_value += value
        if prior is None:
            prior_complete = False
        else:
            listed_prior += prior
        share = value / total * 100
        prior_share = prior / prior_total * 100 if prior is not None and prior_total else None
        rows.append({
            "key": meta["key"],
            "name_ko": ko,
            "label": meta["label"],
            "group": meta["group"],
            "value": _r(value, 1),
            "yoy": yoy,
            "share": _r(share),
            "prior_share": _r(prior_share),
            "share_change_pp": _r(share - prior_share) if prior_share is not None else None,
            "contribution_pp": _r((value - prior) / prior_total * 100) if prior is not None and prior_total else None,
        })

    others_value = max(total - listed_value, 0.0)
    others_prior = (prior_total - listed_prior) if prior_complete else None
    others_share = others_value / total * 100
    others_prior_share = others_prior / prior_total * 100 if others_prior is not None and prior_total else None
    rows.append({
        "key": OTHERS_KEY,
        "name_ko": "기타",
        "label": "All other goods",
        "group": "Other",
        "value": _r(others_value, 1),
        "yoy": _r((others_value / others_prior - 1) * 100, 1) if others_prior and others_prior > 0 else None,
        "share": _r(others_share),
        "prior_share": _r(others_prior_share),
        "share_change_pp": _r(others_share - others_prior_share) if others_prior_share is not None else None,
        "contribution_pp": _r((others_value - others_prior) / prior_total * 100) if others_prior is not None else None,
    })

    named = sorted((r for r in rows if r["key"] != OTHERS_KEY), key=lambda r: r["value"], reverse=True)
    shares = [r["value"] / total * 100 for r in rows]
    groups: dict[str, float] = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0.0) + r["value"]

    return {
        "total": total,
        "total_yoy": total_yoy,
        "prior_total_implied": _r(prior_total, 1),
        "items": named + [r for r in rows if r["key"] == OTHERS_KEY],
        "groups": [
            {"group": g, "value": _r(v, 1), "share": _r(v / total * 100)}
            for g, v in sorted(groups.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "concentration": {
            "top1_label": named[0]["label"] if named else None,
            "top1_share": named[0]["share"] if named else None,
            "top3_share": _r(sum(r["value"] for r in named[:3]) / total * 100),
            # Herfindahl index on 0-10,000 scale, treating "all other goods" as one bucket
            # (so it is an upper-bound-style measure of concentration).
            "hhi": round(sum(s * s for s in shares)),
            "semis_share": next((r["share"] for r in named if r["key"] == "semiconductors"), None),
        },
        "coverage_share": _r(listed_value / total * 100),
    }


def composition_payload(dataset: Optional[dict] = None, month: Optional[str] = None) -> dict:
    dataset = dataset if dataset is not None else load_dataset()
    months = sorted(dataset.get("months", {}))
    if not months:
        raise ValueError("Export dataset has no months.")
    selected = month or months[-1]
    if selected not in dataset["months"]:
        raise KeyError(f"Month {selected} not in dataset; available: {', '.join(months)}")

    record = dataset["months"][selected]
    comp = month_composition(record)

    trend = []
    for m in months:
        rec = dataset["months"][m]
        if not (rec.get("total") or {}).get("v"):
            continue
        c = month_composition(rec)
        trend.append({
            "month": m,
            "total": c["total"],
            "total_yoy": c["total_yoy"],
            "shares": {r["key"]: r["share"] for r in c["items"]},
        })

    return {
        "month": selected,
        "months": months,
        "unit": dataset.get("unit"),
        "source": dataset.get("source"),
        "source_url": record.get("source_url"),
        "released": record.get("released"),
        "notes": dataset.get("notes", []),
        "warnings": validate_month(record),
        **comp,
        "trend": trend,
    }
