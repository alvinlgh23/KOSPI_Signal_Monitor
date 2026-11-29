import pytest
from fastapi.testclient import TestClient

import export_tracker as t


def _month(total=100.0, total_yoy=25.0, items=None):
    return {"total": {"v": total, "yoy": total_yoy}, "items": items or {}}


def test_shares_and_others_bucket():
    comp = t.month_composition(_month(items={"반도체": {"v": 40, "yoy": 100}, "자동차": {"v": 10, "yoy": 0}}))
    by_key = {r["key"]: r for r in comp["items"]}
    assert by_key["semiconductors"]["share"] == 40.0
    assert by_key["autos"]["share"] == 10.0
    assert by_key["others"]["value"] == 50.0
    assert sum(r["share"] for r in comp["items"]) == pytest.approx(100.0)


def test_implied_prior_share_and_contributions_sum_to_headline():
    # prior: total 80, semis 20, autos 10, others 50
    comp = t.month_composition(_month(items={"반도체": {"v": 40, "yoy": 100}, "자동차": {"v": 10, "yoy": 0}}))
    by_key = {r["key"]: r for r in comp["items"]}
    assert comp["prior_total_implied"] == 80.0
    assert by_key["semiconductors"]["prior_share"] == 25.0
    assert by_key["semiconductors"]["share_change_pp"] == 15.0
    assert by_key["semiconductors"]["contribution_pp"] == 25.0
    assert by_key["others"]["yoy"] == 0.0
    assert sum(r["contribution_pp"] for r in comp["items"]) == pytest.approx(25.0)


def test_missing_yoy_leaves_prior_fields_empty():
    comp = t.month_composition(_month(items={"반도체": {"v": 40, "yoy": None}}))
    by_key = {r["key"]: r for r in comp["items"]}
    assert by_key["semiconductors"]["prior_share"] is None
    assert by_key["others"]["contribution_pp"] is None


def test_concentration_and_groups():
    comp = t.month_composition(_month(items={"반도체": {"v": 50, "yoy": 0}, "컴퓨터": {"v": 10, "yoy": 0}}))
    c = comp["concentration"]
    assert c["top1_label"] == "Semiconductors"
    assert c["hhi"] == 50 ** 2 + 10 ** 2 + 40 ** 2
    groups = {g["group"]: g["share"] for g in comp["groups"]}
    assert groups["ICT"] == 60.0


def test_validate_flags_items_exceeding_total():
    warnings = t.validate_month(_month(total=10, items={"반도체": {"v": 40, "yoy": 0}}))
    assert any("above total" in w for w in warnings)


def test_bundled_dataset_is_consistent():
    data = t.load_dataset()
    for month, rec in data["months"].items():
        assert set(rec["items"]) <= set(t.ITEM_META), month
        comp = t.month_composition(rec)
        assert 80 <= comp["coverage_share"] <= 100, month
        contribs = [r["contribution_pp"] for r in comp["items"]]
        if None not in contribs and rec["total"].get("yoy") is not None:
            assert sum(contribs) == pytest.approx(rec["total"]["yoy"], abs=0.05), month


def test_payload_latest_and_unknown_month():
    payload = t.composition_payload()
    assert payload["month"] == payload["months"][-1]
    with pytest.raises(KeyError):
        t.composition_payload(month="1999-01")


def test_api_routes():
    import KOSPI_Backend_v2 as backend
    client = TestClient(backend.app)
    res = client.get("/exports/composition")
    assert res.status_code == 200
    assert res.json()["items"][0]["key"] == "semiconductors"
    assert client.get("/exports/composition?month=1999-01").status_code == 404
    assert client.get("/exports-tracker").status_code == 200
    old = client.get("/exports").json()
    kinds = {i["key"]: i["kind"] for i in old["items"]}
    assert kinds["semiconductors"] == "goods" and kinds["k_content"] == "services"
    # annual snapshot must stay annual: semis share should be ~24%, not a monthly value over an annual total
    semis = next(i for i in old["items"] if i["key"] == "semiconductors")
    assert semis["share_of_total_exports"] > 15
