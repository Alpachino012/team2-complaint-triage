"""PII masking, config overrides, the test-split guard and the report helpers."""
import pytest

from src.app.pii import mask
from src.utils import ROOT, apply_overrides


def test_pii_mask():
    t, c = mask("Mail me at jane.doe@example.com or call (555) 123-4567; card 4111 1111 1111 1111, SSN 123-45-6789.")
    assert "@" not in t and "4111" not in t and "123-45-6789" not in t and "555" not in t
    assert c == {"EMAIL": 1, "SSN": 1, "PHONE": 1, "NUMBER": 1}
    assert mask("I paid $1,200 on 03/04/2017 to XXXX XXXX")[1] == {}


def test_overrides_parse_numbers_and_nesting():
    cfg = apply_overrides({"optim": {"lr": 1}}, ["optim.lr=1e-3", "model.name=bert-base-uncased", "x.y.z=true"])
    assert cfg["optim"]["lr"] == pytest.approx(1e-3) and cfg["model"]["name"] == "bert-base-uncased"
    assert cfg["x"]["y"]["z"] is True


@pytest.mark.skipif(not (ROOT / "data/processed/main.parquet").exists(), reason="needs the processed data")
def test_test_split_needs_final():
    from src.data.splits import load_set
    with pytest.raises(PermissionError):
        load_set("test")
    with pytest.raises(PermissionError):
        load_set("ood_test")
    smoke = load_set("test", smoke=True, smoke_rows=8)
    assert set(smoke["month"]) <= {"2017-08", "2017-09", "2017-10", "2017-11"}


def test_report_tables_render_with_missing_results():
    from src.report import build as B
    R = {"data": {"n_raw": 10, "n_with_narrative": 5, "n_without_narrative": 5, "dedup_rows_dropped": 1,
                  "dedup_rows_before": 10, "sizes": {"train": 3}, "n_classes": {"product": 2, "issue": 3, "subissue": 3},
                  "n_pairs": 3, "n_triples": 4, "splits": {"train_end": "a", "val_end": "b", "test_end": "c"}},
         "headline_risk": 0.03, "config_method": "ucb"}
    for t in (B.t_data(R), B.t_comparison(R, "test"), B.t_calibration(R), B.t_selective(R), B.t_ood(R),
              B.t_drift(R), B.t_al(R), B.t_retraining(R), B.t_ablation(R), B.t_variants(R)):
        assert "\\begin{table" in t.latex() and t.markdown()
    m = B.macros(R)
    assert m["NRaw"] == "10" and m["CovRoute"] is None and m["VarEpIssueF"] is None


def test_variants_table_and_macros():
    from src.report import build as B
    mean = {"product_f1": 0.82, "issue_f1": 0.476, "subissue_f1": 0.291, "routing_acc": 0.583, "routing_aurc": 0.242,
            "routing_cov5": 0.054, "issue_ece": 0.136}
    R = {"variants": {"seeds": [1, 2], "rows": {
        "E4 hierarchical (unchanged)": {"key": "base", "seeds": [1, 2], "mean": dict(mean, issue_f1=0.459)},
        "E4, 5 epochs": {"key": "ep5", "seeds": [1], "mean": mean}}}}
    t = B.t_variants(R)
    assert len(t.rows) == 2 and t.rows[1][2] == "47.6" and "seeds 1 and 2" in t.caption
    assert "E4, 5 epochs: seed 1 only" in t.note and "\\label{tab:variants}" in t.latex()
    R.update(data={"n_raw": 1, "n_with_narrative": 1, "n_without_narrative": 0, "dedup_rows_dropped": 0,
                   "dedup_rows_before": 1, "sizes": {}, "n_classes": {"product": 1, "issue": 1, "subissue": 1},
                   "n_pairs": 1, "n_triples": 1}, headline_risk=0.03)
    m = B.macros(R)
    assert m["VarEpIssueF"] == "47.6" and m["VarBaseIssueF"] == "45.9" and m["VarEpECE"] == "0.136"
    assert m["VarCwRoute"] is None
