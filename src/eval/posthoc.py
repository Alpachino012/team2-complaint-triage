"""Post-hoc fixes on saved prediction bundles (no retraining): prior correction and TF-IDF fusion.

Both act on the joint distribution over the valid (product, issue, sub-issue) triples, so every
decision stays a valid path through the hierarchy.

  prior correction   score(t) = log q(t) - tau_p log pi(p) - tau_i log pi(i | p) - tau_s log pi(s | p, i)
                     pi = training frequencies (label_maps["hierarchy"]). Lifts rare classes, which
                     macro-F1 weighs as much as frequent ones (logit adjustment, Menon et al., 2021).
                     tau = 0 leaves the model unchanged.
  fusion             log q(t) = (1 - w) log p_deberta(t) + w log p_tfidf(t), renormalised.
                     p_tfidf = E1 decoded under the hierarchy (the "E1 + hier. decoding" row).

The DeBERTa side is one run or the mean of several seeds (the E5 ensemble, as src.uncertainty.systems
builds it). w and tau are chosen on validation by grid search: the highest mean macro-F1 over the three
tasks among the settings whose routing accuracy is at most --max-routing-drop below the unchanged
system. A 2-fold split of validation (choose on one half, score on the other) estimates how much of the
gain survives on rows that were not used to choose it.

The prior correction only chooses the labels. Routing confidence and calibration come from the
temperature-scaled distribution (fusion included, prior correction not), so an automation threshold
keeps its meaning: the probability that the chosen routing is correct.

    python -m src.eval.posthoc                                    # E5 ensemble of configs/pipeline.yaml
    python -m src.eval.posthoc --runs e4_deberta_hier_s42         # one model
    python -m src.eval.posthoc --runs e4_deberta_hier_cw_s1 e4_deberta_hier_cw_s2   # any other runs
    python -m src.eval.posthoc --final                            # the validation choice on TEST, once

Writes runs/posthoc_<system>/ (params.json, metrics_<split>_<variant>.json) and one leaderboard row
per variant: <name>+base, +prior, +fusion, +fusion+prior. CPU only, a few minutes.
"""
from __future__ import annotations

import argparse
import itertools
import re

import numpy as np
import pandas as pd

from ..data.splits import align, labels_table, log_test_access, processed_dir
from ..tracking import Run
from ..uncertainty import calibration as C
from ..uncertainty import systems as Y
from ..utils import get_logger, load_config, load_json, resolve, save_json
from . import metrics as M
from .evaluate import bundle_probs, decisions, evaluate, headline, load_bundle
from .hierarchy import TASKS, Hierarchy, constrained_marginals

log = get_logger("posthoc")

W_GRID = tuple(np.round(np.arange(0.0, 1.0001, 0.1), 2))      # weight of TF-IDF in the fusion
TAU_GRID = tuple(itertools.product((0.0, 0.25, 0.5, 0.75, 1.0), repeat=3))   # (tau_p, tau_i, tau_s)
NO_TAU = (0.0, 0.0, 0.0)
VARIANTS = {"base": (False, False), "prior": (False, True), "fusion": (True, False), "fusion+prior": (True, True)}


# ---- distributions over the valid triples -------------------------------------------------------

class Decoder:
    """Per-task marginals and the routing pair joint implied by a joint over Hierarchy.triples."""

    def __init__(self, h: Hierarchy):
        self.h = h
        cols = {t: (h.triples[:, j], h.n[t]) for j, t in enumerate(TASKS)}
        cols["pair"] = (h.triple_pair, len(h.pairs))
        self.onehot = {k: np.eye(size, dtype=np.float32)[c] for k, (c, size) in cols.items()}

    def marginals(self, joint: np.ndarray) -> dict[str, np.ndarray]:
        joint = joint.astype(np.float32)
        return {"triple": joint, **{k: joint @ m for k, m in self.onehot.items()}}


def log_priors(label_maps: dict, h: Hierarchy) -> np.ndarray:
    """(3, n_triples): log pi(p), log pi(i | p), log pi(s | p, i) of each valid triple, from train counts."""
    idx = {t: {name: i for i, name in enumerate(label_maps[t])} for t in TASKS}
    pos = {tuple(t): k for k, t in enumerate(h.triples.tolist())}
    n = np.zeros(len(h.triples))
    for p, i, s, count in label_maps["hierarchy"]["product_issue_subissue"]:
        n[pos[(idx["product"][p], idx["issue"][i], idx["subissue"][s])]] += count
    n_pair = np.bincount(h.triple_pair, weights=n, minlength=len(h.pairs))
    n_prod = np.bincount(h.pairs[:, 0], weights=n_pair, minlength=h.n["product"])
    tp, tq = h.triples[:, 0], h.triple_pair
    return np.log(np.stack([n_prod[tp] / n.sum(), n_pair[tq] / n_prod[tp], n / n_pair[tq]])).astype(np.float32)


def _log(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P.astype(np.float64), 1e-30, 1.0)).astype(np.float32)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def pool(Zd: np.ndarray, Zt: np.ndarray | None, w: float) -> np.ndarray:
    """Log-linear pooling of two log-joints (unnormalised; every consumer renormalises)."""
    return Zd if Zt is None or w == 0 else (1.0 - w) * Zd + w * Zt


def adjusted(z: np.ndarray, tau, lp: np.ndarray) -> np.ndarray:
    return z if not any(tau) else z - np.asarray(tau, dtype=np.float32) @ lp


# ---- loading ---------------------------------------------------------------------------------------

def deberta_log_joint(runs: list[str], split: str, h: Hierarchy) -> tuple[np.ndarray, np.ndarray]:
    paths = [resolve("runs") / r / f"preds_{split}.npz" for r in runs]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing prediction bundles: {missing}")
    bundles = [load_bundle(p) for p in paths]
    probs = Y.ensemble(bundles, h)[0] if len(bundles) > 1 else Y.with_joint(bundle_probs(bundles[0]), h)
    return bundles[0]["complaint_id"], _log(probs["triple"])


def tfidf_log_joint(run_dir, split: str, ids: np.ndarray, h: Hierarchy, hint: str = "") -> np.ndarray:
    path = resolve(run_dir) / f"preds_{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}{hint}")
    b = load_bundle(path)
    pos = pd.Index(b["complaint_id"]).get_indexer(ids)
    if (pos < 0).any():
        raise SystemExit(f"{(pos < 0).sum()} DeBERTa rows are missing from {path}")
    return _log(constrained_marginals({t: b[f"probs_{t}"][pos] for t in TASKS}, h)["triple"])


def default_name(runs: list[str]) -> str:
    if len(runs) == 1:
        return f"posthoc_{runs[0]}"
    stems = {re.sub(r"_s\d+(_smoke)?$", "", r) for r in runs}
    if len(stems) > 1:
        raise SystemExit(f"runs come from different recipes {sorted(stems)}: pass --name")
    return f"posthoc_{stems.pop()}_ens{len(runs)}"


# ---- choosing w and tau --------------------------------------------------------------------------

def macro_f1(y: np.ndarray, pred: np.ndarray, n: int) -> float:
    """Same as metrics.classification: mean F1 over the classes present in y."""
    tp = np.bincount(y[pred == y], minlength=n)
    sup, npred = np.bincount(y, minlength=n), np.bincount(pred, minlength=n)
    f1 = np.divide(2.0 * tp, sup + npred, out=np.zeros(n), where=(sup + npred) > 0)
    return float(f1[sup > 0].mean())


def label_scores(z: np.ndarray, y: dict, dec: Decoder) -> tuple[float, float]:
    """(mean macro-F1 over the three tasks, routing accuracy) of the labels a log-joint chooses,
    decoded as src.eval.evaluate does: per-task marginal argmax, routing = most probable valid pair."""
    q, h = dec.marginals(_softmax(z)), dec.h
    f1 = np.mean([macro_f1(y[t], q[t].argmax(1), h.n[t]) for t in TASKS])
    k = q["pair"].argmax(1)
    return float(f1), float(((h.pairs[k, 0] == y["product"]) & (h.pairs[k, 1] == y["issue"])).mean())


def search(Zd, Zt, y: dict, lp, dec: Decoder, fusion: bool, prior: bool, max_drop: float) -> dict:
    """Grid search on these rows. The unchanged system is a candidate, so the result is never worse here."""
    base_f1, base_route = label_scores(Zd, y, dec)
    best = {"w": 0.0, "tau": NO_TAU, "mean_macro_f1": base_f1, "routing_acc": base_route}
    for w in (W_GRID if fusion and Zt is not None else (0.0,)):
        z = pool(Zd, Zt, w)
        for tau in (TAU_GRID if prior else (NO_TAU,)):
            f1, route = label_scores(adjusted(z, tau, lp), y, dec)
            if route >= base_route - max_drop and f1 > best["mean_macro_f1"] + 1e-9:
                best = {"w": float(w), "tau": tuple(float(x) for x in tau), "mean_macro_f1": f1, "routing_acc": route}
    return best


def two_fold_gain(Zd, Zt, y: dict, lp, dec: Decoder, fusion: bool, prior: bool, max_drop: float,
                  seed: int = 0) -> float:
    """Mean macro-F1 gain over the unchanged system on the half of validation NOT used for the choice."""
    halves = np.array_split(np.random.default_rng(seed).permutation(len(Zd)), 2)
    gains = []
    for fit_rows, score_rows in ((halves[0], halves[1]), (halves[1], halves[0])):
        part = lambda r: (Zd[r], None if Zt is None else Zt[r], {t: v[r] for t, v in y.items()})  # noqa: E731
        b = search(*part(fit_rows), lp, dec, fusion, prior, max_drop)
        Zd_s, Zt_s, y_s = part(score_rows)
        gains.append(label_scores(adjusted(pool(Zd_s, Zt_s, b["w"]), b["tau"], lp), y_s, dec)[0]
                     - label_scores(Zd_s, y_s, dec)[0])
    return float(np.mean(gains))


# ---- the reported system ---------------------------------------------------------------------------

def build(Zd, Zt, w: float, tau, lp, dec: Decoder) -> tuple[dict, dict]:
    """(distribution before temperature scaling, distribution whose argmaxes are the labels)."""
    z = pool(Zd, Zt, w)
    dist = dec.marginals(_softmax(z))
    return dist, (dist if not any(tau) else dec.marginals(_softmax(adjusted(z, tau, lp))))


def report(df: pd.DataFrame, dist: dict, labels: dict, temps: dict, label_maps: dict, h: Hierarchy) -> dict:
    """evaluate() on the chosen labels; confidence, calibration and selective metrics from the
    temperature-scaled distribution, taken at the label actually chosen."""
    cal = C.apply(dist, temps)
    res = evaluate(df, labels, label_maps, by_month=False, by_group=False, curves=False)
    y, rows = C.targets(df, h), np.arange(len(df))
    for t in TASKS:
        pred = labels[t].argmax(1)
        conf, correct = cal[t][rows, pred], pred == y[t]
        res[t].update(M.calibration(y[t], cal[t]))
        res[t]["ece"] = M.ece_conf(conf, correct)
        res[t]["selective"] = M.selective(conf, correct)
    d = decisions(labels, h)
    conf = cal["pair"][rows, h.pair_lookup[d["product"], d["issue"]]]
    res["routing"]["selective"] = M.selective(conf, (d["product"] == y["product"]) & (d["issue"] == y["issue"]))
    return res


def mean_f1(res: dict) -> float:
    return float(np.mean([res[t]["macro_f1"] for t in TASKS]))


def _table(rows: list[dict]) -> str:
    cols = ["variant", "w", "tau", "mean_F1", "prod_F1", "issue_F1", "sub_F1", "route_acc", "AURC", "cov@5%",
            "2fold_gain"]
    out = [" | ".join(cols)]
    for r in rows:
        out.append(" | ".join(str(r.get(c, "")) for c in cols))
    return "\n".join(out)


def _row(v: str, p: dict, res: dict) -> dict:
    sel = res["routing"]["selective"]
    return {"variant": v, "w": p["w"], "tau": tuple(p["tau"]), "mean_F1": round(100 * mean_f1(res), 1),
            **{f"{k}_F1": round(100 * res[t]["macro_f1"], 1) for k, t in zip(("prod", "issue", "sub"), TASKS)},
            "route_acc": round(100 * res["routing"]["accuracy_product_and_issue"], 1),
            "AURC": round(sel["aurc"], 3), "cov@5%": round(100 * sel["coverage_at_risk"]["0.05"], 1),
            "2fold_gain": "" if p.get("two_fold_gain") is None else round(100 * p["two_fold_gain"], 1)}


# ---- main ------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pipeline", default="configs/pipeline.yaml")
    ap.add_argument("--runs", nargs="+", help="DeBERTa runs (default: the E5 ensemble of --pipeline)")
    ap.add_argument("--tfidf", default=None, help="TF-IDF run directory, or 'none' (default: E1 of --pipeline)")
    ap.add_argument("--name", help="output run name (default: posthoc_<system>)")
    ap.add_argument("--max-routing-drop", type=float, default=0.01,
                    help="largest routing-accuracy loss a chosen setting may cost (default 0.01 = 1 point)")
    ap.add_argument("--final", action="store_true",
                    help="apply the settings chosen on validation to TEST (once; logged in runs/test_access.log)")
    a = ap.parse_args()

    P = load_config(a.pipeline)
    if a.runs:
        runs = a.runs
    else:
        main_cfg = load_config(P["main_config"])
        runs = [f"{main_cfg['run_name']}_s{s}" for s in P["ensemble_seeds"]]
    tfidf = None if (a.tfidf or "").lower() == "none" else (a.tfidf or load_config(P["e1_config"])["run_dir"])
    name = a.name or default_name(runs)
    run_dir = resolve("runs") / name

    label_maps = load_json(processed_dir(P["data_config"]) / "label_maps.json")
    h = Hierarchy(label_maps)
    dec, lp = Decoder(h), log_priors(label_maps, h)
    table = labels_table(P["data_config"])

    if a.final:
        params_path = run_dir / "params.json"
        if not params_path.exists():
            raise SystemExit(f"{params_path} not found: run without --final first (on validation)")
        if list(run_dir.glob("metrics_test_*.json")):
            raise SystemExit(f"{name} was already scored on test (runs/test_access.log). "
                             "Delete its metrics_test_*.json only if a second test read is intended and reported.")
        params = load_json(params_path)
        ids, Zd = deberta_log_joint(params["runs"], "test", h)
        Zt = (tfidf_log_joint(params["tfidf"], "test", ids, h, " (written by python -m src.baselines.tfidf --final)")
              if params["tfidf"] else None)
        df = align(table, ids)
        log_test_access("test", len(df), f"posthoc {name}")
        run, rows = Run.open(run_dir), []
        for v, p in params["variants"].items():
            dist, labels = build(Zd, Zt, p["w"], p["tau"], lp, dec)
            res = report(df, dist, labels, p["temperatures"], label_maps, h)
            run.save_metrics("test", res, headline(res), variant=v)
            rows.append(_row(v, p, res))
        log.info("%s on test (settings chosen on validation):\n%s", name, _table(rows))
        return

    ids, Zd = deberta_log_joint(runs, "val", h)
    Zt = tfidf_log_joint(tfidf, "val", ids, h, " (pass --tfidf none to skip the fusion)") if tfidf else None
    df = align(table, ids)
    y ={t: df[f"{t}_id"].to_numpy() for t in TASKS}
    run = Run(run_dir, name, {"runs": runs, "tfidf": tfidf, "max_routing_drop": a.max_routing_drop,
                              "w_grid": W_GRID, "tau_grid": sorted({x for t in TAU_GRID for x in t})})
    log.info("%s: %d validation rows, members %s, TF-IDF %s", name, len(df), runs, tfidf or "none")

    variants, rows = {}, []
    for v, (fusion, prior) in VARIANTS.items():
        if fusion and Zt is None:
            continue
        p = search(Zd, Zt, y, lp, dec, fusion, prior, a.max_routing_drop)
        p["two_fold_gain"] = (two_fold_gain(Zd, Zt, y, lp, dec, fusion, prior, a.max_routing_drop)
                              if (fusion or prior) else None)
        dist, labels = build(Zd, Zt, p["w"], p["tau"], lp, dec)
        p["temperatures"] = C.fit(dist, df, h)
        res = report(df, dist, labels, p["temperatures"], label_maps, h)
        run.save_metrics("val", res, headline(res), variant=v)
        variants[v] = p
        rows.append(_row(v, p, res))
        log.info("%s: w %.2f tau %s -> mean macro-F1 %.4f", v, p["w"], p["tau"], mean_f1(res))

    save_json({"runs": runs, "tfidf": tfidf, "max_routing_drop": a.max_routing_drop, "variants": variants},
              run_dir / "params.json")
    log.info("%s on validation (%%; 2fold_gain = mean macro-F1 gain on the half not used to choose):\n%s",
             name, _table(rows))


if __name__ == "__main__":
    main()
