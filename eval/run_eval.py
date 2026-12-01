"""Compute the metrics from eval/runs.json and eval/labels.csv and write eval/results.md.

    python -m eval.run_eval [--live] [--out-dir eval]

Needs no database unless --live is given. Refuses to run while any pool item has no label in {0, 1, 2}.
--live recomputes the runs from the database and reports any difference from runs.json (index or
configuration drift). Every number in results.md is computed here from your labels.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from eval.metrics import K, mrr_at_k, ndcg_at_k, recall_at_k
from eval.runs import VARIANTS, pool_ids

VALID = {"0": 0, "1": 1, "2": 2}
TIE = 1e-9
SCORE_TOL = 1e-6


# ---------------------------------------------------------------- reading and checking labels

def read_label_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_labels(runs: dict, rows: list):
    """Returns (labels, problems). labels = {(query_id, job_id): 0|1|2} for pool items with a valid
    label. problems = {query_id: {"missing": n, "invalid": n}} for pool items without one, where
    "missing" means no row or a blank label and "invalid" means a value other than 0, 1, 2.
    Rows for items that are not in the pool are returned under problems["_extra"]."""
    found = {}
    for r in rows:
        try:
            key = (r["query_id"].strip(), int(str(r["job_id"]).strip()))
        except (KeyError, ValueError, AttributeError):
            continue
        found[key] = (r.get("label") or "").strip()
    labels, problems = {}, {}
    pooled = set()
    for qid, run in runs["queries"].items():
        for job_id in pool_ids(run):
            pooled.add((qid, job_id))
            raw = found.get((qid, job_id))
            if raw in VALID:
                labels[(qid, job_id)] = VALID[raw]
            elif raw is None or raw == "":
                problems.setdefault(qid, {"missing": 0, "invalid": 0})["missing"] += 1
            else:
                problems.setdefault(qid, {"missing": 0, "invalid": 0})["invalid"] += 1
    extra = [k for k in found if k not in pooled]
    if extra:
        problems["_extra"] = {"missing": 0, "invalid": 0, "extra": len(extra)}
    return labels, problems


def blocking_problems(problems: dict) -> dict:
    return {q: p for q, p in problems.items() if q != "_extra"}


# ---------------------------------------------------------------- metrics

def evaluate(runs: dict, labels: dict) -> dict:
    """Per query and variant metrics, then the means. labels: {(query_id, job_id): 0|1|2}."""
    per_query = {}
    for qid, run in runs["queries"].items():
        pool_lab = [labels[(qid, j)] for j in pool_ids(run)]
        entry = {"kind": run["kind"], "pool_labels": pool_lab,
                 "relevant": sum(1 for x in pool_lab if x >= 1), "strict_relevant": sum(1 for x in pool_lab if x == 2),
                 "variants": {}}
        for v in VARIANTS:
            ranked = [labels[(qid, item["id"])] for item in run["variants"][v]]
            entry["variants"][v] = {
                "ndcg": ndcg_at_k(ranked, pool_lab, K),
                "mrr": mrr_at_k(ranked, K, 1), "recall": recall_at_k(ranked, pool_lab, K, 1),
                "mrr_strict": mrr_at_k(ranked, K, 2), "recall_strict": recall_at_k(ranked, pool_lab, K, 2),
            }
        per_query[qid] = entry
    included = [q for q, e in per_query.items() if e["relevant"] > 0]
    excluded = [q for q, e in per_query.items() if e["relevant"] == 0]
    strict_included = [q for q in included if per_query[q]["strict_relevant"] > 0]
    strict_excluded = [q for q in included if per_query[q]["strict_relevant"] == 0]

    def mean(qids, v, metric):
        values = [per_query[q]["variants"][v][metric] for q in qids]
        return statistics.fmean(values) if values else None

    scopes = {"overall": None, "plain": "plain", "profile": "profile"}
    means = {}
    for scope, kind in scopes.items():
        qs = [q for q in included if kind is None or per_query[q]["kind"] == kind]
        sq = [q for q in strict_included if kind is None or per_query[q]["kind"] == kind]
        means[scope] = {"n": len(qs), "n_strict": len(sq), "variants": {
            v: {"ndcg": mean(qs, v, "ndcg"), "mrr": mean(qs, v, "mrr"), "recall": mean(qs, v, "recall"),
                "mrr_strict": mean(sq, v, "mrr_strict"), "recall_strict": mean(sq, v, "recall_strict")}
            for v in VARIANTS}}

    def wtl(a, b):
        win = tie = loss = 0
        for q in included:
            d = per_query[q]["variants"][a]["ndcg"] - per_query[q]["variants"][b]["ndcg"]
            if abs(d) < TIE:
                tie += 1
            elif d > 0:
                win += 1
            else:
                loss += 1
        return {"win": win, "tie": tie, "loss": loss}

    counts = {"overall": {0: 0, 1: 0, 2: 0}, "plain": {0: 0, 1: 0, 2: 0}, "profile": {0: 0, 1: 0, 2: 0}}
    for q, e in per_query.items():
        for lab in e["pool_labels"]:
            counts["overall"][lab] += 1
            counts[e["kind"]][lab] += 1
    return {"per_query": per_query, "included": included, "excluded": excluded,
            "strict_excluded": strict_excluded, "means": means,
            "wtl": {"hybrid vs fulltext": wtl("hybrid", "fulltext"), "hybrid vs vector": wtl("hybrid", "vector"),
                    "hybrid_rerank vs hybrid": wtl("hybrid_rerank", "hybrid")},
            "label_counts": counts}


def overlap_rows(runs: dict) -> list:
    """Per query: sizes of the depth lists, ids in both, and median description length of each list."""
    rows = []
    for qid, run in runs["queries"].items():
        ft, vec = run["fulltext_ids_depth"], run["vector_ids_depth"]
        med = run["median_description_chars"]
        rows.append({"id": qid, "fulltext": len(ft), "vector": len(vec), "shared": len(set(ft) & set(vec)),
                     "median_ft": med["fulltext"], "median_vec": med["vector"]})
    return rows


# ---------------------------------------------------------------- live drift

def drift(saved: dict, live: dict) -> list:
    """Differences between runs.json and a fresh run: config values, and ordered ids or scores per
    query and variant. An empty list means no drift."""
    out = []
    for k in sorted(set(saved["config"]) | set(live["config"])):
        if saved["config"].get(k) != live["config"].get(k):
            out.append(f"config {k}: saved {saved['config'].get(k)!r}, now {live['config'].get(k)!r}")
    for qid in saved["queries"]:
        if qid not in live["queries"]:
            out.append(f"{qid}: missing from the live run")
            continue
        s, n = saved["queries"][qid], live["queries"][qid]
        for v in VARIANTS:
            sid, nid = [i["id"] for i in s["variants"][v]], [i["id"] for i in n["variants"][v]]
            if sid != nid:
                out.append(f"{qid} {v}: ids differ (saved {len(sid)}, now {len(nid)}; "
                           f"{len(set(sid) & set(nid))} in common)")
            elif any(abs(a["score"] - b["score"]) > SCORE_TOL for a, b in zip(s["variants"][v], n["variants"][v])):
                out.append(f"{qid} {v}: same ids, scores differ by more than {SCORE_TOL}")
        if s["fulltext_ids_depth"] != n["fulltext_ids_depth"] or s["vector_ids_depth"] != n["vector_ids_depth"]:
            out.append(f"{qid}: depth-50 id lists differ")
    for qid in live["queries"]:
        if qid not in saved["queries"]:
            out.append(f"{qid}: only in the live run")
    return out


# ---------------------------------------------------------------- markdown

def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def _n(x):
    return "n/a" if x is None else f"{x:g}"


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def _metrics_table(means_scope, strict=False):
    if strict:
        headers = ["variant", "NDCG@10", "MRR@10 (label=2)", "Recall@10 (label=2)"]
        rows = [[v, _f(means_scope["variants"][v]["ndcg"]), _f(means_scope["variants"][v]["mrr_strict"]),
                 _f(means_scope["variants"][v]["recall_strict"])] for v in VARIANTS]
    else:
        headers = ["variant", "NDCG@10", "MRR@10", "Recall@10"]
        rows = [[v, _f(means_scope["variants"][v]["ndcg"]), _f(means_scope["variants"][v]["mrr"]),
                 _f(means_scope["variants"][v]["recall"])] for v in VARIANTS]
    return _table(headers, rows)


def render(runs: dict, result: dict, drift_lines=None, problems_extra=None) -> str:
    cfg = runs["config"]
    m, pq = result["means"], result["per_query"]
    L = ["# Evaluation results", "",
         "Generated by `python -m eval.run_eval` from eval/runs.json and eval/labels.csv. Every number below was",
         "computed from the maintainer's labels in that run.", "", "## Frozen configuration used (from runs.json)", ""]
    L += [f"- weights: hybrid {cfg['w_hybrid']}, skills {cfg['w_skills']}, recency {cfg['w_recency']}, "
          f"location {cfg['w_location']}",
          f"- recency half-life (days): {cfg['recency_half_life_days']}; reference date: {cfg['reference_date']}",
          f"- RRF k: {cfg['rrf_k']}; search depth: {cfg['search_depth']}; query variant: {cfg['match_query_variant']}",
          f"- embedding model: {cfg['embedding_model']}; pool shuffle seed: {runs.get('seed', 'n/a')}", ""]
    L += ["## How to read this", "",
          "- Relevance means label >= 1 (label = 2 in the strict tables). Labels cover role and skills fit only.",
          f"- NDCG@10: gain 2^label - 1, discount log2(i + 1), ideal DCG from ALL labelled items of the query (the pool).",
          "- Recall@10 is POOL recall: relevant items in the top 10 divided by relevant items in the whole pool of that "
          "query. It is NOT recall over the index.",
          f"- Means use {m['overall']['n']} queries ({m['plain']['n']} plain, {m['profile']['n']} profile). "
          "A query with no relevant item in its pool is excluded from every mean.",
          "- Limitations: pooled labels from one labeller can favour the systems that built the pool; 20 queries is "
          "too few for significance claims, and none are made.", ""]
    L += ["## Overall (4 variants)", ""] + _metrics_table(m["overall"]) + [""]
    L += ["## Plain entries", ""] + _metrics_table(m["plain"]) + [""]
    L += ["## Profile entries", ""] + _metrics_table(m["profile"]) + [""]
    L += ["## Strict relevance (label = 2)", "",
          f"NDCG@10 is unchanged (same as the overall table). MRR and Recall use {m['overall']['n_strict']} queries "
          "that have at least one label = 2 in the pool.", ""]
    L += _metrics_table(m["overall"], strict=True) + [""]
    L += ["### Strict, plain entries", ""] + _metrics_table(m["plain"], strict=True) + [""]
    L += ["### Strict, profile entries", ""] + _metrics_table(m["profile"], strict=True) + [""]
    L += ["## Per-query NDCG@10", ""]
    rows = []
    for q, e in pq.items():
        if e["relevant"] == 0:
            rows.append([q, e["kind"], "excluded", "", "", ""])
        else:
            rows.append([q, e["kind"]] + [_f(e["variants"][v]["ndcg"]) for v in VARIANTS])
    L += _table(["query", "kind"] + list(VARIANTS), rows) + [""]
    L += ["## Win / tie / loss on per-query NDCG@10", "",
          f"Ties are differences smaller than {TIE}. Counted over {len(result['included'])} included queries.", ""]
    L += _table(["comparison", "win", "tie", "loss"],
                [[k, w["win"], w["tie"], w["loss"]] for k, w in result["wtl"].items()]) + [""]
    L += ["## Label counts (pool items)", ""]
    L += _table(["scope", "label 0", "label 1", "label 2", "total"],
                [[s, c[0], c[1], c[2], c[0] + c[1] + c[2]] for s, c in result["label_counts"].items()]) + [""]
    L += ["## Excluded queries", "",
          "No relevant item in the pool (excluded from every mean): " + (", ".join(result["excluded"]) or "none"),
          "No label = 2 in the pool (excluded from the strict MRR and Recall means only): "
          + (", ".join(result["strict_excluded"]) or "none"), ""]
    L += ["## Overlap of the depth-50 fulltext and vector lists (diagnostic, report only)", "",
          "Candidates in hybrid = fulltext + vector - shared. Median description length is in characters.", ""]
    L += _table(["query", "fulltext ids", "vector ids", "shared", "median chars (fulltext list)",
                 "median chars (vector list)"],
                [[r["id"], r["fulltext"], r["vector"], r["shared"], _n(r["median_ft"]), _n(r["median_vec"])]
                 for r in overlap_rows(runs)]) + [""]
    if drift_lines is not None:
        L += ["## Live check against the database (--live)", ""]
        L += ["No difference from runs.json."] if not drift_lines else [f"- {x}" for x in drift_lines]
        L += [""]
    if problems_extra:
        L += [f"Note: labels.csv has {problems_extra} row(s) for items that are not in the pool; they were ignored.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="eval")
    ap.add_argument("--queries", default="eval/queries.yaml", help="used by --live")
    ap.add_argument("--live", action="store_true", help="recompute runs from the database and report drift")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    runs_path, labels_path = out / "runs.json", out / "labels.csv"
    for p in (runs_path, labels_path):
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr)
            return 2
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    labels, problems = check_labels(runs, read_label_rows(labels_path))
    blocking = blocking_problems(problems)
    if blocking:
        print("REFUSED: some pool items have no valid label (0, 1 or 2). Missing or invalid per query:", file=sys.stderr)
        for q, p in blocking.items():
            print(f"  {q}: {p['missing']} missing, {p['invalid']} invalid", file=sys.stderr)
        return 2
    result = evaluate(runs, labels)
    drift_lines = None
    if args.live:
        from app.config import load_settings
        from app.db import create_pool
        from app.embeddings import load_model
        from eval.build_pool import load_queries
        from eval.runs import compute_runs

        settings = load_settings()
        pool = create_pool(settings)
        try:
            live = compute_runs(pool, load_model(settings.embedding_model), settings, load_queries(args.queries))
        finally:
            pool.close()
        drift_lines = drift(runs, live)
    text = render(runs, result, drift_lines, problems.get("_extra", {}).get("extra"))
    print(text)
    (out / "results.md").write_text(text, encoding="utf-8")
    print(f"\nWrote {out / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
