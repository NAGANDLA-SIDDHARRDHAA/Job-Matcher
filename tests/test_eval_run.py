"""run_eval on a tiny labelled fixture (tests/fixtures/eval). Expected numbers are computed by hand in
the comments; the labels in the fixture are for tests only. No database, no network."""
import csv
import json
import math
import shutil
from pathlib import Path

import pytest

from eval.run_eval import (check_labels, drift, evaluate, main, overlap_rows, read_label_rows, render)

FIX = Path(__file__).parent / "fixtures" / "eval"
L3 = math.log2(3)

# Fixture labels (query: job -> label)
#   q1 (plain):   1->2, 2->0, 3->1, 4->2, 5->0     pool labels sorted [2, 2, 1, 0, 0]
#   q2 (profile): 10, 11, 12 -> 0                   nothing relevant: excluded
#   q3 (profile): 6->1, 7->0, 8->1                  relevant but no label 2
# Variants (top lists):
#   q1 fulltext [1,2,3] vector [3,4,5] hybrid [3,1,4] hybrid_rerank [1,3,4]
#   q3 fulltext [6,7]   vector [8,7]   hybrid [6,8]   hybrid_rerank [7,6]
IDCG1 = 3 + 3 / L3 + 1 / 2  # q1: 3/log2(2) + 3/log2(3) + 1/log2(4)
IDCG3 = 1 + 1 / L3  # q3: sorted [1, 1, 0] -> 1/log2(2) + 1/log2(3)


@pytest.fixture()
def runs():
    return json.loads((FIX / "runs.json").read_text(encoding="utf-8"))


@pytest.fixture()
def labels(runs):
    lab, problems = check_labels(runs, read_label_rows(FIX / "labels.csv"))
    assert problems == {}
    return lab


@pytest.fixture()
def result(runs, labels):
    return evaluate(runs, labels)


def ndcg(res, q, v):
    return res["per_query"][q]["variants"][v]["ndcg"]


def test_q1_ndcg_by_hand(result):
    # fulltext labels [2,0,1]: 3 + 0 + 1/2 = 3.5
    assert ndcg(result, "q1", "fulltext") == pytest.approx(3.5 / IDCG1)
    # vector [3,4,5] -> labels [1,2,0]: 1/1 + 3/log2(3) = 2.892789
    assert ndcg(result, "q1", "vector") == pytest.approx((1 + 3 / L3) / IDCG1)
    # hybrid [3,1,4] -> [1,2,2]: 1 + 3/log2(3) + 3/2
    assert ndcg(result, "q1", "hybrid") == pytest.approx((1 + 3 / L3 + 1.5) / IDCG1)
    # hybrid_rerank [1,3,4] -> [2,1,2]: 3 + 1/log2(3) + 3/2
    assert ndcg(result, "q1", "hybrid_rerank") == pytest.approx((3 + 1 / L3 + 1.5) / IDCG1)


def test_q3_ndcg_by_hand(result):
    assert ndcg(result, "q3", "fulltext") == pytest.approx(1 / IDCG3)  # labels [1, 0]
    assert ndcg(result, "q3", "vector") == pytest.approx(1 / IDCG3)  # labels [1, 0]
    assert ndcg(result, "q3", "hybrid") == pytest.approx(1.0)  # labels [1, 1] = the ideal
    assert ndcg(result, "q3", "hybrid_rerank") == pytest.approx((1 / L3) / IDCG3)  # labels [0, 1]


def test_mrr_and_recall_by_hand(result):
    q1, q3 = result["per_query"]["q1"]["variants"], result["per_query"]["q3"]["variants"]
    # q1 relevant (label >= 1) in pool: jobs 1, 3, 4 -> 3. Top lists in labels: ft [2,0,1], vec [1,2,0], hy [1,2,2], rr [2,1,2]
    assert [q1[v]["mrr"] for v in ("fulltext", "vector", "hybrid", "hybrid_rerank")] == [1, 1, 1, 1]
    assert [q1[v]["recall"] for v in ("fulltext", "vector", "hybrid", "hybrid_rerank")] == pytest.approx([2 / 3, 2 / 3, 1, 1])
    # strict (label 2): pool has 2 (jobs 1, 4). ft [2,0,1] -> MRR 1, recall 1/2; vec [1,2,0] -> MRR 1/2, recall 1/2
    assert [q1[v]["mrr_strict"] for v in ("fulltext", "vector", "hybrid", "hybrid_rerank")] == [1, 0.5, 0.5, 1]
    assert [q1[v]["recall_strict"] for v in ("fulltext", "vector", "hybrid", "hybrid_rerank")] == [0.5, 0.5, 1, 1]
    # q3: pool relevant = jobs 6 and 8 (2). ft [1,0] -> recall 1/2; hybrid [1,1] -> 1; rerank [0,1] -> MRR 1/2
    assert q3["fulltext"]["recall"] == 0.5 and q3["hybrid"]["recall"] == 1.0
    assert q3["hybrid_rerank"]["mrr"] == 0.5 and q3["hybrid"]["mrr"] == 1.0


def test_excluded_queries(result):
    assert result["excluded"] == ["q2"]  # no relevant item in its pool
    assert result["included"] == ["q1", "q3"]
    assert result["strict_excluded"] == ["q3"]  # relevant, but no label 2
    assert result["means"]["overall"]["n"] == 2 and result["means"]["overall"]["n_strict"] == 1


def test_means_use_only_included_queries(result):
    m = result["means"]
    assert m["overall"]["variants"]["hybrid"]["ndcg"] == pytest.approx(((1 + 3 / L3 + 1.5) / IDCG1 + 1.0) / 2)
    assert m["plain"]["n"] == 1 and m["profile"]["n"] == 1  # q2 (profile) is not counted
    assert m["plain"]["variants"]["fulltext"]["ndcg"] == pytest.approx(3.5 / IDCG1)
    assert m["profile"]["variants"]["fulltext"]["ndcg"] == pytest.approx(1 / IDCG3)
    # strict MRR and recall are over q1 only
    assert m["overall"]["variants"]["vector"]["mrr_strict"] == 0.5
    assert m["profile"]["n_strict"] == 0 and m["profile"]["variants"]["hybrid"]["mrr_strict"] is None


def test_win_tie_loss(result):
    # hybrid vs fulltext: q1 0.8146 > 0.6490 (win), q3 1.0 > 0.6131 (win)
    assert result["wtl"]["hybrid vs fulltext"] == {"win": 2, "tie": 0, "loss": 0}
    assert result["wtl"]["hybrid vs vector"] == {"win": 2, "tie": 0, "loss": 0}
    # rerank vs hybrid: q1 5.13093/5.392789 > 4.392789/5.392789 (win), q3 0.3868 < 1.0 (loss)
    assert result["wtl"]["hybrid_rerank vs hybrid"] == {"win": 1, "tie": 0, "loss": 1}


def test_ties_are_counted(runs, labels):
    runs["queries"]["q1"]["variants"]["fulltext"] = runs["queries"]["q1"]["variants"]["hybrid"]  # identical lists
    res = evaluate(runs, labels)
    assert res["wtl"]["hybrid vs fulltext"]["tie"] == 1  # q1 ties, q3 is still a win
    assert res["wtl"]["hybrid vs fulltext"]["win"] == 1


def test_label_counts(result):
    c = result["label_counts"]
    assert c["overall"] == {0: 6, 1: 3, 2: 2}
    assert c["plain"] == {0: 2, 1: 1, 2: 2}
    assert c["profile"] == {0: 4, 1: 2, 2: 0}


def test_overlap_diagnostic(runs):
    rows = {r["id"]: r for r in overlap_rows(runs)}
    assert rows["q1"] == {"id": "q1", "fulltext": 4, "vector": 4, "shared": 2, "median_ft": 100.0, "median_vec": 200.5}
    assert rows["q2"]["shared"] == 1  # id 11
    assert rows["q3"]["shared"] == 1 and rows["q3"]["median_ft"] is None


# ---------------------------------------------------------------- label checks

def rows_without(skip):
    return [r for r in read_label_rows(FIX / "labels.csv") if (r["query_id"], int(r["job_id"])) not in skip]


def test_missing_rows_blank_and_invalid_labels(runs):
    rows = rows_without({("q1", 2)})  # no row at all
    for r in rows:
        if (r["query_id"], r["job_id"]) == ("q1", "3"):
            r["label"] = "  "  # blank
        if (r["query_id"], r["job_id"]) == ("q3", "7"):
            r["label"] = "3"  # not in {0, 1, 2}
        if (r["query_id"], r["job_id"]) == ("q3", "8"):
            r["label"] = "yes"
    labels, problems = check_labels(runs, rows)
    assert problems == {"q1": {"missing": 2, "invalid": 0}, "q3": {"missing": 0, "invalid": 2}}
    assert ("q1", 2) not in labels and ("q1", 1) in labels


def test_extra_rows_are_reported_not_blocking(runs):
    rows = read_label_rows(FIX / "labels.csv") + [{"query_id": "q1", "job_id": "999", "label": "2"}]
    labels, problems = check_labels(runs, rows)
    assert problems == {"_extra": {"missing": 0, "invalid": 0, "extra": 1}} and ("q1", 999) not in labels


def test_labels_file_with_bom_is_read():
    raw = (FIX / "labels.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # like Excel or Export-Csv -Encoding UTF8
    assert read_label_rows(FIX / "labels.csv")[0]["query_id"] == "q1"


# ---------------------------------------------------------------- command line and report

@pytest.fixture()
def out_dir(tmp_path):
    shutil.copy(FIX / "runs.json", tmp_path / "runs.json")
    shutil.copy(FIX / "labels.csv", tmp_path / "labels.csv")
    return tmp_path


def test_main_writes_results(out_dir, capsys):
    assert main(["--out-dir", str(out_dir)]) == 0
    text = (out_dir / "results.md").read_text(encoding="utf-8")
    expected = ((1 + 3 / L3 + 1.5) / IDCG1 + 1.0) / 2
    assert f"| hybrid | {expected:.3f} |" in text
    for needle in ("weights: hybrid 0.5", "RRF k: 60", "search depth: 50", "query variant: A", "reference date: 2024-04-20",
                   "half-life (days): 7.0", "POOL recall", "Strict relevance", "Per-query NDCG@10",
                   "Win / tie / loss", "Label counts", "Excluded queries", "q2", "Overlap of the depth-50"):
        assert needle in text, needle
    assert "| q2 | profile | excluded |" in text
    assert "Live check" not in text
    assert capsys.readouterr().out.strip().endswith("results.md")


def test_main_refuses_with_missing_labels(out_dir, capsys):
    with open(out_dir / "labels.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows[0]["label"] = ""
    rows[1]["label"] = "x"
    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    assert main(["--out-dir", str(out_dir)]) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "q1: 1 missing, 1 invalid" in err
    assert not (out_dir / "results.md").exists()


def test_main_needs_the_files(tmp_path):
    assert main(["--out-dir", str(tmp_path)]) == 2


def test_render_is_all_computed_text(runs, result):
    text = render(runs, result, drift_lines=[], problems_extra=None)
    assert "No difference from runs.json." in text and "Live check" in text


# ---------------------------------------------------------------- drift

def test_drift_none(runs):
    assert drift(runs, json.loads(json.dumps(runs))) == []


def test_drift_reports_ids_scores_config_and_lists(runs):
    live = json.loads(json.dumps(runs))
    live["queries"]["q1"]["variants"]["hybrid"][0]["id"] = 99
    live["queries"]["q3"]["variants"]["vector"][0]["score"] += 0.5
    live["queries"]["q3"]["fulltext_ids_depth"] = [6]
    live["config"]["w_skills"] = 0.4
    live["config"]["rrf_k"] = 10
    out = drift(runs, live)
    joined = "\n".join(out)
    assert "config w_skills: saved 0.3, now 0.4" in joined and "config rrf_k" in joined
    assert "q1 hybrid: ids differ" in joined and "q3 vector: same ids, scores differ" in joined
    assert "q3: depth-50 id lists differ" in joined
    assert not any(line.startswith("q2") for line in out)
