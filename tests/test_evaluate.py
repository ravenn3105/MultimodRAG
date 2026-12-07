"""evaluate.py end to end with fake APIs, plus metrics, evidence matching and the cache."""

import builtins
import json
import os
import shutil

import pytest

import evaluate
from conftest import FakePDF, index_pdfs, para
from evaluate import Config, JsonCache, Paths
from retrieval import Source

DOCS = [
    FakePDF("annual.pdf", [f"1. REVENUE\n{para('revenue subscription', 12)}",
                           f"2. COSTS\n{para('headcount expenses', 12)}",
                           f"3. OUTLOOK\n{para('forecast guidance', 12)}"]),
    FakePDF("handbook.pdf", [f"1. ONBOARDING\n{para('laptop badge', 12)}",
                             f"2. LEAVE POLICY\n{para('vacation holiday', 12)}"]),
]


@pytest.fixture
def indexed(cohere, gemini):
    index_pdfs(DOCS)
    return Paths.for_dir()


def test_generate_then_run_with_answers(indexed, cohere, gemini):
    paths = indexed
    assert evaluate.main(["generate", "--n", "8", "--gemini-rpm", "1000"]) == 0
    questions = evaluate.load_questions(paths.questions)
    assert len(questions) == 8 and {q["source"] for q in questions} == {"annual.pdf", "handbook.pdf"}
    assert all(q["page"] for q in questions)
    assert len({evaluate.normalize(q["question"]) for q in questions}) == 8, "duplicate questions"
    assert evaluate.main(["generate", "--n", "8"]) == 1, "must not overwrite without --force"

    cohere.calls.clear()
    gemini.calls = 0
    assert evaluate.main(["run", "--answers", "--gemini-rpm", "1000"]) == 0
    assert len(cohere.calls) == 2 * len(questions), "1 query embedding + 1 rerank per question"
    assert 2 * len(questions) <= gemini.calls <= 2 * 4 * len(questions)

    with open(paths.results, encoding="utf-8") as f:
        results = json.load(f)
    summary = {s["config"]: s for s in results["summary"]}
    assert set(summary) == {c.name for c in evaluate.CONFIGS}
    for s in summary.values():
        for key in ("hit@1", "hit@3", "hit@5", "mrr", "correct", "answer_score", "cites_evidence"):
            assert 0 <= s[key] <= 1, (key, s[key])
        assert s["hit@1"] <= s["hit@3"] <= s["hit@5"]
    assert summary["vector + rerank, standard"]["hit@5"] >= 0.75
    with open(paths.report, encoding="utf-8") as f:
        report = f.read()
    assert "## Retrieval" in report and "## Answers" in report and "vector + rerank, hierarchical" in report

    # Re-run: everything comes from the cache
    cohere.calls.clear()
    gemini.calls = 0
    assert evaluate.main(["run", "--answers"]) == 0
    assert not cohere.calls and gemini.calls == 0


def test_quota_stop_then_resume_from_cache(indexed, cohere, gemini):
    assert evaluate.main(["generate", "--n", "6", "--gemini-rpm", "1000"]) == 0
    cohere.calls.clear()
    cohere.quota_after = 5
    assert evaluate.main(["run"]) == 2
    cohere.calls.clear()
    cohere.quota_after = None
    assert evaluate.main(["run"]) == 0
    assert len(cohere.calls) == 2 * 6 - 5, "resumed instead of starting over"


def write_questions(path, questions):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


PAGE_QUESTIONS = [
    {"id": "m1", "question": "What was said about forecast guidance?", "answer": "forecast guidance",
     "evidence_pages": [3], "source": "annual.pdf", "tags": ["text"]},
    {"id": "m2", "question": "What about vacation holiday leave?", "answer": "vacation holiday",
     "evidence_pages": [2], "source": "handbook.pdf", "tags": ["text", "table"]},
    {"id": "m3", "question": "How many unicorns attended?", "answer": "Not answerable",
     "answerable": False, "source": "annual.pdf", "tags": ["unanswerable"]},
]


def test_benchmark_directory_with_pages_unanswerable_and_tags(indexed, cohere, gemini, monkeypatch):
    # A benchmark lives in its own directory, with its own index in <dir>/data
    bench = os.path.join("benchmarks", "demo")
    shutil.copytree("data", os.path.join(bench, "data"))
    shutil.rmtree("data")
    write_questions(os.path.join(bench, "questions.jsonl"), PAGE_QUESTIONS)

    # Without --answers, unanswerable questions are skipped (nothing to score)
    assert evaluate.main(["run", "--dir", bench, "--scope", "document", "--configs", "rerank-standard"]) == 0
    with open(os.path.join(bench, "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    assert {r["question_id"] for r in results["rows"]} == {"m1", "m2"}
    assert [s["config"] for s in results["summary"]] == ["vector + rerank, standard"]
    assert results["summary"][0]["hit@5"] == 1.0
    assert results["meta"]["scope"] == "document"
    for row in results["rows"]:  # document scope: only the question's own file
        source = next(q["source"] for q in PAGE_QUESTIONS if q["id"] == row["question_id"])
        assert all(label.startswith(source) for label in row["sources"])

    assert evaluate.main(["run", "--dir", bench, "--scope", "document", "--answers",
                          "--configs", "rerank-standard,vector-standard"]) == 0
    with open(os.path.join(bench, "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    s = results["summary"][0]
    assert s["questions"] == 2, "retrieval metrics only over answerable questions"
    assert s["unanswerable"] == 1 and s["abstain_correct"] == 1.0
    assert s["false_abstain"] == 0.0 and s["answered_questions"] == 3
    assert results["by_tag"]["unanswerable"]["vector + rerank, standard"]["abstain_correct"] == 1.0
    assert results["by_tag"]["text"]["vector + rerank, standard"]["questions"] == 2
    with open(os.path.join(bench, "report.md"), encoding="utf-8") as f:
        report = f.read()
    assert "# RAG evaluation: demo" in report and "## By question type" in report
    assert "| unanswerable | 1 |" in report and "each question's own document" in report
    assert not os.path.exists("data"), "the benchmark must not create or use the app's index"

    # The text sources' page images let the model see the evidence pages
    assert s["page_image_hit"] == 1.0 and results["meta"]["page_images"] == 3
    assert s["questions_with_image"] == 2 and s["correct_with_image"] is not None
    assert "Evidence page image" in report and "### With and without the evidence page image" in report


def test_page_images_off_as_a_named_run(indexed, cohere, gemini):
    bench = os.path.join("benchmarks", "demo")
    write_questions(os.path.join(bench, "questions.jsonl"), PAGE_QUESTIONS)
    args = ["run", "--dir", bench, "--data-dir", "data", "--scope", "document", "--answers",
            "--configs", "vector-standard"]
    assert evaluate.main(args) == 0
    assert evaluate.main(args + ["--page-images", "0", "--name", "text-pages"]) == 0
    with open(os.path.join(bench, "results.json"), encoding="utf-8") as f:
        default = json.load(f)
    with open(os.path.join(bench, "results-text-pages.json"), encoding="utf-8") as f:
        text_pages = json.load(f)
    assert os.path.exists(os.path.join(bench, "report-text-pages.md"))
    assert text_pages["meta"]["page_images"] == 0
    assert default["summary"][0]["page_image_hit"] == 1.0
    assert text_pages["summary"][0]["page_image_hit"] == 0.0
    assert default["summary"][0]["hit@5"] == text_pages["summary"][0]["hit@5"] == 1.0


def test_unknown_config_is_an_error(indexed):
    with pytest.raises(SystemExit):
        evaluate.main(["run", "--configs", "nope"])


# --------------------------------------------------------------------------- #
# Evidence matching and metrics
# --------------------------------------------------------------------------- #
def test_contains_evidence():
    ce = evaluate.contains_evidence
    assert ce("Revenue rose 12% to $4.2 billion in 2023.", "revenue rose 12% to $4.2 billion")
    assert not ce("Revenue rose 12% to $4.2 billion.", "costs fell 3% in 2023")
    assert ce("... rose to 4.2 billion in fiscal 2023 driven by subscriptions",  # quote split across chunks
              "Revenue rose to 4.2 billion in fiscal 2023 driven by subscriptions and services")
    assert not ce("concatenate", "cat")


def source(content_type="text", start=None, end=None, name="a.pdf", text=""):
    return Source(1, "id", name, content_type, text, None, start, end, "", 0.0, None)


def test_page_evidence_matches_overlapping_passages_and_page_images():
    q = {"id": "x", "question": "?", "answer": "!", "evidence_pages": [4, 7], "source": "a.pdf"}
    has = evaluate.source_has_evidence
    assert has(source(start=3, end=4), q)
    assert has(source(start=5, end=8), q)
    assert not has(source(start=5, end=6), q)
    assert has(source(start=7), q), "end page defaults to the start page"
    assert has(source("image", 4, 4), q) and not has(source("image", 5, 5), q)
    assert not has(source(start=4, end=4, name="b.pdf"), q), "wrong document"
    assert not has(source(start=None), q)


def test_unanswerable_and_page_zero_questions():
    unanswerable = {"id": "u", "question": "?", "answer": "Not answerable", "answerable": False}
    assert not evaluate.has_evidence(unanswerable)
    assert not evaluate.source_has_evidence(source(start=1, end=99), unanswerable)
    bad_pages = {"id": "b", "question": "?", "answer": "!", "evidence_pages": [0]}
    assert not evaluate.has_evidence(bad_pages), "page 0 is a data error, not page 1"


def test_load_questions_validates(tmp_path):
    path = str(tmp_path / "q.jsonl")
    write_questions(path, PAGE_QUESTIONS)
    assert [q["id"] for q in evaluate.load_questions(path)] == ["m1", "m2", "m3"]
    write_questions(path, [{"id": "a", "question": "?", "answer": "!"}])
    with pytest.raises(ValueError, match="evidence"):
        evaluate.load_questions(path)
    write_questions(path, PAGE_QUESTIONS + PAGE_QUESTIONS[:1])
    with pytest.raises(ValueError, match="unique"):
        evaluate.load_questions(path)


def test_metric_arithmetic():
    configs = [Config("x", "standard", False)]
    rows = [{"config": "x", "question_id": str(i), "hit_rank": r, "context_chars": c,
             "grade": g, "cites_evidence": ce, "abstained": False}
            for i, (r, c, g, ce) in enumerate([(1, 100, "correct", True), (3, 200, "partial", False),
                                               (None, 300, "incorrect", False), (2, 400, "correct", True)])]
    m = evaluate.summarize(rows, configs)[0]
    assert (m["hit@1"], m["hit@3"], m["hit@5"]) == (0.25, 0.75, 0.75)
    assert abs(m["mrr"] - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-9 and m["avg_context_chars"] == 250
    assert m["correct"] == 0.5 and m["answer_score"] == 0.625 and m["cites_evidence"] == 0.5
    assert "abstain_correct" not in m, "no unanswerable questions"
    assert "page_image_hit" not in m and "correct_with_image" not in m, "quote evidence, no pages"

    for row, seen in zip(rows, [True, False, False, True]):
        row["image_hit"] = seen
    m = evaluate.summarize(rows, configs)[0]
    assert m["page_image_hit"] == 0.5
    assert (m["questions_with_image"], m["correct_with_image"]) == (2, 1.0)
    assert (m["questions_without_image"], m["correct_without_image"]) == (2, 0.0)


# --------------------------------------------------------------------------- #
# Cache: survives Windows file locks without losing paid API results
# --------------------------------------------------------------------------- #
def on_disk(cache):
    with open(cache.path, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(JsonCache, "SAVE_ATTEMPTS", 3)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)


def test_cache_retries_a_briefly_locked_file(no_sleep, monkeypatch):
    real_replace = os.replace
    fails = {"n": 2}

    def flaky_replace(a, b):
        if fails["n"]:
            fails["n"] -= 1
            raise PermissionError(5, "Access is denied")
        real_replace(a, b)

    monkeypatch.setattr(evaluate.os, "replace", flaky_replace)
    cache = JsonCache("one", "cache")
    assert cache.get_or_compute("k1", lambda: [1.0, 2.0]) == [1.0, 2.0]
    assert on_disk(cache) == {"k1": [1.0, 2.0]} and not cache.unsaved
    assert not os.path.exists(cache.tmp_path)


def test_cache_writes_in_place_when_replace_stays_locked(no_sleep, monkeypatch):
    cache = JsonCache("one", "cache")
    monkeypatch.setattr(evaluate.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "denied")))
    assert cache.get_or_compute("k2", lambda: "v2") == "v2"
    assert on_disk(cache) == {"k2": "v2"} and not cache.unsaved


def test_cache_keeps_results_when_fully_locked_and_merges_them_next_run(no_sleep, monkeypatch):
    cache = JsonCache("one", "cache")
    cache.get_or_compute("k1", lambda: "v1")
    real_open = builtins.open

    def locked_open(path, mode="r", *args, **kwargs):
        if path == cache.path and "w" in mode:
            raise PermissionError(13, "Permission denied")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(evaluate.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "denied")))
    monkeypatch.setattr(builtins, "open", locked_open)
    calls = {"n": 0}

    def paid_call():
        calls["n"] += 1
        return "v3"

    assert cache.get_or_compute("k3", paid_call) == "v3"  # no exception
    assert cache.unsaved and calls["n"] == 1
    assert cache.get_or_compute("k3", paid_call) == "v3" and calls["n"] == 1, "kept in memory"
    monkeypatch.setattr(builtins, "open", real_open)
    assert JsonCache("one", "cache").data == {"k1": "v1", "k3": "v3"}, "leftover .tmp merged on load"


def test_main_flushes_unsaved_caches_even_when_the_run_fails(monkeypatch):
    JsonCache.opened.clear()
    cache = JsonCache("three", "cache")
    cache.data["x"] = 1
    cache.unsaved = True
    monkeypatch.setattr(evaluate, "_main", lambda argv: (_ for _ in ()).throw(RuntimeError("run failed")))
    with pytest.raises(RuntimeError):
        evaluate.main([])
    assert on_disk(cache) == {"x": 1} and not JsonCache.opened


def test_corrupt_cache_file_is_ignored():
    os.makedirs("cache")
    with open(os.path.join("cache", "bad.json"), "w") as f:
        f.write("{not json")
    assert JsonCache("bad", "cache").data == {}
