"""Unit tests for the teacher pilot. No network and no paid calls: the one end-to-end test replaces
the HTTP layer with a fake.

    uv run --with pytest --with numpy --with pandas --with pillow --with requests --with google-auth \
        pytest teacher_pilot/tests -q
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pilot  # noqa: E402
import full_run  # noqa: E402
import review  # noqa: E402
import tp_data  # noqa: E402
import tp_gemini  # noqa: E402
import tp_score  # noqa: E402

CFG = pilot.load_config(os.path.join(os.path.dirname(HERE), "config.toml"))
PROMPTS = pilot.load_prompts(os.path.join(os.path.dirname(HERE), "prompts_v1.json"))

#: Tag columns of the four split CSVs at the pinned HF revision (read 2026-11-27).
DATASET_TAGS = {
    "CurbRamp": ["missing-tactile-warning", "narrow", "not-enough-landing-space", "not-level-with-street",
                 "parallel-lines", "points-into-traffic", "pooled-water", "steep", "surface-problem", "tactile-warning"],
    "SurfaceProblem": ["brick-cobblestone", "bumpy", "construction", "cracks", "grass", "height-difference",
                       "narrow-sidewalk", "rail-tram-track", "sand-gravel", "uncovered-manhole", "uneven-slanted",
                       "utility-panel", "very-broken"],
    "Obstacle": ["construction", "fire-hydrant", "garage-entrance", "height-difference", "litter-garbage", "narrow",
                 "outdoor-dining-area", "parked-bike", "parked-car", "parked-scooter-motorcycle", "pole", "sign",
                 "stairs", "street-vendor", "trash-recycling-can", "tree", "vegetation", "mailbox", "seating",
                 "uneven-slanted"],
    "Crosswalk": ["brick-cobblestone", "broken-surface", "bumpy", "level-with-sidewalk", "no-pedestrian-priority",
                  "paint-fading", "rail-tram-track", "too-close-to-traffic", "uneven-surface", "very-long-crossing"],
}


# ------------------------------------------------------------------------------------- keys and join

def test_parse_filename():
    assert tp_data.parse_filename("gsv-walla_walla-124-CurbRamp.png") == ("walla-walla", 124, "CurbRamp")
    assert tp_data.parse_filename("gsv-seattle-99-SurfaceProblem.png") == ("seattle", 99, "SurfaceProblem")
    with pytest.raises(ValueError):
        tp_data.parse_filename("seattle-99.png")


def _hf(rows):
    """Tiny HF-style frame: rows of (split, city, label_id, label_type, tag value)."""
    df = pd.DataFrame(rows, columns=["split", "city", "label_id", "label_type", "tag:steep"])
    df["label_uid"] = tp_data.make_label_uid(df["city"], df["label_id"])
    return df


def test_join_keys_on_city_and_label_id():
    # label_id 7 exists in two cities with different panoramas: a join on label_id alone would cross them.
    lab = _hf([("test", "seattle-wa", 7, "CurbRamp", 1), ("test", "chicago-il", 7, "CurbRamp", 0)])
    live = pd.DataFrame({"city": ["seattle-wa", "chicago-il"], "label_id": [7, 7], "pano_id": ["SEA", "CHI"],
                         "label_type": ["CurbRamp", "CurbRamp"], "time_created": ["2023-01-01", "2023-01-02"],
                         "latitude": [47.0, 41.0], "longitude": [-122.0, -87.0]})
    out = tp_data.join_panos(lab, live)
    assert len(out) == 2
    assert dict(zip(out["label_uid"], out["pano_id"])) == {"seattle-wa:7": "SEA", "chicago-il:7": "CHI"}


def test_join_refuses_duplicates_and_type_mismatch():
    lab = _hf([("test", "seattle-wa", 7, "CurbRamp", 1)])
    live = pd.DataFrame({"city": ["seattle-wa"] * 2, "label_id": [7, 7], "pano_id": ["A", "B"],
                         "label_type": ["CurbRamp"] * 2, "time_created": [None] * 2, "latitude": [0, 0], "longitude": [0, 0]})
    with pytest.raises(pd.errors.MergeError):
        tp_data.join_panos(lab, live)
    with pytest.raises(RuntimeError):
        tp_data.join_panos(pd.concat([lab, lab]), live.head(1))
    with pytest.raises(RuntimeError, match="label type differs"):
        tp_data.join_panos(lab, live.head(1).assign(label_type="Obstacle"))


def test_join_keeps_deleted_labels_and_leak_flags():
    lab = _hf([("train", "seattle-wa", 1, "CurbRamp", 0), ("test", "seattle-wa", 2, "CurbRamp", 1),
               ("test", "seattle-wa", 3, "Obstacle", 0), ("test", "seattle-wa", 4, "CurbRamp", 0),
               ("test", "seattle-wa", 5, "CurbRamp", 0)])
    live = pd.DataFrame({"city": ["seattle-wa"] * 4, "label_id": [1, 2, 3, 4], "pano_id": ["P1", "P1", "P1", "P2"],
                         "label_type": ["CurbRamp", "CurbRamp", "Obstacle", "CurbRamp"], "time_created": [None] * 4,
                         "latitude": [0.0] * 4, "longitude": [0.0] * 4})
    out = tp_data.add_leak_flags(tp_data.join_panos(lab, live)).set_index("label_uid")
    assert out.loc["seattle-wa:2", "pano_in_train_same_type"] and not out.loc["seattle-wa:2", "leakfree_test_same_type"]
    # the Obstacle label shares a panorama with a CurbRamp train label: leaked under any-type only
    assert out.loc["seattle-wa:3", "leakfree_test_same_type"] and not out.loc["seattle-wa:3", "leakfree_test_any_type"]
    assert out.loc["seattle-wa:4", "leakfree_test_same_type"] and out.loc["seattle-wa:4", "leakfree_test_any_type"]
    # label 5 has no live row: kept, flagged, never leak-free
    assert out.loc["seattle-wa:5", "pano_unknown"]
    assert not out.loc["seattle-wa:5", "leakfree_test_same_type"] and not out.loc["seattle-wa:5", "leakfree_test_any_type"]


# ----------------------------------------------------------------------------------------- sampling

def test_inclusion_probabilities_take_all_rare_positives():
    y = np.zeros((1000, 2))
    y[:10, 0] = 1            # rare tag: 10 positives
    y[:500, 1] = 1           # common tag
    pi = tp_data.inclusion_probabilities(y, np.full(1000, 0.1), min_pos=40)
    assert np.all(pi[:10] == 1.0)
    assert np.allclose(pi[10:500], 0.1) and np.allclose(pi[500:], 0.1)
    b = tp_data.solve_base(y, np.ones(1000), 200, 40)
    assert abs(tp_data.inclusion_probabilities(y, np.full(1000, b), 40).sum() - 200) < 0.5


def test_sample_is_seeded_and_order_independent():
    rng = np.random.default_rng(0)
    lab = pd.DataFrame({"label_type": "CurbRamp", "city": "seattle-wa", "label_id": np.arange(2000)})
    lab["label_uid"] = tp_data.make_label_uid(lab["city"], lab["label_id"])
    lab["split"], lab["leakfree_test"] = "test", True
    lab["tag:steep"] = (rng.random(2000) < 0.01).astype(int)
    lab["tag:narrow"] = (rng.random(2000) < 0.3).astype(int)
    kw = dict(tags_by_type={"CurbRamp": ["steep", "narrow"]}, pool="leakfree-test", target_n={"CurbRamp": 300},
              min_pos=40, seed=5)
    a = tp_data.draw_sample(lab, **kw)
    b = tp_data.draw_sample(lab.sample(frac=1, random_state=1), **kw)
    assert set(a["label_uid"]) == set(b["label_uid"])
    assert 240 < len(a) < 360
    assert a["tag:steep"].sum() == lab["tag:steep"].sum()          # every rare positive taken
    assert set(a["label_uid"]) != set(tp_data.draw_sample(lab, **{**kw, "seed": 6})["label_uid"])
    # weights undo the oversampling: the weighted prevalence estimates the pool's
    est = (a["weight"] * a["tag:steep"]).sum() / a["weight"].sum()
    assert abs(est - lab["tag:steep"].mean()) < 0.005


def test_centered_crop_pads_at_the_edge():
    from PIL import Image
    img = Image.new("RGB", (1440, 960), (255, 0, 0))
    crop, pad = tp_data.centered_crop(img, 0.5, 0.5, 960)
    assert crop.size == (960, 960) and pad == 0 and crop.getpixel((480, 480)) == (255, 0, 0)
    crop, pad = tp_data.centered_crop(img, 0.0, 0.5, 960, pad_gray=127)
    assert crop.getpixel((10, 480)) == (127, 127, 127) and crop.getpixel((500, 480)) == (255, 0, 0)
    assert abs(pad - 0.5) < 0.01


# ------------------------------------------------------------------------------------------ prompts

def test_prompts_cover_every_dataset_tag_once():
    tp_score.validate_prompts(PROMPTS, DATASET_TAGS)
    bad = json.loads(json.dumps(PROMPTS))
    bad["label_types"]["CurbRamp"]["questions"].pop()
    with pytest.raises(ValueError):
        tp_score.validate_prompts(bad, DATASET_TAGS)


def test_tag_predictions_inverted_map():
    qs = PROMPTS["label_types"]["CurbRamp"]["questions"]
    ans = {q["key"]: "absent" for q in qs}
    pred = tp_score.tag_predictions(ans, qs)
    assert pred["missing-tactile-warning"] == "present" and pred["tactile-warning"] == "absent"
    ans["tactile_domes"] = "cannot_tell"
    pred = tp_score.tag_predictions(ans, qs)
    assert pred["missing-tactile-warning"] == "cannot_tell" and pred["tactile-warning"] == "cannot_tell"


def test_request_has_thinking_level_schema_and_no_marker():
    arm = {"name": "neon-low", "model": "gemini-4-neon", "thinking_level": "LOW"}
    cfg = json.loads(json.dumps(CFG))
    cfg["generation"]["response_schema"] = True  # the shipped config turns it off for batch
    body = tp_gemini.build_request(cfg, arm, PROMPTS, "Obstacle", tp_gemini.inline_part(b"\xff\xd8jpeg"))
    gc = body["generationConfig"]
    assert gc["thinkingConfig"] == {"thinkingLevel": "LOW"}
    keys = [q["key"] for q in PROMPTS["label_types"]["Obstacle"]["questions"]]
    assert gc["responseSchema"]["required"] == keys
    assert gc["responseSchema"]["properties"]["pole"]["enum"] == ["present", "absent", "cannot_tell"]
    assert "exact center" in body["contents"][0]["parts"][1]["text"]
    # fingerprint changes with the prompt, the level and the image, and not with the transport
    f = lambda a=arm, p=PROMPTS, s="x": tp_gemini.request_fingerprint(CFG, a, p, "Obstacle", s)  # noqa: E731
    edited = json.loads(json.dumps(PROMPTS))
    edited["system"] += " "
    assert len({f(), f(a={**arm, "thinking_level": "HIGH"}), f(p=edited), f(s="y")}) == 4
    assert tp_gemini.prompt_sha256({**PROMPTS, "status": "frozen"}) == tp_gemini.prompt_sha256(PROMPTS)


# ---------------------------------------------------------------------------------------- responses

def _resp(obj, finish="STOP", usage=None, thought=True):
    parts = ([{"text": "thinking...", "thought": True}] if thought else []) + [{"text": json.dumps(obj)}]
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
            "usageMetadata": usage or {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 900,
                                       "totalTokenCount": 2000}, "modelVersion": "gemini-4-test"}


def test_parse_response():
    keys = ["a", "b"]
    good = {"a": "present", "b": "cannot_tell"}
    assert tp_score.parse_response(_resp(good), keys) == ("ok", good, "")
    assert tp_score.parse_response(_resp(good, finish="MAX_TOKENS"), keys)[0] == "truncated"
    assert tp_score.parse_response(_resp(good, finish="SAFETY"), keys)[0] == "blocked"
    assert tp_score.parse_response({"promptFeedback": {"blockReason": "OTHER"}}, keys)[0] == "blocked"
    assert tp_score.parse_response(_resp({"a": "present"}), keys)[0] == "bad_schema"
    assert tp_score.parse_response(_resp({"a": "present", "b": "maybe"}), keys)[0] == "bad_schema"
    assert tp_score.parse_response(_resp({"a": "present", "b": "absent", "c": "absent"}), keys)[0] == "bad_schema"
    broken = _resp(good)
    broken["candidates"][0]["content"]["parts"][-1]["text"] = '{"a": "pres'
    assert tp_score.parse_response(broken, keys)[0] == "bad_json"


def test_cost_counts_thinking_as_output_and_missing_prices_refuse():
    tokens = tp_score.usage_tokens(_resp({}))
    assert tokens == (1000, 100, 900, 0)
    assert tp_score.cost_usd(tokens, (2.0, 10.0)) == pytest.approx(0.002 + 0.010)
    # tokens that only totalTokenCount reports are billed at the output price
    extra = tp_score.usage_tokens({"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 40}})
    assert extra == (10, 5, 0, 25)
    unpriced = {m: {"input": "TODO", "output": "TODO", "batch_factor": "TODO"} for m in CFG["prices"]}
    assert tp_score.price_of(unpriced, "gemini-4-carbon") is None
    assert tp_score.price_of({"m": {"input": 0, "output": 1}}, "m") is None
    assert tp_score.price_of({"m": {"input": 1, "output": 4, "batch_factor": 0.5}}, "m", "batch") == (0.5, 2.0)
    with pytest.raises(SystemExit, match="refusing paid calls"):
        pilot.require_paid_ok({**CFG, "prices": unpriced, "project": {**CFG["project"], "credit_expires": "2999-01-01"}},
                              CFG["arms"], "online")
    priced = {**CFG, "prices": {a["model"]: {"input": 1, "output": 1} for a in CFG["arms"]}}
    with pytest.raises(SystemExit, match="credit expires"):
        pilot.require_paid_ok({**priced, "project": {**CFG["project"], "credit_expires": "2020-01-01"}}, CFG["arms"], "online")


def test_classify_html_404_is_transient():
    assert tp_gemini.classify(404, "text/html; charset=UTF-8", "<!DOCTYPE html>") == ("transient", "html_404")
    assert tp_gemini.classify(404, "", "\n<html><head>") == ("transient", "html_404")
    assert tp_gemini.classify(404, "application/json", '{"error": {}}') == ("fatal", "http_404")
    assert tp_gemini.classify(429, "application/json", "{}") == ("transient", "http_429")
    assert tp_gemini.classify(400, "application/json", "{}") == ("fatal", "http_400")
    assert tp_gemini.classify(200, "application/json", "{}") == ("ok", "")


def test_ledger_caps_include_reservations():
    led = tp_gemini.Ledger(max_usd=10.0, arm_max_usd=6.0)
    led.add_spent("a", 3.0)
    assert led.reserve("a", 2.0) and not led.reserve("a", 2.0)      # arm cap: 3 + 2 + 2 > 6
    assert led.reserve("b", 4.0) and not led.reserve("b", 2.0)      # run cap: 3 + 2 + 4 + 2 > 10
    led.settle("a", 2.0, 0.5)
    assert led.total() == pytest.approx(3.5 + 4.0)
    assert led.reserve("b", 2.0)


def test_read_jsonl_skips_only_a_torn_last_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a":1}\n{"a":2}\n{"a":')
    assert tp_gemini.read_jsonl(str(p)) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a":1}\n{"a":\n{"a":3}\n')
    with pytest.raises(RuntimeError):
        tp_gemini.read_jsonl(str(p))


# ------------------------------------------------------------------------------------------ scoring

def test_wilson_matches_analyze_thresholds():
    # the reference numbers in the brainstorm report: 35 fired at 1.00 and 84 at 0.96 clear a 0.90 bound
    assert tp_score.wilson_lower_bound(1.0, 35) == pytest.approx(0.9011, abs=1e-4)
    assert tp_score.wilson_lower_bound(1.0, 34) < 0.90
    assert tp_score.wilson_lower_bound(81 / 84, 84) >= 0.899
    assert tp_score.wilson_lower_bound(0.5, 0) == 0.0
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "notebooks"))
    try:
        import analyze_thresholds as at
    except Exception:
        pytest.skip("notebooks/analyze_thresholds.py not importable here")
    for p_hat, n in [(1.0, 35), (0.96, 84), (0.92, 830), (0.5, 3)]:
        assert tp_score.wilson_lower_bound(p_hat, n) == pytest.approx(float(at.wilson_lower_bound(p_hat, n)))


def test_score_tag_weights_undo_oversampling():
    sc = CFG["scoring"]
    # 40 positives taken with certainty (weight 1) and 60 negatives sampled at 1 in 10 (weight 10).
    gold = np.array([1] * 40 + [0] * 60, dtype=float)
    pred = np.array(["present"] * 36 + ["cannot_tell"] * 4 + ["present"] * 3 + ["absent"] * 57, dtype=object)
    w = np.array([1.0] * 40 + [10.0] * 60)
    r = tp_score.score_tag(gold, pred, w, np.arange(100), sc)
    assert r["positives"] == 40 and r["tp"] == 36 and r["fp"] == 3 and r["n_cannot_tell"] == 4
    assert r["add_precision_raw"] == pytest.approx(36 / 39)
    assert r["add_precision"] == pytest.approx(36 / (36 + 30))      # each sampled FP stands for 10
    assert r["recall"] == pytest.approx(36 / 40)
    assert r["base_rate"] == pytest.approx(40 / 640)
    assert r["coverage"] == pytest.approx(636 / 640)
    assert not r["add_clears_bar"] and r["add_boot_lo"] <= r["add_precision"] <= r["add_boot_hi"]
    assert r["remove_precision"] == pytest.approx(1.0) and r["remove_n_fired"] == 57
    # unknown gold and missing responses are left out, not counted as negatives
    gold[0], pred[1] = np.nan, None
    assert tp_score.score_tag(gold, pred, w, np.arange(100), sc)["n"] == 98


def test_score_tag_clears_bar_and_base_rate_gate():
    sc = CFG["scoring"]
    gold = np.array([1] * 60 + [0] * 140, dtype=float)
    pred = np.array(["present"] * 60 + ["absent"] * 140, dtype=object)
    r = tp_score.score_tag(gold, pred, np.ones(200), np.arange(200), sc)
    assert r["add_clears_bar"] and r["add_wilson_lb"] > 0.90
    # 97% base rate: the gate needs a lower bound of base + 0.05 > 1, which nothing can clear
    gold = np.array([1] * 194 + [0] * 6, dtype=float)
    r = tp_score.score_tag(gold, np.array(["present"] * 200, dtype=object), np.ones(200), np.arange(200), sc)
    assert r["add_precision"] == pytest.approx(0.97) and not r["add_clears_bar"]


def test_gold_masks():
    s = pd.DataFrame({"tag:mailbox": [0, 0, 1], "time_created": ["2022-01-01T00:00:00Z", "2025-01-01T00:00:00Z", None],
                      "city": ["seattle-wa", "amsterdam", "seattle-wa"]})
    g, status = tp_score.gold_for_tag(s, "Obstacle", "mailbox", {"Obstacle": {"mailbox": {"status": "late", "available_from": "2024-06-01"}}})
    assert status == "late" and np.isnan(g[0]) and g[1] == 0 and np.isnan(g[2])
    g, status = tp_score.gold_for_tag(s, "Obstacle", "mailbox", {"Obstacle": {"mailbox": {"excluded_cities": ["amsterdam"]}}})
    assert status == "ok" and g[0] == 0 and np.isnan(g[1]) and g[2] == 1


# --------------------------------------------------------------------------------------- end to end

def _workdir(tmp_path, n=24):
    """A work directory with a sample of CurbRamp rows in two cities sharing label_ids, and tiny crops."""
    from PIL import Image
    w = tmp_path / "work"
    (w / "crops").mkdir(parents=True)
    rows, man = [], []
    for i in range(n):
        city = "seattle-wa" if i % 2 == 0 else "chicago-il"
        r = {"pool": "leakfree-test", "split": "test", "label_type": "CurbRamp", "city": city, "label_id": i // 2,
             "label_uid": f"{city}:{i // 2}", "filename": "x.png", "normalized_x": 0.5, "normalized_y": 0.5,
             "pano_id": f"P{i // 3}", "time_created": "2023-01-01T00:00:00Z", "leakfree_test": True,
             "pi": 0.5, "u": i / n, "weight": 2.0}
        r.update({f"tag:{t}": 0 for t in DATASET_TAGS["CurbRamp"]})
        r["tag:steep"] = int(i < 8)
        r["tag:missing-tactile-warning"] = int(i % 3 == 0)
        rows.append(r)
        name = tp_data.crop_name(r)
        data = tp_data.jpeg_bytes(Image.new("RGB", (32, 32), (i, i, i)), 90)
        (w / "crops" / name).write_bytes(data)
        man.append({"label_uid": r["label_uid"], "crop_file": name, "image_sha256": tp_data.sha256_bytes(data),
                    "pad_frac": 0.0, "src_w": 1440, "src_h": 960, "size_px": 960})
    pd.DataFrame(rows).to_csv(w / "sample.csv", index=False)
    pd.DataFrame(man).to_csv(w / "crops_manifest.csv", index=False)
    (w / "tags.json").write_text(json.dumps(DATASET_TAGS))
    return w


def test_run_resume_guard_and_score(tmp_path, monkeypatch):
    w = _workdir(tmp_path)
    cfg = json.loads(json.dumps(CFG))
    cfg["project"]["credit_expires"] = "2999-01-01"
    cfg["prices"] = {a["model"]: {"input": 2.0, "output": 10.0, "batch_factor": 0.5} for a in cfg["arms"]}
    cfg["online"].update({"concurrency": 1, "min_interval_s": 0.0})
    cfg["scoring"]["bootstrap_draws"] = 50
    monkeypatch.setattr(pilot, "load_config", lambda path: cfg)
    sample = pd.read_csv(w / "sample.csv").set_index("label_uid")
    keys = [q["key"] for q in PROMPTS["label_types"]["CurbRamp"]["questions"]]
    calls = []

    def fake_http(method, url, auth, throttle, ocfg, body=None, **kw):
        assert "Authorization" not in json.dumps(body)
        calls.append(url)
        # recover which crop this is from the image bytes, then answer from gold (a perfect teacher)
        img = body["contents"][0]["parts"][0]["inlineData"]["data"]
        uid = next(u for u in sample.index
                   if tp_gemini.inline_part((w / "crops" / tp_data.crop_name(
                       {"city": u.split(":")[0], "label_id": u.split(":")[1], "label_type": "CurbRamp"})).read_bytes()
                   )["inlineData"]["data"] == img)
        ans = {k: "absent" for k in keys}
        ans["steep"] = "present" if sample.loc[uid, "tag:steep"] else "absent"
        ans["tactile_domes"] = "absent" if sample.loc[uid, "tag:missing-tactile-warning"] else "present"
        ans["target_visible"] = "present" if uid.startswith("seattle") else "absent"
        return 200, _resp(ans)

    monkeypatch.setattr(tp_gemini, "http_json", fake_http)
    base = ["--work", str(w), "--run", "t1", "--gcloud-account", "nobody@example.invalid"]
    one = 1000 * 2.0 / 1e6 + 1000 * 10.0 / 1e6                         # $0.012 per fake response
    worst = tp_gemini.worst_case_usd(cfg, (2.0, 10.0))

    # 1. the guard reserves the worst case before each request: with a cap of one worst case plus 3.5
    #    actual responses, the fifth reservation is refused and the arm stops cleanly after four
    cap = worst + 3.5 * one
    with pytest.raises(SystemExit, match="spend cap"):
        pilot.main(base + ["--max-usd", str(cap), "run", "--arms", "neon-low"])
    first = tp_gemini.read_jsonl(str(w / "runs" / "t1" / "responses" / "neon-low.jsonl"))
    assert len(first) == 4 and sum(r["cost_usd"] for r in first) <= cap
    assert first[0]["cost_usd"] == pytest.approx(one) and first[0]["response"]["usageMetadata"]["thoughtsTokenCount"] == 900
    assert first[0]["thinking_level"] == "LOW" and first[0]["model_version"] == "gemini-4-test"

    # 2. rerun with room: only the missing items are sent
    n_before = len(calls)
    pilot.main(base + ["--max-usd", "300", "run", "--arms", "neon-low"])
    rows = tp_gemini.read_jsonl(str(w / "runs" / "t1" / "responses" / "neon-low.jsonl"))
    assert len(rows) == len(sample) and len({r["label_uid"] for r in rows}) == len(sample)
    assert len(calls) - n_before == len(sample) - len(first)
    pilot.main(base + ["--max-usd", "300", "run", "--arms", "neon-low"])
    assert len(calls) - n_before == len(sample) - len(first)           # nothing left: no calls

    # 3. an edited prompt may not continue the same run directory
    edited = json.loads(json.dumps(PROMPTS))
    edited["system"] += " Be careful."
    ep = tmp_path / "prompts_edit.json"
    ep.write_text(json.dumps(edited))
    with pytest.raises(SystemExit, match="frozen"):
        pilot.main(base + ["--prompts", str(ep), "run", "--arms", "neon-low"])

    # 4. score: a perfect teacher has precision and recall 1 on both tags; two cities share label_ids
    pilot.main(base + ["score"])
    allpt = pd.read_csv(w / "runs" / "t1" / "score" / "per_tag.csv")
    pt = allpt[allpt["subset"] == "all"].set_index("tag")
    vis = allpt[allpt["subset"] == "target_visible"].set_index("tag")
    assert pt.loc["steep", "answered_crops"] == len(sample) and vis.loc["steep", "answered_crops"] == len(sample) // 2
    assert pt.loc["steep", "target_visible_rate"] == 0.5
    dis = pd.read_csv(w / "runs" / "t1" / "score" / "review_disagreements.csv")
    assert len(dis) == 0                                               # a perfect teacher leaves nothing to review
    assert pt.loc["steep", "positives"] == 8 and pt.loc["steep", "add_precision"] == 1.0 and pt.loc["steep", "recall"] == 1.0
    assert pt.loc["missing-tactile-warning", "tp"] == 8 and pt.loc["missing-tactile-warning", "fp"] == 0
    assert pt.loc["tactile-warning", "gold_status"] == "unscored"
    cost = pd.read_csv(w / "runs" / "t1" / "score" / "cost.csv")
    assert cost.loc[0, "usable"] == len(sample) and cost.loc[0, "usd_per_1000_usable"] == pytest.approx(one * 1000)
    assert cost.loc[0, "thinking_tok_mean"] == 900
    assert "neon-low" in (w / "runs" / "t1" / "score" / "summary.md").read_text()


def test_dry_run_needs_no_prices_and_no_network(tmp_path, monkeypatch):
    w = _workdir(tmp_path, n=6)
    cfg = json.loads(json.dumps(CFG))
    cfg["prices"] = {m: {"input": "TODO", "output": "TODO", "batch_factor": "TODO"} for m in cfg["prices"]}
    cfg["project"]["credit_expires"] = "2999-01-01"
    monkeypatch.setattr(pilot, "load_config", lambda path: cfg)

    def boom(*a, **k):
        raise AssertionError("dry run touched the network")

    monkeypatch.setattr(tp_gemini, "http_json", boom)
    monkeypatch.setattr(tp_gemini.Auth, "token", boom)
    pilot.main(["--work", str(w), "--run", "d", "run", "--dry-run"])
    d = json.loads((w / "runs" / "d" / "dry_run.json").read_text())
    assert len(d["arms"]) == len(CFG["arms"]) and d["arms"][0]["requests"] == 6 and d["arms"][0]["est_usd_online"] is None
    assert "elided" in json.dumps(d["example_requests"])
    with pytest.raises(SystemExit, match="refusing paid calls"):
        pilot.main(["--work", str(w), "--run", "d", "run"])


def test_batch_check_and_batch_run_with_fake_vertex(tmp_path, monkeypatch):
    """The batch path end to end against a fake GCS and a fake batchPredictionJobs API. This checks our
    own plumbing (reservation, job records, matching output lines to label_uid by image URI, resume);
    it says nothing about whether real Vertex batch accepts these requests."""
    import urllib.parse
    w = _workdir(tmp_path)
    cfg = json.loads(json.dumps(CFG))
    cfg["project"]["credit_expires"] = "2999-01-01"
    cfg["prices"] = {a["model"]: {"input": 2.0, "output": 10.0, "batch_factor": 0.5} for a in cfg["arms"]}
    cfg["batch"].update({"gcs_bucket": "fake-bucket", "poll_interval_s": 0, "last_submit_date": "2999-01-01",
                         "min_observed_before_full": 4})
    cfg["online"]["min_interval_s"] = 0.0
    monkeypatch.setattr(pilot, "load_config", lambda path: cfg)
    keys = [q["key"] for q in PROMPTS["label_types"]["CurbRamp"]["questions"]]
    store, jobs, crop_puts = {}, {}, []

    def fake_http(method, url, auth, throttle, ocfg, body=None, raw_body=None, want_json=True, **kw):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "/upload/storage/" in url:
            store[q["name"][0]] = raw_body
            if "/crops/" in q["name"][0]:
                crop_puts.append(q["name"][0])
            return 200, {}
        if method == "POST" and url.endswith("/batchPredictionJobs"):
            name = f"projects/rampnet/locations/global/batchPredictionJobs/{len(jobs) + 1}"
            jobs[name] = body
            assert body["model"].startswith("publishers/google/models/gemini-4-")
            return 200, {"name": name, "state": "JOB_STATE_PENDING"}
        if method == "GET" and "/batchPredictionJobs/" in url:
            name = url.split("/v1/")[1]
            src = jobs[name]["inputConfig"]["gcsSource"]["uris"][0].replace("gs://fake-bucket/", "")
            out = jobs[name]["outputConfig"]["gcsDestination"]["outputUriPrefix"].replace("gs://fake-bucket/", "")
            lines = []
            for ln in store[src].decode().splitlines():
                req = json.loads(ln)["request"]
                assert req["generationConfig"]["thinkingConfig"]["thinkingLevel"] in ("LOW", "HIGH")
                assert req["contents"][0]["parts"][0]["fileData"]["fileUri"].startswith("gs://fake-bucket/teacher_pilot/crops/")
                lines.append(json.dumps({"request": req, "response": _resp({k: "absent" for k in keys}), "status": ""}))
            store[out + "/prediction-model-1/predictions.jsonl"] = ("\n".join(lines) + "\n").encode()
            return 200, {"name": name, "state": "JOB_STATE_SUCCEEDED"}
        if method == "GET" and "prefix" in q:
            return 200, {"items": [{"name": n} for n in store if n.startswith(q["prefix"][0])]}
        if method == "GET" and "alt" in q:
            return 200, store[urllib.parse.unquote(url.split("/o/")[1].split("?")[0])]
        raise AssertionError(f"unexpected call {method} {url}")

    monkeypatch.setattr(tp_gemini, "http_json", fake_http)
    base = ["--work", str(w), "--run", "b1", "--gcloud-account", "nobody@example.invalid", "--max-usd", "300"]
    pilot.main(base + ["batch-check"])
    chk = json.loads((w / "runs" / "b1" / "batch_check.json").read_text())
    assert set(chk["models"]) == {a["model"] for a in CFG["arms"]} and all(m["batch_works"] for m in chk["models"].values())
    rows = tp_gemini.read_jsonl(str(w / "runs" / "b1" / "responses" / "neon-low.jsonl"))
    assert len(rows) == 3 and all(r["mode"] == "batch" and r["status"] == "ok" for r in rows)
    assert rows[0]["cost_usd"] == pytest.approx((1000 * 1.0 + 1000 * 5.0) / 1e6)     # batch_factor 0.5 applied

    # the batch brake: 3 observed responses are fewer than the 4 required, so no full job is submitted
    n_jobs = len(jobs)
    pilot.main(base + ["run", "--mode", "batch", "--arms", "neon-low"])
    assert len(jobs) == n_jobs
    cfg["batch"]["min_observed_before_full"] = 3
    pilot.main(base + ["run", "--mode", "batch", "--arms", "neon-low"])
    rows = tp_gemini.read_jsonl(str(w / "runs" / "b1" / "responses" / "neon-low.jsonl"))
    assert len(rows) == 24 and len({r["label_uid"] for r in rows}) == 24             # the 3 checked crops were not resent
    led = pilot.load_ledger(cfg, pilot.paths(type("A", (), {"work": str(w), "run": "b1"})()), 300)
    assert sum(led.reserved.values()) == pytest.approx(0.0) and led.spent["neon-low"] == pytest.approx(24 * 0.006)
    n_jobs = len(jobs)
    pilot.main(base + ["run", "--mode", "batch", "--arms", "neon-low"])
    assert len(jobs) == n_jobs                                                       # nothing left to submit

    # --chunk: at most N requests per call; crops already uploaded (gcs_uploads.jsonl) are not sent again
    hyd = str(w / "runs" / "b1" / "responses" / "hydrogen-low.jsonl")
    n_seen, n_puts = len(tp_gemini.read_jsonl(hyd)), len(crop_puts)
    assert n_seen == 3                                                               # from batch-check
    for want in (13, 23, 24):
        pilot.main(base + ["run", "--mode", "batch", "--arms", "hydrogen-low", "--chunk", "10"])
        assert len({r["label_uid"] for r in tp_gemini.read_jsonl(hyd) if r["status"] == "ok"}) == want
    assert len(crop_puts) == n_puts


# ------------------------------------------------------------------------------ brakes and review

def _cfg_brake(n=3):
    cfg = json.loads(json.dumps(CFG))
    cfg["batch"]["min_observed_before_full"] = n
    return cfg


def test_batch_brake():
    cfg = _cfg_brake()
    mo = cfg["generation"]["max_output_tokens"]
    fine = {"tokens": {"prompt": 2000, "candidates": 100, "thoughts": 500, "other": 0}}
    assert not tp_gemini.batch_brake(cfg, [fine, fine])[0]                          # too few observations
    assert tp_gemini.batch_brake(cfg, [fine] * 3)[0]
    over = {"tokens": {"prompt": 2000, "candidates": 100, "thoughts": mo, "other": 0}}  # thinking not capped
    ok, why = tp_gemini.batch_brake(cfg, [fine, fine, over])
    assert not ok and "not capped" in why
    big = {"tokens": {"prompt": cfg["estimates"]["prompt_tokens_upper_bound"] + 1, "candidates": 1, "thoughts": 0}}
    assert not tp_gemini.batch_brake(cfg, [fine, fine, big])[0]
    timeout = {"tokens": None}                                                      # timeouts are not observations
    assert not tp_gemini.batch_brake(cfg, [fine, fine, timeout])[0]


@pytest.mark.parametrize("first, posts", [("504", 1), ("reset", 1), ("not_json", 1), ("read_timeout", 1),
                                          ("connect_timeout", 2), ("429", 2)])
def test_ambiguous_batch_create_is_not_retried_and_keeps_its_reservation(tmp_path, monkeypatch, first, posts):
    """A failure that can follow a created job must not send a second create, and must stay in the ledger."""
    import types
    import requests
    exc = {"reset": requests.exceptions.ConnectionError, "read_timeout": requests.exceptions.ReadTimeout,
           "connect_timeout": requests.exceptions.ConnectTimeout}
    creates = []

    def reply(status, text):
        return types.SimpleNamespace(status_code=status, text=text, content=text.encode(),
                                     headers={"Content-Type": "application/json"}, json=lambda: json.loads(text))

    def fake_request(method, url, **kw):
        if not url.endswith("/batchPredictionJobs"):
            return reply(200, "{}")
        creates.append(url)
        if len(creates) > 1:
            return reply(200, '{"name": "jobs/2"}')
        if first in exc:
            raise exc[first]("fake")
        return reply(200, "<oops") if first == "not_json" else reply(int(first), "{}")

    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setattr(tp_gemini.time, "sleep", lambda s: None)
    monkeypatch.setattr(pilot, "upload_crops", lambda *a: {"seattle-wa:1": "gs://b/1.jpg"})
    monkeypatch.setattr(tp_gemini, "batch_line", lambda *a: {})
    cfg = json.loads(json.dumps(CFG))
    arm = cfg["arms"][0]
    cfg["prices"] = {arm["model"]: {"input": 2.0, "output": 10.0, "batch_factor": 0.5}}
    cfg["project"]["credit_expires"] = "2999-01-01"
    cfg["batch"].update({"gcs_bucket": "fake-bucket", "last_submit_date": "2999-01-01"})
    p = {"jobs": str(tmp_path / "jobs.jsonl"), "errors": str(tmp_path / "errors.jsonl"), "responses": str(tmp_path / "r")}
    ledger = tp_gemini.Ledger(100.0)
    auth = types.SimpleNamespace(token=lambda force=False: "t")
    throttle = types.SimpleNamespace(wait=lambda: None, success=lambda: None, failure=lambda: None)

    def submit():
        return pilot.submit_arm_batch(cfg, PROMPTS, arm, [{"label_uid": "seattle-wa:1"}], p,
                                      types.SimpleNamespace(run="t", max_usd=100.0), ledger, auth, throttle)

    if posts == 1:
        with pytest.raises(SystemExit, match="may or may not exist"):
            submit()
        assert pilot.job_states(p)[0]["state"] == "unconfirmed"
    else:
        assert submit()["job"] == "jobs/2"
    assert len(creates) == posts
    assert pilot.load_ledger(cfg, p, 100.0).total() == pytest.approx(ledger.total()) and ledger.total() > 0


def test_expiry_and_batch_cutoff_are_checked_per_request(tmp_path, monkeypatch):
    import datetime as dt
    utc = dt.timezone.utc
    cfg = json.loads(json.dumps(CFG))
    assert not tp_gemini.batch_submit_closed(cfg, dt.datetime(2026, 12, 5, 12, tzinfo=utc))
    assert tp_gemini.batch_submit_closed(cfg, dt.datetime(2026, 12, 6, 0, tzinfo=utc))
    assert tp_gemini.expiry_reached(cfg, dt.datetime(2026, 12, 7, 0, tzinfo=utc))
    # a run that starts before the cutoff stops at the first request after it
    w = _workdir(tmp_path, n=6)
    cfg["project"]["credit_expires"] = "2999-01-01"
    cfg["prices"] = {a["model"]: {"input": 2.0, "output": 10.0, "batch_factor": 0.5} for a in cfg["arms"]}
    cfg["online"].update({"concurrency": 1, "min_interval_s": 0.0})
    monkeypatch.setattr(pilot, "load_config", lambda path: cfg)
    keys = [q["key"] for q in PROMPTS["label_types"]["CurbRamp"]["questions"]]
    sent = []

    def fake_http(method, url, auth, throttle, ocfg, body=None, **kw):
        sent.append(1)
        if len(sent) == 2:
            cfg["project"]["credit_expires"] = "2000-01-01"                         # the cutoff passes mid-run
        return 200, _resp({k: "absent" for k in keys})

    monkeypatch.setattr(tp_gemini, "http_json", fake_http)
    with pytest.raises(SystemExit, match="expiry"):
        pilot.main(["--work", str(w), "--run", "e", "--gcloud-account", "x@example.invalid", "run", "--arms", "neon-low"])
    assert len(sent) == 2


def test_review_disagreements_marks_a_seeded_sample():
    d = {(f"seattle-wa:{i}", "pole"): {"label_uid": f"seattle-wa:{i}", "label_type": "Obstacle", "tag": "pole",
                                        "gold_status": "ok", "weight": 1.0, "crop_file": f"c{i}.jpg",
                                        "arms": ["neon-low", "carbon-high"] if i % 2 else ["neon-low"]}
         for i in range(30)}
    r1 = pilot.review_disagreements(d, 20, 7)
    r2 = pilot.review_disagreements(dict(reversed(list(d.items()))), 20, 7)
    assert len(r1) == 30 and r1["in_review_sample"].sum() == 20
    assert set(r1[r1["in_review_sample"]]["label_uid"]) == set(r2[r2["in_review_sample"]]["label_uid"])
    assert set(r1["n_arms"]) == {1, 2} and (r1["expert_verdict"] == "").all()


def test_response_schema_can_be_turned_off():
    cfg = json.loads(json.dumps(CFG))
    arm = cfg["arms"][0]
    cfg["generation"]["response_schema"] = True
    assert "responseSchema" in tp_gemini.generation_config(cfg, arm, PROMPTS, "CurbRamp")
    cfg["generation"]["response_schema"] = False
    gc = tp_gemini.generation_config(cfg, arm, PROMPTS, "CurbRamp")
    assert "responseSchema" not in gc and gc["responseMimeType"] == "application/json"


def _review_fixture(tmp_path):
    d = {("seattle-wa:1", "pole"): {"label_uid": "seattle-wa:1", "label_type": "Obstacle", "tag": "pole",
                                    "gold_status": "ok", "weight": 1.0, "crop_file": "seattle-wa__1__Obstacle.jpg",
                                    "arms": ["neon-low"]},
         ("chicago-il:1", "pole"): {"label_uid": "chicago-il:1", "label_type": "Obstacle", "tag": "pole",
                                    "gold_status": "ok", "weight": 1.0, "crop_file": "chicago-il__1__Obstacle.jpg",
                                    "arms": ["hydrogen-low"]}}
    dcsv = tmp_path / "review_disagreements.csv"
    pilot.review_disagreements(d, 20, 7).to_csv(dcsv, index=False)
    return d, str(dcsv)


def test_review_saves_verdicts_in_both_files_and_rescoring_keeps_them(tmp_path):
    d, dcsv = _review_fixture(tmp_path)
    items = review.load_items(dcsv, str(tmp_path), PROMPTS)
    assert len(items) == 2 and items[0]["question"] and items[0]["when"] == "present"
    it = next(i for i in items if i["label_uid"] == "seattle-wa:1")
    review.save_verdict(str(tmp_path), dcsv, it, "present", "  pole at center  ")
    # Same label_id in another city must stay unanswered: the key is (city:label_id, tag).
    run_csv = pd.read_csv(dcsv, keep_default_na=False).set_index("label_uid")
    assert run_csv.loc["seattle-wa:1", "expert_verdict"] == "present"
    assert run_csv.loc["seattle-wa:1", "expert_note"] == "pole at center"
    assert run_csv.loc["chicago-il:1", "expert_verdict"] == ""
    store = review.load_verdicts(review.verdicts_path(str(tmp_path)))
    assert list(store) == [("seattle-wa:1", "pole")]
    # Rescoring rebuilds the file from scratch but refills the saved answer.
    again = pilot.review_disagreements(d, 20, 7, store).set_index("label_uid")
    assert again.loc["seattle-wa:1", "expert_verdict"] == "present" and again.loc["chicago-il:1", "expert_verdict"] == ""
    assert review.load_items(dcsv, str(tmp_path), PROMPTS)[1]["verdict"] in ("present", "")
    # Clearing with no note removes the row from the store.
    review.save_verdict(str(tmp_path), dcsv, it, "", "")
    assert review.load_verdicts(review.verdicts_path(str(tmp_path))) == {}
    with pytest.raises(ValueError):
        review.save_verdict(str(tmp_path), dcsv, it, "yes", "")


def test_review_server_serves_only_listed_crops(tmp_path):
    import threading
    import urllib.error
    import urllib.request
    from http.server import HTTPServer
    _, dcsv = _review_fixture(tmp_path)
    crops = tmp_path / "crops"
    crops.mkdir()
    (crops / "seattle-wa__1__Obstacle.jpg").write_bytes(b"\xff\xd8jpeg")
    (tmp_path / "secret.txt").write_text("no")
    items = review.load_items(dcsv, str(tmp_path), PROMPTS)
    srv = HTTPServer(("127.0.0.1", 0), review.make_handler(items, str(crops), str(tmp_path), dcsv, "t"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"Tag applies" in urllib.request.urlopen(base + "/").read()
        assert urllib.request.urlopen(base + "/crops/seattle-wa__1__Obstacle.jpg").read().startswith(b"\xff\xd8")
        for bad in ("/crops/..%2Fsecret.txt", "/crops/../secret.txt", "/crops/nope.jpg"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
        req = urllib.request.Request(base + "/api/verdict", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"label_uid": "chicago-il:1", "tag": "pole",
                                                      "verdict": "absent", "note": ""}).encode())
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        bad = urllib.request.Request(base + "/api/verdict", method="POST",
                                     data=json.dumps({"label_uid": "chicago-il:1", "tag": "pole", "verdict": "maybe"}).encode())
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
    finally:
        srv.shutdown()
    assert review.load_verdicts(review.verdicts_path(str(tmp_path)))[("chicago-il:1", "pole")]["expert_verdict"] == "absent"


# ------------------------------------------------------------------------------------------ full run

def test_per_arm_max_output_tokens_sets_request_brake_and_worst_case():
    cfg = json.loads(json.dumps(CFG))
    price = (2.0, 10.0)
    small = {"name": "c", "model": "gemini-4-carbon", "thinking_level": "LOW", "max_output_tokens": 1024}
    plain = {"name": "h", "model": "gemini-4-hydrogen", "thinking_level": "LOW"}
    assert tp_gemini.generation_config(cfg, small, PROMPTS, "CurbRamp")["maxOutputTokens"] == 1024
    assert tp_gemini.generation_config(cfg, plain, PROMPTS, "CurbRamp")["maxOutputTokens"] == cfg["generation"]["max_output_tokens"]
    up = cfg["estimates"]["prompt_tokens_upper_bound"]
    assert tp_gemini.worst_case_usd(cfg, price, arm=small) == pytest.approx((up * 2 + 1024 * 10) / 1e6)
    cfg["batch"]["min_observed_before_full"] = 1
    r = [{"tokens": {"prompt": 2000, "candidates": 200, "thoughts": 900, "other": 0}}]
    assert tp_gemini.batch_brake(cfg, r, plain)[0] and not tp_gemini.batch_brake(cfg, r, small)[0]


def test_upload_index_expires_with_the_bucket_lifecycle(tmp_path):
    import datetime as dt
    cfg = json.loads(json.dumps(CFG))
    cfg["batch"].update({"gcs_bucket": "b", "object_ttl_days": 7})
    p = {"work": str(tmp_path)}
    now = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
    for name, days, bucket in (("new", 1, "b"), ("old", 6.5, "b"), ("other", 1, "elsewhere")):
        tp_gemini.append_jsonl(pilot.upload_index_path(p), {"name": name, "bucket": bucket,
                                                            "ts": (now - dt.timedelta(days=days)).isoformat()})
    assert pilot.fresh_uploads(cfg, p, now) == {"new"}


def test_spanned_zip_reads_a_real_split_archive(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("zip"):
        pytest.skip("no zip command")
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    blobs = {f"crops/gsv-seattle-{i}-CurbRamp.png": rng.bytes(40_000 + 997 * i) for i in range(6)}
    blobs["csv/train.csv"] = b"filename,normalized_x\n" * 50   # compressible: exercises deflate
    for name, b in blobs.items():
        (src / name).parent.mkdir(exist_ok=True)
        (src / name).write_bytes(b)
    subprocess.run(["zip", "-q", "-r", "-s", "64k", str(tmp_path / "X.zip"), "."], cwd=src, check=True)
    parts = sorted(tmp_path.glob("X.z0*")) + [tmp_path / "X.zip"]
    assert len(parts) >= 3                                                           # really split
    # (zipfile refuses split sets only when they are zip64, as the 48 GB HF parts are; checked on the real files)
    fhs = [open(x, "rb") for x in parts]
    try:
        z = tp_data.SpannedZip(fhs)
        assert sorted(n for n in z.namelist() if not n.endswith("/")) == sorted(blobs)
        for name, b in blobs.items():
            assert z.read(name) == b
        with pytest.raises(RuntimeError, match="parts"):
            tp_data.SpannedZip(fhs[1:])
    finally:
        for f in fhs:
            f.close()


def _pop_frames():
    lab = pd.DataFrame([
        {"split": "train", "label_type": "CurbRamp", "city": "seattle-wa", "label_id": 1, "label_uid": "seattle-wa:1",
         "filename": "gsv-seattle-1-CurbRamp.png", "normalized_x": .5, "normalized_y": .5, "tag:steep": 1,
         "pano_id": "A", "pano_unknown": False, "leakfree_test_same_type": False},
        {"split": "test", "label_type": "CurbRamp", "city": "seattle-wa", "label_id": 2, "label_uid": "seattle-wa:2",
         "filename": "gsv-seattle-2-CurbRamp.png", "normalized_x": .5, "normalized_y": .5, "tag:steep": 0,
         "pano_id": "T", "pano_unknown": False, "leakfree_test_same_type": True}])
    un = pd.DataFrame([  # chicago:1 shares label_id 1 with seattle:1 but is a different label
        {"label_type": "CurbRamp", "city": c, "label_id": i, "label_uid": f"{c}:{i}", "filename": f"gsv-{c}-{i}-CurbRamp.png",
         "normalized_x": .5, "normalized_y": .5, "crowd_label_vote": "agree", "crowd:steep": s}
        for c, i, s in (("seattle-wa", 1, 0), ("chicago-il", 1, 1), ("chicago-il", 5, 0), ("chicago-il", 6, 0))])
    live = pd.DataFrame([{"city": c, "label_id": i, "pano_id": p, "label_type": "CurbRamp", "time_created": "x",
                          "latitude": 0.0, "longitude": 0.0}
                         for c, i, p in (("chicago-il", 1, "B"), ("chicago-il", 5, "T"))])    # chicago:6 deleted
    return lab, un, live


def test_population_merges_on_city_and_label_id_and_flags_test_panoramas():
    lab, un, live = _pop_frames()
    pop, counts = full_run.build_population(lab, un, live, seed=1)
    assert counts == {**counts, "in_both": 1, "population": 5, "coord_mismatch_in_both": 0}
    p = pop.set_index("label_uid")
    assert p.loc["seattle-wa:1", "in_unvalidated"] and p.loc["seattle-wa:1", "source"] == "validated"
    assert p.loc["seattle-wa:1", "tag:steep"] == 1 and p.loc["seattle-wa:1", "crowd:steep"] == 0
    assert p.loc["chicago-il:1", "source"] == "unvalidated" and np.isnan(p.loc["chicago-il:1", "tag:steep"])
    # chicago:5 sits on the validated test panorama T: never train on it. chicago:6 has no panorama: unknown.
    assert not p.loc["chicago-il:5", "train_ok_same_type"] and p.loc["chicago-il:5", "pano_in_val_test_same_type"]
    assert not p.loc["chicago-il:6", "train_ok_any_type"] and p.loc["chicago-il:6", "pano_unknown"]
    assert p.loc["chicago-il:1", "train_ok_same_type"] and not p.loc["seattle-wa:2", "train_ok_same_type"]
    assert (pop["weight"] == 1.0).all() and pop["label_uid"].is_unique


def test_cut_crops_runs_parallel_resumes_and_logs_failures(tmp_path):
    from PIL import Image
    cfg = json.loads(json.dumps(CFG))
    rows = [{"source": "unvalidated", "label_type": "CurbRamp", "city": "chicago-il", "label_id": i,
             "label_uid": f"chicago-il:{i}", "filename": f"gsv-chicago-{i}-CurbRamp.png", "normalized_x": .5,
             "normalized_y": .5} for i in range(30)]
    buf = io.BytesIO()
    Image.new("RGB", (1440, 960), (10, 200, 30)).save(buf, format="PNG")
    png, opened = buf.getvalue(), []

    class FakeZip:
        def namelist(self):
            return [f"x/crops/{r['filename']}" for r in rows]

        def read(self, name):
            if "-7-" in name:
                raise IOError("flaky network")
            return png

    def opener(source, lt):
        opened.append(source)
        return FakeZip()

    args = (cfg, pd.DataFrame(rows), str(tmp_path / "crops"), str(tmp_path / "m.csv"), str(tmp_path / "err.jsonl"), 4, opener)
    assert full_run.cut_crops(*args, batch=8, log=lambda m: None) == (29, 1)
    m = pd.read_csv(tmp_path / "m.csv")
    assert len(m) == 29 and m["label_uid"].is_unique and "chicago-il:7" not in set(m["label_uid"])
    assert json.loads((tmp_path / "err.jsonl").read_text())["label_uid"] == "chicago-il:7"
    assert full_run.cut_crops(*args, batch=8, log=lambda m: None) == (0, 1)          # resumes: only the failure again
    with Image.open(tmp_path / "crops" / "chicago-il__3__CurbRamp.jpg") as im:
        assert im.size == (960, 960)


def test_export_writes_one_row_per_crop_and_refuses_gaps():
    prompts = {"label_types": {
        "CurbRamp": {"questions": [{"key": "target_visible", "maps": []},
                                   {"key": "domes", "maps": [{"tag": "tactile-warning", "when": "present"},
                                                             {"tag": "missing-tactile-warning", "when": "absent"}]}]},
        "Obstacle": {"questions": [{"key": "target_visible", "maps": []},
                                   {"key": "pole", "maps": [{"tag": "pole", "when": "present"}]}]}}}
    # same label_id in two cities: two rows, never merged
    s = pd.DataFrame({"label_uid": ["seattle-wa:5", "chicago-il:5"], "city": ["seattle-wa", "chicago-il"],
                      "label_id": [5, 5], "label_type": ["CurbRamp", "Obstacle"], "train_ok_same_type": [True, False]})
    ans = {"h": {"seattle-wa:5": {"answers": {"target_visible": "present", "domes": "cannot_tell"}},
                 "chicago-il:5": {"answers": {"target_visible": "absent", "pole": "present"}}}}
    out = full_run.export_labels(s, prompts, ans)
    assert list(out["label_uid"]) == ["seattle-wa:5", "chicago-il:5"]
    assert out.loc[0, "h:missing-tactile-warning"] == "cannot_tell" and pd.isna(out.loc[0, "h:pole"])
    assert out.loc[1, "h:pole"] == "present" and out.loc[1, "h:target_visible"] == "absent"
    assert out.loc[1, "train_ok_same_type"] == False  # noqa: E712  (leak flags carried through)
    del ans["h"]["chicago-il:5"]
    with pytest.raises(SystemExit, match="no usable answer for 1 crops"):
        full_run.export_labels(s, prompts, ans)
