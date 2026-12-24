"""Parsing and scoring for the Gemini teacher pilot. Pure functions, no network.

Teacher answers are scored against expert gold here and nowhere else. Teacher outputs are training
signal for a later student; they must never be written into a calibration or test set.
"""
import json
import math

import numpy as np
import pandas as pd

ANSWERS = ("present", "absent", "cannot_tell")
WILSON_Z = 1.96  # same constant as notebooks/analyze_thresholds.py


# ------------------------------------------------------------------------------------------ prompts

def validate_prompts(prompts, tags_by_type=None):
    """Check the prompt file's structure; with ``tags_by_type``, also that every dataset tag is mapped
    by exactly one question. Raises ``ValueError`` with the first problem found."""
    if tuple(prompts["answer_values"]) != ANSWERS:
        raise ValueError(f"answer_values must be {ANSWERS}")
    for lt, spec in prompts["label_types"].items():
        keys = [q["key"] for q in spec["questions"]]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{lt}: duplicate question keys")
        mapped = [m["tag"] for q in spec["questions"] for m in q["maps"]]
        if len(mapped) != len(set(mapped)):
            raise ValueError(f"{lt}: a tag is mapped by more than one question")
        for q in spec["questions"]:
            for m in q["maps"]:
                if m["when"] not in ("present", "absent"):
                    raise ValueError(f"{lt}/{q['key']}: 'when' must be present or absent")
        if tags_by_type is not None:
            missing = set(tags_by_type[lt]) - set(mapped)
            extra = set(mapped) - set(tags_by_type[lt])
            if missing or extra:
                raise ValueError(f"{lt}: dataset tags without a question {sorted(missing)}; "
                                 f"mapped tags not in the dataset {sorted(extra)}")


def tag_predictions(answers, questions):
    """Turn one crop's answers (question key -> answer) into per-tag predictions.

    A map ``{"tag": T, "when": W}`` makes ``T`` present when the answer equals ``W``, cannot_tell when
    the answer is cannot_tell, and absent otherwise.

    >>> q = [{"key": "domes", "maps": [{"tag": "tactile-warning", "when": "present"},
    ...                                {"tag": "missing-tactile-warning", "when": "absent"}]}]
    >>> tag_predictions({"domes": "absent"}, q)
    {'tactile-warning': 'absent', 'missing-tactile-warning': 'present'}
    """
    out = {}
    for q in questions:
        a = answers[q["key"]]
        for m in q["maps"]:
            out[m["tag"]] = "cannot_tell" if a == "cannot_tell" else ("present" if a == m["when"] else "absent")
    return out


# ---------------------------------------------------------------------------------------- responses

def response_text(resp):
    """Concatenated non-thought text parts of the first candidate, or ``None``."""
    cands = resp.get("candidates") or []
    if not cands:
        return None
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    return "".join(texts) if texts else None


def parse_response(resp, keys):
    """Classify one ``generateContent`` response and extract the answers.

    Returns ``(status, answers, detail)``. ``status`` is ``ok`` only when the response is complete
    JSON with exactly the expected keys and legal values; anything else is unusable and is never
    repaired or partially used:

    ``blocked``    no candidate (``promptFeedback.blockReason``) or a non-STOP finish other than MAX_TOKENS
    ``truncated``  ``finishReason == "MAX_TOKENS"``
    ``bad_json``   the text is not a JSON object
    ``bad_schema`` missing keys, extra keys or a value outside present / absent / cannot_tell
    """
    cands = resp.get("candidates") or []
    if not cands:
        return "blocked", None, str((resp.get("promptFeedback") or {}).get("blockReason", "no candidates"))
    finish = cands[0].get("finishReason")
    if finish == "MAX_TOKENS":
        return "truncated", None, "MAX_TOKENS"
    if finish not in (None, "STOP"):
        return "blocked", None, str(finish)
    text = response_text(resp)
    if text is None:
        return "bad_json", None, "no text part"
    try:
        obj = json.loads(text)
    except ValueError as e:
        return "bad_json", None, str(e)[:200]
    if not isinstance(obj, dict):
        return "bad_json", None, "not an object"
    if set(obj) != set(keys):
        return "bad_schema", None, f"missing {sorted(set(keys) - set(obj))} extra {sorted(set(obj) - set(keys))}"
    bad = {k: v for k, v in obj.items() if v not in ANSWERS}
    if bad:
        return "bad_schema", None, f"illegal values {bad}"
    return "ok", {k: obj[k] for k in keys}, ""


def usage_tokens(resp):
    """``(prompt, candidates, thoughts, other)`` token counts from ``usageMetadata``.

    ``other`` is whatever ``totalTokenCount`` reports beyond the three named counts (for example tool
    use); it is billed at the output price so that it can't go uncounted.
    """
    u = resp.get("usageMetadata") or {}
    p = int(u.get("promptTokenCount") or 0)
    c = int(u.get("candidatesTokenCount") or 0)
    t = int(u.get("thoughtsTokenCount") or 0)
    other = max(0, int(u.get("totalTokenCount") or 0) - p - c - t)
    return p, c, t, other


def price_of(prices, model, mode="online"):
    """``(input, output)`` USD per million tokens for a model, or ``None`` if any needed price is missing.

    Missing means anything that is not a positive number (the config ships with ``"TODO"`` strings).
    For ``mode == "batch"`` both are multiplied by ``batch_factor``, which must also be present.

    >>> price_of({"m": {"input": 1.0, "output": 4.0, "batch_factor": "TODO"}}, "m")
    (1.0, 4.0)
    >>> price_of({"m": {"input": 1.0, "output": 4.0, "batch_factor": "TODO"}}, "m", "batch") is None
    True
    """
    def num(x):
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 else None
    p = prices.get(model) or {}
    i, o = num(p.get("input")), num(p.get("output"))
    if i is None or o is None:
        return None
    if mode == "batch":
        f = num(p.get("batch_factor"))
        if f is None:
            return None
        return i * f, o * f
    return i, o


def cost_usd(tokens, price):
    """Cost of one response: prompt at the input price; candidates, thoughts and ``other`` at the output price.

    >>> round(cost_usd((1000, 100, 900, 0), (2.0, 10.0)), 6)
    0.012
    """
    p, c, t, other = tokens
    return (p * price[0] + (c + t + other) * price[1]) / 1e6


# ------------------------------------------------------------------------------------------- scoring

def wilson_lower_bound(p_hat, n, z=WILSON_Z):
    """Lower bound of the Wilson score interval; 0 when ``n`` is 0. ``n`` may be fractional (an effective n).

    Same formula as ``wilson_lower_bound`` in notebooks/analyze_thresholds.py.

    >>> round(wilson_lower_bound(1.0, 35), 4)
    0.9011
    """
    if n <= 0:
        return 0.0
    denom = 1.0 + z * z / n
    centre = p_hat + z * z / (2.0 * n)
    margin = z * math.sqrt(max(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n), 0.0))
    return (centre - margin) / denom


def _ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


def _direction(hit, fired, w, base_rate, cfg):
    """Weighted precision of one direction (``fired`` rows, of which ``hit`` are right) and its gate."""
    n_fired, n_hit = int(fired.sum()), int((fired & hit).sum())
    sw = w[fired].sum()
    prec_w = _ratio(w[fired & hit].sum(), sw)
    n_eff = float(sw * sw / (w[fired] ** 2).sum()) if n_fired else 0.0
    lb = wilson_lower_bound(prec_w, n_eff) if n_fired else 0.0
    eff_target = max(cfg["target_precision_lower_bound"], base_rate + cfg["min_lift_over_prior"])
    clears = bool(n_fired >= cfg.get("min_predicted_for_bar", 1) and prec_w >= cfg["target_precision"]
                  and lb >= eff_target)
    return {"n_fired": n_fired, "n_hit": n_hit, "precision_raw": _ratio(n_hit, n_fired), "precision": prec_w,
            "n_eff": n_eff, "wilson_lb": lb, "effective_target_lb": eff_target, "clears_bar": clears}


def cluster_bootstrap_ratio(num, den, clusters, draws=1000, seed=86):
    """Percentile 95% interval of ``sum(num) / sum(den)`` when whole clusters are resampled.

    ``num`` and ``den`` are per-row contributions (already multiplied by the row's weight) and
    ``clusters`` gives each row's panorama. Returns ``(lo, hi)``, NaN if no draw has a denominator.
    """
    codes, _ = pd.factorize(pd.Series(clusters), sort=False)
    k = int(codes.max()) + 1 if len(codes) else 0
    if k == 0:
        return float("nan"), float("nan")
    cn = np.bincount(codes, weights=num, minlength=k)
    cd = np.bincount(codes, weights=den, minlength=k)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=draws)
    n, d = counts @ cn, counts @ cd
    r = n[d > 0] / d[d > 0]
    if not len(r):
        return float("nan"), float("nan")
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def score_tag(gold, pred, weight, clusters, cfg):
    """Score one tag for one arm.

    Args:
        gold: array of 1, 0 or NaN (NaN = gold unknown; the row is left out).
        pred: array of "present", "absent", "cannot_tell" or None (None = no usable response; left out).
        weight: array of sampling weights (1 / inclusion probability).
        clusters: array of cluster ids (panorama) for the bootstrap.
        cfg: the ``[scoring]`` table.

    The sample oversamples rare-tag positives, which would inflate an unweighted precision (more
    true positives per false positive than in the population). ``precision`` is therefore weighted by
    ``1 / pi`` (a Hajek ratio estimate of population precision); ``precision_raw`` is the in-sample
    figure, kept for reference. The Wilson bound uses the weighted precision with Kish's effective
    sample size of the fired rows. "cannot_tell" fires neither direction: it lowers coverage and
    recall but is not an error.

    The ADD direction (teacher says present) and the REMOVE direction (teacher says absent) are
    gated the same way as ``analyze_thresholds.py``: precision >= target and Wilson lower bound >=
    max(target_lower_bound, prior + min_lift), where the prior is that direction's base rate.
    """
    gold = np.asarray(gold, dtype=float)
    pred = np.asarray(pred, dtype=object)
    w = np.asarray(weight, dtype=float)
    keep = ~np.isnan(gold) & np.array([p is not None for p in pred])
    gold, pred, w, clusters = gold[keep], pred[keep], w[keep], np.asarray(clusters, dtype=object)[keep]
    pos, said_pos, said_neg = gold == 1, pred == "present", pred == "absent"
    n = int(keep.sum())
    base = _ratio(w[pos].sum(), w.sum()) if n else float("nan")
    out = {"n": n, "positives": int(pos.sum()), "base_rate": base,
           "coverage": _ratio(w[said_pos | said_neg].sum(), w.sum()),
           "n_cannot_tell": int((pred == "cannot_tell").sum()),
           "recall": _ratio(w[pos & said_pos].sum(), w[pos].sum()),
           "recall_raw": _ratio(int((pos & said_pos).sum()), int(pos.sum()))}
    if n == 0:
        return out
    add = _direction(pos, said_pos, w, base, cfg)
    rem = _direction(~pos, said_neg, w, 1.0 - base, cfg)
    lo, hi = cluster_bootstrap_ratio(w * (pos & said_pos), w * said_pos, clusters,
                                     cfg.get("bootstrap_draws", 1000), cfg.get("bootstrap_seed", 86))
    out.update({"tp": add["n_hit"], "fp": add["n_fired"] - add["n_hit"], **{f"add_{k}": v for k, v in add.items()},
                "add_boot_lo": lo, "add_boot_hi": hi, **{f"remove_{k}": v for k, v in rem.items()}})
    return out


def gold_for_tag(sample, label_type, tag, gold_cfg):
    """Gold column for one tag with unknown cells masked to NaN.

    ``gold_cfg`` is the ``[gold]`` table. ``available_from`` masks rows created before that date (and
    rows whose creation time is unknown); ``excluded_cities`` masks those deployments. Returns
    ``(gold, status)`` with status ``ok``, ``late`` or ``unscored``.
    """
    spec = (gold_cfg.get(label_type) or {}).get(tag) or {}
    g = sample[f"tag:{tag}"].astype(float).copy()
    if spec.get("available_from"):
        created = pd.to_datetime(sample["time_created"], utc=True, errors="coerce")
        g[(created < pd.Timestamp(spec["available_from"], tz="UTC")) | created.isna()] = np.nan
    if spec.get("excluded_cities"):
        g[sample["city"].isin(spec["excluded_cities"])] = np.nan
    return g.values, spec.get("status", "ok")
