# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pillow", "requests", "google-auth"]
# ///
"""Gemini teacher pilot for the Project Sidewalk auto-tagger.

Measures, per tag, how well Gemini models on Vertex AI label sidewalk-condition tags on
expert-validated crops, and what that costs, to decide whether to label the two published
datasets with a teacher model. See README.md in this directory for the run order.

    uv run teacher_pilot/pilot.py labels --fetch      # HF CSVs + rawLabels -> labels.csv (free)
    uv run teacher_pilot/pilot.py sample              # seeded stratified sample (free)
    uv run teacher_pilot/pilot.py crops               # cut the sampled crops (free)
    uv run teacher_pilot/pilot.py run --dry-run       # build every request, estimate cost (free)
    uv run teacher_pilot/pilot.py batch-check         # does batch work for these models? (cents)
    uv run teacher_pilot/pilot.py run --mode online   # or --mode batch (paid, guarded by --max-usd)
    uv run teacher_pilot/pilot.py score               # per-tag tables and cost

Teacher outputs are training signal only. Never copy them into a calibration or test set.
"""
import argparse
import datetime as dt
import io
import json
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import review as verdict_store  # noqa: E402  (review.py: stdlib-only expert-verdict store)
import tp_data  # noqa: E402
import tp_gemini  # noqa: E402
import tp_score  # noqa: E402


class Work:
    """The request list of one arm: ``rows`` (one dict per crop still to send) and the prompt file."""

    def __init__(self, rows, prompts):
        self.rows, self.prompts = rows, prompts


# ------------------------------------------------------------------------------------------- inputs

def load_config(path):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_prompts(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def paths(args):
    w = os.path.abspath(args.work)
    run = os.path.join(w, "runs", args.run)
    return {"work": w, "raw": os.path.join(w, "raw"), "hf_csv": os.path.join(w, "hf_csv"),
            "labels": os.path.join(w, "labels.csv"), "tags": os.path.join(w, "tags.json"),
            "sample": os.path.join(w, "sample.csv"), "crops": os.path.join(w, "crops"),
            "manifest": os.path.join(w, "crops_manifest.csv"), "run": run,
            "responses": os.path.join(run, "responses"), "errors": os.path.join(run, "errors.jsonl"),
            "jobs": os.path.join(run, "batch_jobs.jsonl"), "score": os.path.join(run, "score")}


def read_labels(p):
    lab = pd.read_csv(p["labels"], dtype={"pano_id": "string"})
    assert lab["label_uid"].is_unique, "labels.csv: duplicate label_uid"
    with open(p["tags"]) as fh:
        return lab, json.load(fh)


def read_sample(p):
    s = pd.read_csv(p["sample"], dtype={"pano_id": "string"})
    assert s["label_uid"].is_unique, "sample.csv: duplicate label_uid"
    with open(p["tags"]) as fh:
        return s, json.load(fh)


def read_sample_with_crops(p):
    """The sample joined one-to-one to the crop manifest on ``label_uid``; every sampled row must have a crop."""
    s, tags = read_sample(p)
    if not os.path.exists(p["manifest"]):
        raise SystemExit("no crops yet: run the `crops` step first")
    m = pd.read_csv(p["manifest"]).drop_duplicates("label_uid", keep="last")
    out = s.merge(m[["label_uid", "crop_file", "image_sha256", "pad_frac"]], on="label_uid", how="left",
                  validate="one_to_one")
    missing = out["crop_file"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} sampled rows have no crop: run the `crops` step (it resumes)")
    return out, tags


def select_arms(cfg, names):
    arms = cfg["arms"]
    if len({a["name"] for a in arms}) != len(arms):
        raise SystemExit("config: arm names must be unique")
    if names:
        unknown = set(names) - {a["name"] for a in arms}
        if unknown:
            raise SystemExit(f"unknown arms: {sorted(unknown)}")
        arms = [a for a in arms if a["name"] in names]
    return arms


# ------------------------------------------------------------------------------------------- labels

def cmd_labels(args):
    """Build labels.csv: every HF row of the four label types with city, label_uid, pano_id and leak flags."""
    cfg, p = load_config(args.config), paths(args)
    os.makedirs(p["hf_csv"], exist_ok=True)
    frames, tags_by_type = [], {}
    for lt in tp_data.LABEL_TYPES:
        cached = {s: os.path.join(p["hf_csv"], f"{lt}__{s}.csv") for s in ("train", "test")}
        if all(os.path.exists(c) for c in cached.values()):
            splits = {}
            for s, c in cached.items():
                with open(c, "rb") as fh:
                    raw = fh.read()
                want = cfg["dataset"]["csv_sha256"][f"{lt}/{s}"]
                if tp_data.sha256_bytes(raw) != want:
                    raise SystemExit(f"{c} does not match its pinned sha256; delete it and rerun")
                splits[s] = pd.read_csv(c)
        else:
            print(f"reading {lt} split CSVs from the pinned HF zip ...", flush=True)
            z = tp_data.open_zip(cfg, lt, args.local_zips)
            splits = tp_data.read_split_csvs(z, lt, cfg["dataset"]["csv_sha256"])
            for s, df in splits.items():
                name = [n for n in z.namelist() if n.endswith(f"/csv/{s}.csv")][0]
                with open(cached[s], "wb") as fh:
                    fh.write(z.read(name))
        lab, tags = tp_data.hf_label_frame(splits, lt, cfg["dataset"]["city_to_deployment"])
        frames.append(lab)
        tags_by_type[lt] = tags
    lab = pd.concat(frames, ignore_index=True)
    if args.only_cities:
        print(f"TEST MODE: keeping only {args.only_cities}; leak flags are wrong for a partial table")
        lab = lab[lab["city"].isin(args.only_cities)].reset_index(drop=True)
    pairs = sorted(set(zip(lab["city"], lab["label_type"])))  # only the (city, label type) pairs HF has
    live = tp_data.load_raw_labels(p["raw"], pairs, fetch=args.fetch)
    lab = tp_data.add_leak_flags(tp_data.join_panos(lab, live))
    lab.to_csv(p["labels"], index=False)
    with open(p["tags"], "w") as fh:
        json.dump(tags_by_type, fh, indent=1)
    miss = lab[lab["pano_unknown"]]
    print(f"wrote {p['labels']}: {len(lab)} rows; {len(miss)} without a live pano_id "
          f"({miss['split'].value_counts().to_dict()}): {miss['label_uid'].tolist()[:20]}")
    t = lab[lab["split"] == "test"]
    rep = t.groupby("label_type").agg(test=("label_uid", "size"), pano_unknown=("pano_unknown", "sum"),
                                      leaked_same_type=("pano_in_train_same_type", "sum"),
                                      leaked_any_type=("pano_in_train_any_type", "sum"),
                                      leakfree_same_type=("leakfree_test_same_type", "sum"),
                                      leakfree_any_type=("leakfree_test_any_type", "sum"))
    print(rep.to_string())


# ------------------------------------------------------------------------------------------- sample

def cmd_sample(args):
    """Draw the seeded sample and print the per-tag positive counts it gives."""
    cfg, p = load_config(args.config), paths(args)
    lab, tags = read_labels(p)
    sc = cfg["sampling"]
    pool = args.pool or sc["pool"]
    scope = args.leak_scope or sc["leak_scope"]
    lab["leakfree_test"] = lab[f"leakfree_test_{scope.replace('-', '_')}"]
    lab["leak_scope"] = scope
    samp = tp_data.draw_sample(lab, tags, pool, sc["target_n"], sc["min_pos_per_tag"], sc["seed"], sc["other_ratio"])
    samp.insert(0, "pool", pool)
    samp.to_csv(p["sample"], index=False)
    rel = tp_data.pool_relative_base(lab, pool, sc["other_ratio"])
    counts = tp_data.positive_counts(lab[rel > 0], tags).rename(columns={"n": "pool_n", "positives": "pool_pos"})
    counts = counts.merge(tp_data.positive_counts(samp, tags).rename(columns={"n": "sample_n", "positives": "sample_pos"}),
                          on=["label_type", "tag"], validate="one_to_one")
    counts = counts.merge(tp_data.positive_counts(samp[samp["leakfree_test"]], tags)
                          .rename(columns={"n": "sample_leakfree_n", "positives": "sample_leakfree_pos"}),
                          on=["label_type", "tag"], validate="one_to_one")
    counts.to_csv(os.path.join(p["work"], "sample_counts.csv"), index=False)
    print(f"pool = {pool}; leak scope = {scope}; seed = {sc['seed']}; sampled {len(samp)} crops "
          f"({samp['label_type'].value_counts().to_dict()}); weights {samp['weight'].min():.2f} to {samp['weight'].max():.2f}")
    print(counts.to_string(index=False))
    print(f"wrote {p['sample']} and sample_counts.csv")


# -------------------------------------------------------------------------------------------- crops

def cmd_crops(args):
    """Cut a centred JPEG for every sampled row; appends to the manifest, so an interrupted run resumes."""
    from PIL import Image
    cfg, p = load_config(args.config), paths(args)
    samp, _ = read_sample(p)
    os.makedirs(p["crops"], exist_ok=True)
    done = set()
    if os.path.exists(p["manifest"]):
        m = pd.read_csv(p["manifest"])
        done = {r.label_uid for r in m.itertuples()
                if r.size_px == cfg["crop"]["size_px"] and os.path.exists(os.path.join(p["crops"], r.crop_file))}
    else:
        with open(p["manifest"], "w") as fh:
            fh.write("label_uid,crop_file,image_sha256,pad_frac,src_w,src_h,size_px\n")
    c = cfg["crop"]
    for lt in tp_data.LABEL_TYPES:
        rows = samp[(samp["label_type"] == lt) & ~samp["label_uid"].isin(done)]
        if not len(rows):
            continue
        print(f"{lt}: cutting {len(rows)} crops ...", flush=True)
        z = tp_data.open_zip(cfg, lt, args.local_zips)
        members = {os.path.basename(n): n for n in z.namelist() if n.lower().endswith(".png")}
        for i, row in enumerate(rows.to_dict("records"), 1):
            if row["filename"] not in members:
                raise SystemExit(f"{row['filename']} is listed in the CSV but absent from {lt}.zip")
            img = Image.open(io.BytesIO(z.read(members[row["filename"]])))
            if img.size != (1440, 960):
                print(f"  note: {row['filename']} is {img.size}, not 1440x960")
            crop, pad = tp_data.centered_crop(img, row["normalized_x"], row["normalized_y"], c["size_px"], c["pad_gray"])
            data = tp_data.jpeg_bytes(crop, c["jpeg_quality"])
            name = tp_data.crop_name(row)
            with open(os.path.join(p["crops"], name), "wb") as fh:
                fh.write(data)
            with open(p["manifest"], "a") as fh:
                fh.write(f"{row['label_uid']},{name},{tp_data.sha256_bytes(data)},{pad:.4f},{img.size[0]},{img.size[1]},{c['size_px']}\n")
            if i % 50 == 0:
                print(f"  {i}/{len(rows)}", flush=True)
    print(f"crops in {p['crops']}; manifest {p['manifest']}")


# ---------------------------------------------------------------------------------------- run state

def build_items(cfg, prompts, sample, arm, p, limit=None):
    """Request rows for one arm, in sample order (random within label type), optionally the first
    ``limit`` per label type."""
    psha = tp_gemini.prompt_sha256(prompts)
    rows = []
    for lt, g in sample.groupby("label_type", sort=False):
        g = g.sort_values("u")
        if limit:
            g = g.head(limit)
        for r in g.to_dict("records"):
            rows.append({"label_uid": r["label_uid"], "label_type": lt,
                         "crop_path": os.path.join(p["crops"], r["crop_file"]), "crop_file": r["crop_file"],
                         "image_sha256": r["image_sha256"], "prompt_version": prompts["version"], "prompt_sha256": psha,
                         "fingerprint": tp_gemini.request_fingerprint(cfg, arm, prompts, lt, r["image_sha256"])})
    return rows


def arm_file(p, arm_name):
    return os.path.join(p["responses"], f"{arm_name}.jsonl")


def pending_items(cfg, p, arm, rows, in_flight=()):
    """Drop rows already answered, in a pending batch job, or out of attempts.

    A stored usable answer whose fingerprint differs from the request we would send now means the
    prompt, settings or crop changed inside one run directory. That is refused: frozen prompts get a
    new ``--run`` name instead.
    """
    stored = tp_gemini.read_jsonl(arm_file(p, arm["name"]))
    ok, tries = {}, {}
    for r in stored:
        if r.get("status") == "ok":
            ok[r["label_uid"]] = r["fingerprint"]
        else:
            tries[(r["label_uid"], r.get("fingerprint"))] = tries.get((r["label_uid"], r.get("fingerprint")), 0) + 1
    changed = [r["label_uid"] for r in rows if r["label_uid"] in ok and ok[r["label_uid"]] != r["fingerprint"]]
    if changed:
        raise SystemExit(f"arm {arm['name']}: {len(changed)} stored answers (e.g. {changed[:3]}) were produced by a "
                         f"different prompt, setting or crop than the current one. Prompts are frozen per run "
                         f"directory: use a new --run name.")
    cap = int(cfg["online"]["max_item_attempts"])
    todo = [r for r in rows if r["label_uid"] not in ok and r["label_uid"] not in in_flight
            and tries.get((r["label_uid"], r["fingerprint"]), 0) < cap]
    exhausted = sum(1 for r in rows if r["label_uid"] not in ok and tries.get((r["label_uid"], r["fingerprint"]), 0) >= cap)
    return todo, len(ok), exhausted


def job_states(p):
    """Latest record per batch job from batch_jobs.jsonl, in submission order."""
    latest = {}
    for r in tp_gemini.read_jsonl(p["jobs"]):
        latest[r["job"]] = {**latest.get(r["job"], {}), **r}
    return list(latest.values())


def load_ledger(cfg, p, max_usd):
    """Ledger seeded from every stored response row in the run directory plus uncollected batch jobs."""
    led = tp_gemini.Ledger(max_usd, cfg["budget"].get("arm_max_usd"))
    if os.path.isdir(p["responses"]):
        for fn in sorted(os.listdir(p["responses"])):
            if fn.endswith(".jsonl"):
                for r in tp_gemini.read_jsonl(os.path.join(p["responses"], fn)):
                    led.add_spent(r["arm"], r.get("cost_usd") or 0.0)
    for j in job_states(p):
        if j["state"] != "collected":
            led.add_reserved(j["arm"], j["reserved_usd"])
    return led


def require_paid_ok(cfg, arms, mode):
    """Refuse paid work unless every needed price is set and the credit has not expired."""
    today = dt.datetime.now(dt.timezone.utc).date()
    if today >= dt.date.fromisoformat(cfg["project"]["credit_expires"]):
        raise SystemExit(f"refusing paid calls: the credit expires {cfg['project']['credit_expires']} and today (UTC) "
                         f"is {today}. Anything now bills the university.")
    missing = sorted({a["model"] for a in arms if tp_score.price_of(cfg["prices"], a["model"], mode) is None})
    if missing:
        need = "input, output and batch_factor" if mode == "batch" else "input and output"
        raise SystemExit(f"refusing paid calls: no {need} price in config.toml for {missing}. Read them from "
                         f"https://cloud.google.com/vertex-ai/generative-ai/pricing and fill in [prices].")
    if mode == "batch" and str(cfg["batch"]["gcs_bucket"]).upper() in ("", "TODO"):
        raise SystemExit("batch mode needs [batch].gcs_bucket in config.toml (an existing bucket in the project)")


def write_run_meta(cfg, prompts, p, args):
    """Record what a run directory was produced with; refuse to continue it with a different prompt file."""
    os.makedirs(p["run"], exist_ok=True)
    meta_path = os.path.join(p["run"], "run_meta.json")
    psha = tp_gemini.prompt_sha256(prompts)
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            old = json.load(fh)
        if old["prompt_sha256"] != psha:
            raise SystemExit(f"run '{args.run}' was started with prompt hash {old['prompt_sha256'][:12]}, the prompt "
                             f"file now hashes to {psha[:12]}. Prompts are frozen per run: use a new --run name.")
        return
    with open(meta_path, "w") as fh:
        json.dump({"created": tp_gemini.utcnow(), "prompt_version": prompts["version"], "prompt_sha256": psha,
                   "prompts": prompts, "config": cfg,
                   "note": "Teacher outputs. Training signal only; never calibration or test data."}, fh, indent=1)


def make_clients(cfg, args, p):
    o = cfg["online"]
    throttle = tp_gemini.Throttle(o["min_interval_s"], o["breaker_consecutive_failures"], o["breaker_pause_s"])
    return tp_gemini.Auth(args.gcloud_account), throttle


# ---------------------------------------------------------------------------------------------- run

def cmd_run(args):
    """Send the sample through every selected arm (or, with --dry-run, only build and cost the requests)."""
    cfg, p = load_config(args.config), paths(args)
    prompts = load_prompts(args.prompts)
    sample, tags = read_sample_with_crops(p)
    tp_score.validate_prompts(prompts, tags)
    arms = select_arms(cfg, args.arms)
    if args.dry_run:
        return dry_run(cfg, prompts, sample, arms, p, args)
    require_paid_ok(cfg, arms, args.mode)
    write_run_meta(cfg, prompts, p, args)
    ledger = load_ledger(cfg, p, args.max_usd)
    auth, throttle = make_clients(cfg, args, p)
    print(f"run '{args.run}': ${ledger.total():.2f} already spent or reserved; cap ${args.max_usd:.2f}")
    if args.mode == "batch":
        return run_batch(cfg, prompts, sample, arms, p, args, ledger, auth, throttle)
    for arm in arms:
        price = tp_score.price_of(cfg["prices"], arm["model"], "online")
        todo, n_ok, exhausted = pending_items(cfg, p, arm, build_items(cfg, prompts, sample, arm, p, args.limit),
                                              in_flight_uids(p, arm["name"]))
        print(f"[{arm['name']}] {n_ok} done, {len(todo)} to send, {exhausted} out of attempts", flush=True)
        if not todo:
            continue
        try:
            c = tp_gemini.run_online(cfg, arm, Work(todo, prompts), price, ledger, auth, throttle,
                                     arm_file(p, arm["name"]), p["errors"])
        except tp_gemini.Abort as e:
            c = {"aborted": str(e)}
        print(f"[{arm['name']}] {c}; run total ${ledger.total():.2f}", flush=True)
        if c.get("aborted"):
            raise SystemExit(f"stopped: {c['aborted']}. Stored responses are kept; rerun the same command to resume.")
        if c.get("budget_stop") and ledger.total() + tp_gemini.worst_case_usd(cfg, price, arm=arm) > args.max_usd:
            raise SystemExit(f"stopped cleanly at the spend cap (${ledger.total():.2f} of ${args.max_usd:.2f}).")
        if c.get("budget_stop"):
            print(f"[{arm['name']}] reached its arm cap (${cfg['budget']['arm_max_usd']}); moving on")
    print(f"done. run total ${ledger.total():.2f}")


def dry_run(cfg, prompts, sample, arms, p, args):
    """Build every request body for every arm, check it, and estimate tokens and cost. No network, no auth."""
    out, examples = [], {}
    for arm in arms:
        rows = build_items(cfg, prompts, sample, arm, p, args.limit)
        nbytes, text_chars = 0, 0
        for r in rows:
            with open(r["crop_path"], "rb") as fh:
                body = tp_gemini.build_request(cfg, arm, prompts, r["label_type"], tp_gemini.inline_part(fh.read()))
            nbytes += len(json.dumps(body))
            text_chars += len(body["contents"][0]["parts"][1]["text"]) + len(prompts["system"])
            key = f"{arm['name']}/{r['label_type']}"
            if key not in examples:
                ex = json.loads(json.dumps(body))
                ex["contents"][0]["parts"][0]["inlineData"]["data"] = "<base64 JPEG elided>"
                examples[key] = ex
        e = cfg["estimates"]
        think = arm.get("est_thinking_tokens", e["thinking_tokens"][arm["thinking_level"]])  # same rule as estimate_usd
        rec = {"arm": arm["name"], "model": arm["model"], "thinking_level": arm["thinking_level"], "requests": len(rows),
               "request_mb": round(nbytes / 1e6, 1), "text_tokens_chars_div_4": int(text_chars / 4 / max(1, len(rows))),
               "assumed_prompt_tokens": e["prompt_tokens_per_request"],
               "assumed_output_tokens": e["candidate_tokens_per_request"], "assumed_thinking_tokens": think}
        for mode in ("online", "batch"):
            price = tp_score.price_of(cfg["prices"], arm["model"], mode)
            rec[f"est_usd_{mode}"] = None if price is None else round(len(rows) * tp_gemini.estimate_usd(cfg, arm, price), 2)
            rec[f"worst_usd_{mode}"] = None if price is None else round(len(rows) * tp_gemini.worst_case_usd(cfg, price, arm=arm), 2)
        out.append(rec)
    os.makedirs(p["run"], exist_ok=True)
    with open(os.path.join(p["run"], "dry_run.json"), "w") as fh:
        json.dump({"prompt_sha256": tp_gemini.prompt_sha256(prompts), "arms": out, "example_requests": examples}, fh, indent=1)
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    if df["est_usd_online"].isna().any():
        print("\nPRICES MISSING: cost columns are empty for models without [prices] in config.toml. "
              "Token columns are ASSUMPTIONS from [estimates], not measurements.")
    else:
        print(f"\nestimated total online ${df['est_usd_online'].sum():.2f}; worst case ${df['worst_usd_online'].sum():.2f} "
              f"(cap ${args.max_usd:.2f}). Token figures are ASSUMPTIONS from [estimates].")
    print(f"wrote {os.path.join(p['run'], 'dry_run.json')} (one example request per arm and label type)")


# -------------------------------------------------------------------------------------------- batch

def upload_index_path(p):
    return os.path.join(p["work"], "gcs_uploads.jsonl")


def fresh_uploads(cfg, p, now=None):
    """Object names uploaded recently enough that the bucket's lifecycle rule has not deleted them.

    The bucket deletes objects ``[batch].object_ttl_days`` after upload, so an index entry older than
    that minus a day is treated as gone and the crop is uploaded again.
    """
    ttl = float(cfg["batch"].get("object_ttl_days", 7)) - 1.0
    now = now or dt.datetime.now(dt.timezone.utc)
    out = set()
    for r in tp_gemini.read_jsonl(upload_index_path(p)):
        if r.get("bucket") == cfg["batch"]["gcs_bucket"] and \
                (now - dt.datetime.fromisoformat(r["ts"])).total_seconds() < ttl * 86400:
            out.add(r["name"])
    return out


def upload_crops(cfg, rows, auth, throttle, p):
    """Upload crops to GCS under content-addressed names; returns ``{label_uid: gs:// uri}``.

    Uploads run on ``[batch].upload_workers`` threads. Each finished upload is appended to
    ``work/gcs_uploads.jsonl``, so the second arm, or a rerun, skips crops already in the bucket.

    They are paced by their own throttle (``[batch].upload_min_interval_s``), not the run's
    ``[online]`` one: that limit is for Gemini calls, and at 0.25 s it held 16 upload workers to
    4 crops/s. ``throttle`` still supplies the stop flag for Ctrl+C.
    """
    from concurrent.futures import ThreadPoolExecutor
    o = cfg["online"]
    up = tp_gemini.Throttle(float(cfg["batch"].get("upload_min_interval_s", 0.01)),
                            o["breaker_consecutive_failures"], o["breaker_pause_s"])
    up.stop = throttle.stop
    b = cfg["batch"]["gcs_bucket"]
    names = {r["label_uid"]: f"{cfg['batch']['gcs_prefix']}/crops/{r['image_sha256'][:16]}__{r['crop_file']}" for r in rows}
    uris = {u: f"gs://{b}/{n}" for u, n in names.items()}
    have = fresh_uploads(cfg, p)
    todo = [r for r in rows if names[r["label_uid"]] not in have]
    if len(todo) < len(rows):
        print(f"  {len(rows) - len(todo)} crops already in the bucket (gcs_uploads.jsonl); uploading {len(todo)}", flush=True)

    def one(r):
        with open(r["crop_path"], "rb") as fh:
            tp_gemini.gcs_upload(cfg, auth, up, names[r["label_uid"]], fh.read(), "image/jpeg", if_absent=True)
        tp_gemini.append_jsonl(upload_index_path(p), {"name": names[r["label_uid"]], "bucket": b, "ts": tp_gemini.utcnow()})

    with ThreadPoolExecutor(max_workers=int(cfg["batch"].get("upload_workers", 16))) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 1000 == 0:
                print(f"  uploaded {i}/{len(todo)} crops", flush=True)
    return uris


def submit_arm_batch(cfg, prompts, arm, todo, p, args, ledger, auth, throttle):
    """Reserve the worst case for one arm's batch, upload, create the job, and record it. Returns the
    job record, or ``None`` if the reservation was refused."""
    if tp_gemini.batch_submit_closed(cfg):
        print(f"[{arm['name']}] NOT submitted: batch submissions closed after {cfg['batch'].get('last_submit_date')} (UTC), "
              f"because a job can finish and bill after the credit expires {cfg['project']['credit_expires']}.")
        return None
    price = tp_score.price_of(cfg["prices"], arm["model"], "batch")
    reserve = len(todo) * tp_gemini.worst_case_usd(cfg, price, arm=arm)
    if not ledger.reserve(arm["name"], reserve):
        print(f"[{arm['name']}] NOT submitted: worst case ${reserve:.2f} for {len(todo)} requests does not fit under "
              f"the caps (run total ${ledger.total():.2f} of ${args.max_usd:.2f}; arm cap {cfg['budget'].get('arm_max_usd')}). "
              f"Use --limit, lower max_output_tokens, or raise the caps.")
        return None
    try:
        uris = upload_crops(cfg, todo, auth, throttle, p)
        job, out_prefix = tp_gemini.submit_batch(cfg, arm, Work(todo, prompts), uris, auth, throttle, args.run,
                                                 errlog=lambda r: tp_gemini.append_jsonl(p["errors"], {"arm": arm["name"], **r}))
    except TimeoutError:
        # The create call failed in a way that can follow a created job (timeout, 5xx, dropped
        # connection, unreadable reply). Keep the reservation on
        # disk, so that later runs still count it, and leave the decision to a person.
        name = f"unconfirmed/{arm['name']}/{tp_gemini.utcnow()}"
        tp_gemini.append_jsonl(p["jobs"], {"job": name, "arm": arm["name"], "model": arm["model"], "state": "unconfirmed",
                                           "submitted": tp_gemini.utcnow(), "n": len(todo), "reserved_usd": reserve,
                                           "output_prefix": None, "uris": {}})
        raise SystemExit(f"[{arm['name']}] creating the batch job got no clear answer, so a job may or may not exist. ${reserve:.2f} "
                         f"stays reserved under '{name}'. Look in the Cloud console (Vertex AI, Batch predictions, project "
                         f"{cfg['project']['project']}). If no job exists, append "
                         f'{{"job": "{name}", "state": "collected"}} to batch_jobs.jsonl to release the reservation.')
    except BaseException:
        ledger.settle(arm["name"], reserve, 0.0)
        raise
    rec = {"job": job["name"], "arm": arm["name"], "model": arm["model"], "state": job.get("state", "submitted"),
           "submitted": tp_gemini.utcnow(), "n": len(todo), "reserved_usd": reserve, "output_prefix": out_prefix,
           "uris": {uri: uid for uid, uri in uris.items()}}
    tp_gemini.append_jsonl(p["jobs"], rec)
    print(f"[{arm['name']}] submitted {job['name']} ({len(todo)} requests, ${reserve:.2f} reserved)", flush=True)
    return rec


def in_flight_uids(p, arm_name):
    return {uid for j in job_states(p) if j["arm"] == arm_name and j["state"] != "collected" for uid in j["uris"].values()}


def run_batch(cfg, prompts, sample, arms, p, args, ledger, auth, throttle):
    for arm in arms:
        todo, n_ok, exhausted = pending_items(cfg, p, arm, build_items(cfg, prompts, sample, arm, p, args.limit),
                                              in_flight_uids(p, arm["name"]))
        print(f"[{arm['name']}] {n_ok} done, {len(todo)} to submit, {exhausted} out of attempts", flush=True)
        if not todo:
            continue
        ok, why = tp_gemini.batch_brake(cfg, tp_gemini.read_jsonl(arm_file(p, arm["name"])), arm)
        if not ok:
            print(f"[{arm['name']}] NOT submitted (batch brake): {why}.", flush=True)
            continue
        print(f"[{arm['name']}] batch brake passed: {why}", flush=True)
        if args.chunk and len(todo) > args.chunk:
            print(f"[{arm['name']}] submitting the first {args.chunk} of {len(todo)} (--chunk); rerun for the rest", flush=True)
            todo = todo[:args.chunk]
        submit_arm_batch(cfg, prompts, arm, todo, p, args, ledger, auth, throttle)
    if args.no_wait:
        print("jobs submitted; run `collect` later to fetch the results")
        return
    wait_and_collect(cfg, prompts, sample, p, args, auth, throttle)


def collect_job(cfg, prompts, sample, p, j, job, auth, throttle):
    """Download a finished job's output lines and append one response row per line. Idempotent."""
    arm = next(a for a in cfg["arms"] if a["name"] == j["arm"])
    price = tp_score.price_of(cfg["prices"], arm["model"], "batch")
    items = {r["label_uid"]: r for r in build_items(cfg, prompts, sample, arm, p)}
    keys = {lt: [q["key"] for q in s["questions"]] for lt, s in prompts["label_types"].items()}
    have = {r["label_uid"] for r in tp_gemini.read_jsonl(arm_file(p, arm["name"])) if r.get("batch_job") == j["job"]}
    n_rows = n_err = n_over = 0
    cost = 0.0
    worst = tp_gemini.worst_case_usd(cfg, price, arm=arm)
    for name in tp_gemini.gcs_list(cfg, auth, throttle, j["output_prefix"]):
        if not name.endswith(".jsonl"):
            continue
        for line in tp_gemini.gcs_download(cfg, auth, throttle, name).decode("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = tp_gemini.batch_output_uid(rec, j["uris"])
            resp = rec.get("response")
            if uid is None or uid not in items or not isinstance(resp, dict) or not resp:
                n_err += 1
                tp_gemini.append_jsonl(p["errors"], {"arm": arm["name"], "ts": tp_gemini.utcnow(), "job": j["job"],
                                                     "label_uid": uid, "reason": "batch_line_without_response",
                                                     "body": str(rec.get("status"))[:300]})
                continue
            if uid in have:
                continue
            row = tp_gemini.make_row(arm, items[uid], "batch", resp, price, keys[items[uid]["label_type"]], job=j["job"])
            tp_gemini.append_jsonl(arm_file(p, arm["name"]), row)
            have.add(uid)
            n_rows += 1
            cost += row["cost_usd"]
            n_over += row["cost_usd"] > worst
    tp_gemini.append_jsonl(p["jobs"], {"job": j["job"], "state": "collected", "final_state": job.get("state"),
                                       "collected": tp_gemini.utcnow(), "rows": n_rows, "line_errors": n_err,
                                       "actual_usd": cost, "over_worst_case": n_over})
    print(f"[{arm['name']}] {j['job']} {job.get('state')}: {n_rows} responses, {n_err} lines without one, ${cost:.2f}")
    if n_over or cost > j.get("reserved_usd", float("inf")):
        print(f"WARNING [{arm['name']}]: {n_over} responses cost more than the per-request worst case ${worst:.4f}; job "
              f"total ${cost:.2f} against ${j.get('reserved_usd', 0):.2f} reserved. Do not submit more batch jobs for "
              f"this arm; check `status` against the cap.")
    return {"state": job.get("state"), "rows": n_rows, "line_errors": n_err, "actual_usd": cost,
            "error": (job.get("error") or {}).get("message")}


def wait_and_collect(cfg, prompts, sample, p, args, auth, throttle, only_jobs=None):
    """Poll uncollected jobs (one GET per job per poll interval) and collect each when it ends."""
    results = {}
    deadline = time.time() + args.wait_minutes * 60
    while True:
        pending = [j for j in job_states(p) if j["state"] not in ("collected", "unconfirmed")
                   and (only_jobs is None or j["job"] in only_jobs)]
        if not pending:
            return results
        for j in pending:
            _, job = tp_gemini.http_json("GET", tp_gemini.batch_jobs_url(cfg, j["job"]), auth, throttle, cfg["online"],
                                         project=cfg["project"]["project"])
            print(f"  {j['arm']}: {job.get('state')}", flush=True)
            if job.get("state") in tp_gemini.TERMINAL_JOB_STATES:
                results[j["job"]] = collect_job(cfg, prompts, sample, p, j, job, auth, throttle)
        if time.time() > deadline:
            print(f"still waiting after {args.wait_minutes} min; reservations stay in place. Run `collect` to resume.")
            return results
        if any(j["job"] not in results for j in pending):
            time.sleep(cfg["batch"]["poll_interval_s"])


def cmd_collect(args):
    cfg, p = load_config(args.config), paths(args)
    prompts = load_prompts(args.prompts)
    sample, _ = read_sample_with_crops(p)
    auth, throttle = make_clients(cfg, args, p)
    wait_and_collect(cfg, prompts, sample, p, args, auth, throttle)


def cmd_batch_check(args):
    """Step 1 of the pipeline: submit a tiny batch job per model and report whether batch works.

    The responses it gets are ordinary rows of the model's first arm, so nothing paid for is wasted.
    """
    cfg, p = load_config(args.config), paths(args)
    prompts = load_prompts(args.prompts)
    sample, tags = read_sample_with_crops(p)
    tp_score.validate_prompts(prompts, tags)
    first = {}
    for a in select_arms(cfg, args.arms):
        first.setdefault(a["model"], a)
    arms = list(first.values())
    require_paid_ok(cfg, arms, "batch")
    write_run_meta(cfg, prompts, p, args)
    ledger = load_ledger(cfg, p, args.max_usd)
    auth, throttle = make_clients(cfg, args, p)
    n = int(cfg["batch"]["check_n_per_model"])
    per_type = -(-n // len(tp_data.LABEL_TYPES))
    report, jobs = {}, {}
    for arm in arms:
        rows = build_items(cfg, prompts, sample, arm, p, per_type)
        todo, _, _ = pending_items(cfg, p, arm, rows, in_flight_uids(p, arm["name"]))
        todo = todo[:n]
        if not todo:
            report[arm["model"]] = {"submitted": False, "note": "nothing left to send for this arm"}
            continue
        try:
            rec = submit_arm_batch(cfg, prompts, arm, todo, p, args, ledger, auth, throttle)
            if rec is None:
                report[arm["model"]] = {"submitted": False, "note": "not submitted: spend guard or batch submission cutoff (see output above)"}
            else:
                jobs[rec["job"]] = arm["model"]
                report[arm["model"]] = {"submitted": True, "arm": arm["name"], "job": rec["job"], "n": len(todo)}
        except (tp_gemini.Abort, IOError, TimeoutError) as e:
            report[arm["model"]] = {"submitted": False, "error": str(e)[:500]}
            print(f"[{arm['name']}] batch job was NOT accepted: {str(e)[:300]}")
    if jobs:
        res = wait_and_collect(cfg, prompts, sample, p, args, auth, throttle, only_jobs=set(jobs))
        for job, model in jobs.items():
            report[model].update(res.get(job, {"state": "still running; run `collect` later"}))
    for model, r in report.items():
        r["batch_works"] = bool(r.get("submitted") and r.get("state") == "JOB_STATE_SUCCEEDED" and r.get("rows", 0) > 0)
    out = os.path.join(p["run"], "batch_check.json")
    with open(out, "w") as fh:
        json.dump({"checked": tp_gemini.utcnow(), "location": cfg["batch"]["location"], "models": report}, fh, indent=1)
    print(json.dumps(report, indent=1))
    print(f"wrote {out}. Use --mode batch only for models with batch_works = true; otherwise --mode online.")


def cmd_status(args):
    cfg, p = load_config(args.config), paths(args)
    led = load_ledger(cfg, p, args.max_usd)
    for arm in sorted(set(led.spent) | set(led.reserved)):
        rows = tp_gemini.read_jsonl(arm_file(p, arm))
        st = pd.Series([r.get("status") for r in rows]).value_counts().to_dict() if rows else {}
        print(f"{arm:16s} spent ${led.spent.get(arm, 0):8.2f}  reserved ${led.reserved.get(arm, 0):8.2f}  {st}")
    print(f"total ${led.total():.2f} of cap ${args.max_usd:.2f}")
    for j in job_states(p):
        print(f"  job {j['job']} [{j['arm']}] {j['state']}")


# -------------------------------------------------------------------------------------------- score

def latest_ok(rows, prompt_sha):
    """Last usable answer per ``label_uid`` among rows produced by the current prompt file."""
    out = {}
    for r in rows:
        if r.get("status") == "ok" and r.get("prompt_sha256") == prompt_sha:
            out[r["label_uid"]] = r
    return out


def cmd_score(args):
    """Score every arm against gold and write per_tag.csv, cost.csv, cost_by_type.csv and summary.md."""
    cfg, p = load_config(args.config), paths(args)
    prompts = load_prompts(args.prompts)
    sample, tags = read_sample(p)
    tp_score.validate_prompts(prompts, tags)
    psha = tp_gemini.prompt_sha256(prompts)
    sc, gold_cfg = cfg["scoring"], cfg.get("gold", {})
    sample = sample.set_index("label_uid", drop=False)
    clusters_all = sample["pano_id"].astype(object).where(sample["pano_id"].notna(), sample["label_uid"])
    tag_rows, cost_rows, type_rows, review = [], [], [], []
    disagree = {}  # (label_uid, tag) -> teacher said present, gold says 0: candidates for expert review
    for arm in cfg["arms"]:
        rows = tp_gemini.read_jsonl(arm_file(p, arm["name"]))
        if not rows:
            continue
        ok = latest_ok(rows, psha)
        unknown = set(ok) - set(sample.index)
        if unknown:
            raise SystemExit(f"{arm['name']}: {len(unknown)} responses are for label_uids not in sample.csv "
                             f"(e.g. {sorted(unknown)[:3]}); the sample was redrawn after the run started")
        for mode, mrows in pd.DataFrame([{"mode": r.get("mode"), "r": r} for r in rows]).groupby("mode"):
            rr = list(mrows["r"])
            tok = pd.DataFrame([r["tokens"] for r in rr if r.get("tokens")])
            n_ok = sum(1 for r in rr if r.get("status") == "ok")
            total = sum(r.get("cost_usd") or 0.0 for r in rr)
            per_k = total / n_ok * 1000 if n_ok else float("nan")
            cost_rows.append({"arm": arm["name"], "model": arm["model"], "thinking_level": arm["thinking_level"],
                              "mode": mode, "responses": len(rr), "usable": n_ok,
                              "unusable": len(rr) - n_ok, "rows_with_estimated_cost": sum(1 for r in rr if r.get("cost_is_estimate")),
                              "prompt_tok_mean": tok["prompt"].mean() if len(tok) else float("nan"),
                              "output_tok_mean": tok["candidates"].mean() if len(tok) else float("nan"),
                              "thinking_tok_mean": tok["thoughts"].mean() if len(tok) else float("nan"),
                              "thinking_tok_p95": tok["thoughts"].quantile(0.95) if len(tok) else float("nan"),
                              "cost_usd": total, "usd_per_1000_usable": per_k,
                              "projected_usd_full_run": per_k * sc["full_run_crops"] / 1000,
                              "model_versions": sorted({str(r.get("model_version")) for r in rr if r.get("model_version")})})
            for lt, g in pd.DataFrame([{"lt": r["label_type"], "c": r.get("cost_usd") or 0.0, "ok": r.get("status") == "ok",
                                        **(r.get("tokens") or {})} for r in rr]).groupby("lt"):
                type_rows.append({"arm": arm["name"], "mode": mode, "label_type": lt, "responses": len(g),
                                  "usable": int(g["ok"].sum()), "usd_per_1000_usable": g["c"].sum() / max(1, g["ok"].sum()) * 1000,
                                  **{f"{k}_tok_mean": g[k].mean() for k in ("prompt", "candidates", "thoughts") if k in g}})
        for lt, spec in prompts["label_types"].items():
            s = sample[sample["label_type"] == lt]
            if not len(s):
                continue
            preds = {uid: tp_score.tag_predictions(ok[uid]["answers"], spec["questions"]) for uid in s.index if uid in ok}
            visible = {uid: ok[uid]["answers"].get("target_visible") == "present" for uid in s.index if uid in ok}
            vis_rate = np.mean(list(visible.values())) if visible else float("nan")
            for tag in tags[lt]:
                gold, status = tp_score.gold_for_tag(s, lt, tag, gold_cfg)
                pred = [preds[uid][tag] if uid in preds else None for uid in s.index]
                # The same scoring restricted to crops where the teacher says it can see the labelled
                # feature: answers about a feature it cannot see are not evidence either way.
                pred_vis = [x if visible.get(uid) else None for uid, x in zip(s.index, pred)]
                for subset, pr in (("all", pred), ("target_visible", pred_vis)):
                    base = {"arm": arm["name"], "model": arm["model"], "thinking_level": arm["thinking_level"],
                            "label_type": lt, "tag": tag, "subset": subset, "gold_status": status,
                            "answered_crops": sum(1 for x in pr if x is not None), "target_visible_rate": vis_rate,
                            "teacher_present": sum(1 for x in pr if x == "present")}
                    if status == "unscored":
                        tag_rows.append(base)
                    else:
                        tag_rows.append({**base, **tp_score.score_tag(gold, pr, s["weight"].values,
                                                                      clusters_all.loc[s.index].values, sc)})
                if status != "unscored":
                    for uid, x, g in zip(s.index, pred, gold):
                        if x == "present" and g == 0:
                            disagree.setdefault((uid, tag), {"label_uid": uid, "label_type": lt, "tag": tag,
                                                             "gold_status": status, "weight": s.loc[uid, "weight"],
                                                             "crop_file": tp_data.crop_name(s.loc[uid]), "arms": []})
                            disagree[(uid, tag)]["arms"].append(arm["name"])
                if status != "ok":
                    for uid, x, g in zip(s.index, pred, gold):
                        if x == "present" and not g == 1:
                            review.append({"arm": arm["name"], "label_uid": uid, "label_type": lt, "tag": tag,
                                           "gold_status": status, "teacher": x, "gold": g})
    if not tag_rows:
        raise SystemExit(f"no responses for prompt hash {psha[:12]} in {p['responses']}")
    os.makedirs(p["score"], exist_ok=True)
    per_tag, cost = pd.DataFrame(tag_rows), pd.DataFrame(cost_rows)
    per_tag.to_csv(os.path.join(p["score"], "per_tag.csv"), index=False)
    cost.to_csv(os.path.join(p["score"], "cost.csv"), index=False)
    pd.DataFrame(type_rows).to_csv(os.path.join(p["score"], "cost_by_type.csv"), index=False)
    pd.DataFrame(review, columns=["arm", "label_uid", "label_type", "tag", "gold_status", "teacher", "gold"]).to_csv(
        os.path.join(p["score"], "review_unscored_tags.csv"), index=False)
    dis = review_disagreements(disagree, sc.get("review_per_tag", 20), cfg["sampling"]["seed"],
                               verdict_store.load_verdicts(verdict_store.verdicts_path(p["work"])))
    dis.to_csv(os.path.join(p["score"], "review_disagreements.csv"), index=False)
    md = summary_markdown(cfg, prompts, psha, sample, per_tag[per_tag["subset"] == "all"], cost, args.run)
    md += visibility_markdown(per_tag, dis)
    with open(os.path.join(p["score"], "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"\nwrote {p['score']}/summary.md, per_tag.csv, cost.csv, cost_by_type.csv, review_unscored_tags.csv, "
          f"review_disagreements.csv")


def review_disagreements(disagree, per_tag, seed, verdicts=None):
    """One row per (crop, tag) where at least one arm said present and the gold says 0.

    A gold 0 means nobody applied the tag, which is not always an expert's "absent", so some of these
    "false positives" may be the teacher being right. ``in_review_sample`` marks up to ``per_tag``
    rows per (label type, tag), chosen by a seeded hash so the pick is reproducible; an expert fills
    ``expert_verdict`` (present / absent / cannot_tell) for those rows, and the share judged present
    says how far the measured precision understates the teacher. ``verdicts`` ({(label_uid, tag): row},
    from review.py's load_verdicts) refills answers already given in review.py, so rescoring keeps them.
    """
    cols = ["label_type", "tag", "label_uid", "crop_file", "gold_status", "n_arms", "arms", "weight",
            "in_review_sample", "expert_verdict", "expert_note"]
    if not disagree:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame(list(disagree.values()))
    d["n_arms"] = d["arms"].map(len)
    d["arms"] = d["arms"].map(lambda a: ";".join(a))
    d["_u"] = [tp_data.stable_uniform(seed, f"{u}|{t}") for u, t in zip(d["label_uid"], d["tag"])]
    d = d.sort_values(["label_type", "tag", "_u"])
    d["in_review_sample"] = d.groupby(["label_type", "tag"]).cumcount() < per_tag
    v = verdicts or {}
    d["expert_verdict"] = [v.get((u, t), {}).get("expert_verdict", "") for u, t in zip(d["label_uid"], d["tag"])]
    d["expert_note"] = [v.get((u, t), {}).get("expert_note", "") for u, t in zip(d["label_uid"], d["tag"])]
    return d[cols].reset_index(drop=True)


def visibility_markdown(per_tag, dis):
    """Summary paragraphs for the target-visible subset and the disagreement review file."""
    L = ["## When the teacher says it cannot see the labelled feature", ""]
    a = per_tag[per_tag["subset"] == "all"].drop_duplicates(["arm", "label_type"])
    for arm, g in a.groupby("arm", sort=False):
        rates = ", ".join(f"{r.label_type} {r.target_visible_rate:.0%}" for r in g.itertuples())
        L.append(f"- `{arm}` says the feature is visible in: {rates}.")
    L += ["", "per_tag.csv has every tag twice: `subset = all` (the tables above) and `subset = target_visible`, "
          "which keeps only crops where the teacher answered `target_visible = present`. A large gap between the "
          "two means the teacher's answers about features it cannot see are dragging its numbers.", "",
          "## Disagreements to review", "",
          f"review_disagreements.csv lists {len(dis)} (crop, tag) pairs where a teacher said present and the gold says 0, "
          f"{int(dis['in_review_sample'].sum()) if len(dis) else 0} of them marked `in_review_sample`. A gold 0 means "
          "nobody applied the tag, not necessarily that an expert ruled it out. Have an expert fill `expert_verdict` for "
          "the marked rows (`python3 teacher_pilot/review.py --run <run>`): the share judged present is how much the "
          "precision above understates the teacher.", ""]
    rev = dis[dis["expert_verdict"].astype(str).isin(["present", "absent", "cannot_tell"])] if len(dis) else dis
    if len(rev):
        L += ["| label type | tag | answered | judged present | absent | can't tell |", "|---|---|---:|---:|---:|---:|"]
        for (lt, tag), g in rev.groupby(["label_type", "tag"]):
            c = g["expert_verdict"].value_counts()
            L.append(f"| {lt} | {tag} | {len(g)} | {c.get('present', 0)} | {c.get('absent', 0)} | {c.get('cannot_tell', 0)} |")
        L.append("")
    return "\n".join(L)


def _f(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def summary_markdown(cfg, prompts, psha, sample, per_tag, cost, run):
    """The Markdown report: cost per arm, then one table per label type with a cell per (tag, arm)."""
    sc = cfg["scoring"]
    L = [f"# Gemini teacher pilot: run `{run}`", "",
         f"Prompt `{prompts['version']}` (sha256 `{psha[:12]}`). Sample: {len(sample)} crops, pool "
         f"`{sample['pool'].iloc[0]}`, {int(sample['leakfree_test'].sum())} of them leak-free test. "
         f"Teacher outputs are training signal only; they are never calibration or test data.", "",
         "## Cost and tokens per arm", "",
         "| arm | mode | usable / responses | prompt tok | output tok | thinking tok (mean, p95) | $ spent | $ per 1,000 crops | "
         f"$ for {sc['full_run_crops']:,} crops |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in cost.to_dict("records"):
        L.append(f"| {r['arm']} | {r['mode']} | {r['usable']} / {r['responses']} | {_f(r['prompt_tok_mean'], 0)} | "
                 f"{_f(r['output_tok_mean'], 0)} | {_f(r['thinking_tok_mean'], 0)}, {_f(r['thinking_tok_p95'], 0)} | "
                 f"{_f(r['cost_usd'])} | {_f(r['usd_per_1000_usable'])} | {_f(r['projected_usd_full_run'], 0)} |")
    L += ["", "Cost per 1,000 divides everything the arm spent (unusable responses included) by its usable responses. "
          "The projection scales that by crop count only; it ignores the label-type mix of the full datasets "
          "(see cost_by_type.csv).", ""]
    scored = per_tag[per_tag["gold_status"] != "unscored"] if "add_clears_bar" in per_tag else per_tag.iloc[0:0]
    if len(scored):
        L += ["## Tags clearing the deployment bar", "",
              f"ADD bar: weighted precision >= {sc['target_precision']} and Wilson 95% lower bound >= "
              f"max({sc['target_precision_lower_bound']}, base rate + {sc['min_lift_over_prior']}), as in "
              "`notebooks/analyze_thresholds.py`.", "", "| arm | tags scored | clear ADD bar | clear REMOVE bar | mean coverage |",
              "|---|---:|---:|---:|---:|"]
        for arm, g in scored.groupby("arm", sort=False):
            L.append(f"| {arm} | {len(g)} | {int(g['add_clears_bar'].fillna(False).sum())} | "
                     f"{int(g['remove_clears_bar'].fillna(False).sum())} | {_f(g['coverage'].mean())} |")
        L.append("")
    arms = list(per_tag["arm"].unique())
    for lt in prompts["label_types"]:
        t = per_tag[per_tag["label_type"] == lt]
        if not len(t):
            continue
        L += [f"## {lt}", "", "Cell: weighted precision [Wilson lower bound] / recall / coverage, **bold** if the ADD bar is "
              "cleared. `n+` is gold positives among answered crops.", "",
              "| tag | gold | n+ | base rate | " + " | ".join(arms) + " |", "|---|---|---:|---:|" + "---|" * len(arms)]
        for tag, g in t.groupby("tag", sort=False):
            g = g.set_index("arm")
            first = g.iloc[0]
            cells = []
            for a in arms:
                if a not in g.index:
                    cells.append("")
                elif g.loc[a, "gold_status"] == "unscored":
                    cells.append(f"said present {int(g.loc[a, 'teacher_present'])}x")
                elif not g.loc[a].get("add_n_fired", 0) > 0:
                    cells.append(f"never fired / R {_f(g.loc[a].get('recall'))} / C {_f(g.loc[a].get('coverage'))}")
                else:
                    r = g.loc[a]
                    c = f"{_f(r['add_precision'])} [{_f(r['add_wilson_lb'])}] / R {_f(r['recall'])} / C {_f(r['coverage'])}"
                    cells.append(f"**{c}**" if r["add_clears_bar"] is True or r["add_clears_bar"] == 1 else c)
            L.append(f"| {tag} | {first['gold_status']} | {'' if pd.isna(first.get('positives')) else int(first['positives'])} | "
                     f"{_f(first.get('base_rate'), 3)} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Reading these numbers", "",
          "- Precision is weighted by 1 / inclusion probability, because the sample takes rare-tag positives on purpose. "
          "`add_precision_raw` in per_tag.csv is the unweighted figure and is biased upward for oversampled tags.",
          "- The Wilson bound uses Kish's effective n of the fired crops; `add_boot_lo` / `add_boot_hi` in per_tag.csv "
          "are a 95% bootstrap interval resampling whole panoramas.",
          "- `late` tags were added to the menu after some labels were made, so some gold 0s are really unknown and "
          "precision is a lower bound. `unscored` tags have no usable gold; their teacher positives are in "
          "review_unscored_tags.csv for an expert to check.",
          "- \"cannot_tell\" counts against coverage and recall, never against precision.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--prompts", default=os.path.join(HERE, "prompts_v1.json"))
    ap.add_argument("--work", default=os.path.join(HERE, "work"), help="data and run directory (git-ignored)")
    ap.add_argument("--run", default="pilot1", help="run name; one frozen prompt file per run")
    ap.add_argument("--max-usd", type=float, default=None, help="hard spend cap for the run directory (default: config)")
    ap.add_argument("--gcloud-account", default=None,
                    help="use `gcloud auth print-access-token --account=...` instead of Application Default Credentials")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("labels", help="HF CSVs + rawLabels -> labels.csv (free)")
    s.add_argument("--fetch", action="store_true", help="pull missing rawLabels CSVs from the public API (one request per city and label type, sequential)")
    s.add_argument("--local-zips", default=None, help="directory holding <Type>.zip, to avoid range requests")
    s.add_argument("--only-cities", nargs="*", default=None, help="TESTING ONLY: restrict to these deployment ids")
    s.set_defaults(fn=cmd_labels)

    s = sub.add_parser("sample", help="draw the seeded sample (free)")
    s.add_argument("--pool", choices=["leakfree-test", "test", "all"], default=None)
    s.add_argument("--leak-scope", choices=["same-type", "any-type"], default=None,
                   help="what counts as a leaked panorama (default: config)")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("crops", help="cut the sampled crops (free)")
    s.add_argument("--local-zips", default=None)
    s.set_defaults(fn=cmd_crops)

    def run_args(s):
        s.add_argument("--arms", nargs="*", default=None, help="arm names (default: all in config order)")
        s.add_argument("--wait-minutes", type=float, default=240, help="how long to poll batch jobs before giving up")

    s = sub.add_parser("run", help="send the sample to the arms (paid unless --dry-run)")
    run_args(s)
    s.add_argument("--mode", choices=["online", "batch"], default="online")
    s.add_argument("--dry-run", action="store_true", help="build every request and estimate cost; no network")
    s.add_argument("--limit", type=int, default=None, help="only the first N crops per label type (a random subset)")
    s.add_argument("--no-wait", action="store_true", help="batch: submit and exit; fetch later with `collect`")
    s.add_argument("--chunk", type=int, default=None,
                   help="batch: submit at most N requests per arm per call, so each job's worst-case reservation "
                        "fits under the caps; rerun to submit the next chunk")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("batch-check", help="tiny batch job per model: does batch work? (paid, cents)")
    run_args(s)
    s.set_defaults(fn=cmd_batch_check)

    s = sub.add_parser("collect", help="poll and collect submitted batch jobs")
    run_args(s)
    s.set_defaults(fn=cmd_collect)

    s = sub.add_parser("status", help="spend and response counts so far (free)")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("score", help="per-tag precision, recall, coverage and cost (free)")
    s.set_defaults(fn=cmd_score)

    args = ap.parse_args(argv)
    if args.max_usd is None:
        args.max_usd = float(load_config(args.config)["budget"]["max_usd"])
    args.fn(args)


if __name__ == "__main__":
    main()
