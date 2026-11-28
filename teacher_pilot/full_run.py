# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pillow", "requests", "google-auth"]
# ///
"""Prepare the full teacher run: every crop of both published HF datasets, ready for ``pilot.py run``.

The pilot measured a sample. This builds the whole population as a "sample" with weight 1 in its
own work directory (default ``teacher_pilot/work/full``), so ``pilot.py``'s tested run, batch, spend
guard and collect code runs it unchanged:

    uv run teacher_pilot/full_run.py population --fetch   # both datasets -> work/full/sample.csv (free)
    uv run teacher_pilot/full_run.py crops --workers 16   # cut every crop, resumable (free, ~2.5 h, ~20 GB)
    uv run teacher_pilot/pilot.py --config teacher_pilot/config_full.toml --work teacher_pilot/work/full \\
        --run full1 run --dry-run                         # requests and cost estimate (free)

Datasets:

- **validated** (Dataset 1, the pilot's): 24,008 labels with expert-validated tags, split train/test.
  Its rows come from the pilot's ``work/labels.csv``, leak flags included.
- **unvalidated** (Dataset 2): 87,495 labels with a crowd "agree" vote on the label and unvalidated
  tags, train only. Its CurbRamp and SurfaceProblem zips are split archives (``tp_data.SpannedZip``).

A label in both is one row (``in_validated`` and ``in_unvalidated`` both true), cut from the validated
zip. Validated gold tags are ``tag:<name>``; unvalidated crowd tags are ``crowd:<name>``, so the two are
never confused.

**Leaks.** A student evaluated on the validated test split must not train on a teacher label for a crop
whose panorama is in that test split. ``pano_in_val_test_same_type`` / ``_any_type`` flag every row whose
panorama carries a validated test label (of the same type / of any type); ``train_ok_same_type`` /
``train_ok_any_type`` are the rows safe to train on under each scope (known panorama, not a test row, not
a test panorama). label_id is per city: every key here is ``label_uid`` (``city:label_id``).
"""
import argparse
import io
import json
import os
import sys
import threading
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot  # noqa: E402
import tp_data  # noqa: E402

VALIDATED_COLS = ("filename", "normalized_x", "normalized_y")
#: Columns of an unvalidated CSV that are not tags; the tags follow ``validated_by``.
UNVALIDATED_FRONT = ("filename", "normalized_x", "normalized_y", "start_time", "end_time",
                     "label_type_validation", "is_validated_tags", "validated_by")


# --------------------------------------------------------------------------------------- population

def unvalidated_frame(df, label_type, city_to_deployment):
    """One label type's unvalidated CSV as a keyed frame with ``crowd:<tag>`` columns.

    >>> df = pd.DataFrame({"filename": ["gsv-walla_walla-7-Obstacle.png"], "normalized_x": [.5], "normalized_y": [.5],
    ...     "start_time": [0], "end_time": [0], "label_type_validation": ["agree"], "is_validated_tags": [False],
    ...     "validated_by": ["default_user"], "pole": [1]})
    >>> unvalidated_frame(df, "Obstacle", {"walla-walla": "walla-walla"})[0][["label_uid", "crowd:pole"]].to_dict("records")
    [{'label_uid': 'walla-walla:7', 'crowd:pole': 1}]
    """
    cols = list(df.columns)
    if tuple(cols[:len(UNVALIDATED_FRONT)]) != UNVALIDATED_FRONT:
        raise RuntimeError(f"{label_type}: unexpected unvalidated CSV columns {cols[:10]}")
    tags = cols[len(UNVALIDATED_FRONT):]
    vals = set(np.unique(df[tags].values))
    if not vals <= {0, 1}:
        raise RuntimeError(f"{label_type}: unvalidated tag cells are not all 0/1: {sorted(vals)[:5]}")
    parsed = [tp_data.parse_filename(f) for f in df["filename"]]
    if {p[2] for p in parsed} - {label_type}:
        raise RuntimeError(f"{label_type}: unvalidated CSV lists other label types")
    unknown = {p[0] for p in parsed} - set(city_to_deployment)
    if unknown:
        raise RuntimeError(f"unmapped HF city tokens: {sorted(unknown)}; add them to [dataset.city_to_deployment]")
    out = df[list(VALIDATED_COLS)].copy()
    out.insert(0, "label_type", label_type)
    out.insert(1, "city", [city_to_deployment[p[0]] for p in parsed])
    out.insert(2, "label_id", [p[1] for p in parsed])
    out.insert(3, "label_uid", tp_data.make_label_uid(out["city"], out["label_id"]))
    out["crowd_label_vote"] = df["label_type_validation"].values
    for t in tags:
        out[f"crowd:{t}"] = df[t].values
    if not out["label_uid"].is_unique:
        raise RuntimeError(f"{label_type}: duplicate label_uid in the unvalidated CSV")
    return out, tags


def read_unvalidated(cfg, cache_dir):
    """All four unvalidated CSVs (cached locally after the first read) as one frame, plus tags by type."""
    os.makedirs(cache_dir, exist_ok=True)
    frames, tags = [], {}
    for lt in tp_data.LABEL_TYPES:
        path = os.path.join(cache_dir, f"{lt}__train.csv")
        if not os.path.exists(path):
            print(f"reading the unvalidated {lt} CSV from HF ...", flush=True)
            z = tp_data.open_unvalidated_zip(cfg, lt)
            names = [n for n in z.namelist() if n.endswith("/csv/train.csv")]
            if len(names) != 1:
                raise RuntimeError(f"{lt}: expected one csv/train.csv in the unvalidated zip, found {names}")
            with open(path + ".part", "wb") as fh:
                fh.write(z.read(names[0]))
            os.replace(path + ".part", path)
        f, t = unvalidated_frame(pd.read_csv(path), lt, cfg["dataset"]["city_to_deployment"])
        frames.append(f)
        tags[lt] = t
    return pd.concat(frames, ignore_index=True), tags


def build_population(val, unval, live, seed):
    """Merge the validated rows (from labels.csv) and the unvalidated rows into one keyed table.

    ``val`` already carries pano_id and the pilot's leak flags. Unvalidated-only rows get their
    pano_id from ``live`` (rawLabels). Returns the table and a dict of counts for the report.
    """
    assert val["label_uid"].is_unique and unval["label_uid"].is_unique
    both = set(val["label_uid"]) & set(unval["label_uid"])
    u = unval.set_index("label_uid")
    v = val.set_index("label_uid")
    # A label in both datasets must point at the same place, or the two crops would differ.
    common = sorted(both)
    dx = (v.loc[common, "normalized_x"] - u.loc[common, "normalized_x"]).abs()
    dy = (v.loc[common, "normalized_y"] - u.loc[common, "normalized_y"]).abs()
    coord_mismatch = int(((dx > 1e-6) | (dy > 1e-6)).sum())

    vrows = val.copy()
    vrows["in_validated"], vrows["in_unvalidated"] = True, vrows["label_uid"].isin(both)
    vrows["source"] = "validated"
    crowd_cols = [c for c in unval.columns if c.startswith("crowd")]
    vrows = vrows.merge(unval[["label_uid"] + crowd_cols], on="label_uid", how="left", validate="one_to_one")

    urows = unval[~unval["label_uid"].isin(both)].copy()
    urows["split"] = "unvalidated"
    urows["in_validated"], urows["in_unvalidated"], urows["source"] = False, True, "unvalidated"
    urows = tp_data.join_panos(urows, live)
    urows["pano_unknown"] = urows["pano_id"].isna()

    pop = pd.concat([vrows, urows], ignore_index=True)
    assert pop["label_uid"].is_unique, "population: duplicate label_uid after the merge"

    test = pop[(pop["split"] == "test") & pop["pano_id"].notna()]
    any_test = set(test["pano_id"])
    same = np.zeros(len(pop), dtype=bool)
    for lt, g in test.groupby("label_type"):
        m = (pop["label_type"] == lt).values
        same[m] = pop.loc[m, "pano_id"].isin(set(g["pano_id"])).values
    pop["pano_in_val_test_same_type"] = same
    pop["pano_in_val_test_any_type"] = pop["pano_id"].isin(any_test).values
    known_not_test = (pop["split"] != "test") & ~pop["pano_unknown"].astype(bool)
    pop["train_ok_same_type"] = known_not_test & ~pop["pano_in_val_test_same_type"]
    pop["train_ok_any_type"] = known_not_test & ~pop["pano_in_val_test_any_type"]
    pop["leakfree_test"] = pop["leakfree_test_same_type"].fillna(False).astype(bool) if "leakfree_test_same_type" in pop \
        else False
    pop["pool"], pop["pi"], pop["weight"] = "full", 1.0, 1.0
    pop["u"] = [tp_data.stable_uniform(seed, uid) for uid in pop["label_uid"]]
    pop = pop.sort_values(["label_type", "u"]).reset_index(drop=True)
    counts = {"validated": len(val), "unvalidated": len(unval), "in_both": len(both), "population": len(pop),
              "coord_mismatch_in_both": coord_mismatch, "unvalidated_only_without_pano": int(urows["pano_unknown"].sum()),
              "unvalidated_only_on_val_test_pano_same_type": int(pop.loc[pop["source"] == "unvalidated",
                                                                         "pano_in_val_test_same_type"].sum()),
              "unvalidated_only_on_val_test_pano_any_type": int(pop.loc[pop["source"] == "unvalidated",
                                                                        "pano_in_val_test_any_type"].sum()),
              "in_both_and_val_test": int(((pop["split"] == "test") & pop["in_unvalidated"]).sum())}
    return pop, counts


def cmd_population(args):
    cfg = pilot.load_config(args.config)
    pw = os.path.abspath(args.pilot_work)
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    val = pd.read_csv(os.path.join(pw, "labels.csv"), dtype={"pano_id": "string"})
    unval, utags = read_unvalidated(cfg, os.path.join(work, "hf_csv_unvalidated"))
    pairs = sorted(set(zip(unval["city"], unval["label_type"])))
    live = tp_data.load_raw_labels(os.path.join(pw, "raw"), pairs, fetch=args.fetch)
    pop, counts = build_population(val, unval, live, cfg["sampling"]["seed"])
    pop.to_csv(os.path.join(work, "sample.csv"), index=False)
    with open(os.path.join(pw, "tags.json")) as fh:
        vtags = json.load(fh)
    with open(os.path.join(work, "tags.json"), "w") as fh:  # validated tag lists: what `score` scores against
        json.dump(vtags, fh, indent=1)
    with open(os.path.join(work, "tags_unvalidated.json"), "w") as fh:
        json.dump(utags, fh, indent=1)
    rep = pop.groupby(["label_type", "source"]).agg(rows=("label_uid", "size"),
                                                     train_ok_same_type=("train_ok_same_type", "sum"),
                                                     train_ok_any_type=("train_ok_any_type", "sum"),
                                                     pano_unknown=("pano_unknown", "sum"))
    with open(os.path.join(work, "population_counts.json"), "w") as fh:
        json.dump(counts, fh, indent=1)
    print(json.dumps(counts, indent=1))
    print(rep.to_string())
    print(f"wrote {work}/sample.csv ({len(pop)} rows), tags.json, tags_unvalidated.json, population_counts.json")


# -------------------------------------------------------------------------------------------- crops

def cut_one(z, member, row, c):
    """Read one PNG from an open zip and return ``(jpeg bytes, pad_frac, (w, h))``."""
    from PIL import Image
    img = Image.open(io.BytesIO(z.read(member)))
    crop, pad = tp_data.centered_crop(img, row["normalized_x"], row["normalized_y"], c["size_px"], c["pad_gray"])
    return tp_data.jpeg_bytes(crop, c["jpeg_quality"]), pad, img.size


def open_source(cfg, source, label_type, local_zips=None):
    if source == "validated":
        return tp_data.open_zip(cfg, label_type, local_zips)
    return tp_data.open_unvalidated_zip(cfg, label_type)


def cut_crops(cfg, sample, crops_dir, manifest, errors_path, workers, opener, batch=2000, max_consecutive_errors=50,
              log=print):
    """Cut every row of ``sample`` not yet in ``manifest``, on ``workers`` threads, each with its own zip handle.

    ``opener(source, label_type)`` returns an object with ``namelist()`` and ``read(name)``. The main
    thread writes every crop and its manifest line, so the manifest never interleaves; a rerun skips
    rows already there with the same crop size. A failed row is logged to ``errors_path`` and left for
    the next run; a long run of consecutive failures (the network is down) stops the step.
    """
    from concurrent.futures import ThreadPoolExecutor
    c = cfg["crop"]
    os.makedirs(crops_dir, exist_ok=True)
    done = set()
    if os.path.exists(manifest):
        m = pd.read_csv(manifest)
        done = {r.label_uid for r in m.itertuples()
                if r.size_px == c["size_px"] and os.path.exists(os.path.join(crops_dir, r.crop_file))}
    else:
        with open(manifest, "w") as fh:
            fh.write("label_uid,crop_file,image_sha256,pad_frac,src_w,src_h,size_px\n")
    n_ok = n_err = 0
    for (source, lt), g in sample.groupby(["source", "label_type"], sort=False):
        rows = g[~g["label_uid"].isin(done)].to_dict("records")
        if not rows:
            continue
        first = opener(source, lt)
        members = {os.path.basename(n): n for n in first.namelist() if n.lower().endswith(".png")}
        missing = [r["filename"] for r in rows if r["filename"] not in members]
        if missing:
            raise SystemExit(f"{len(missing)} {source} {lt} rows have no PNG in the zip, e.g. {missing[:3]}")
        local = threading.local()

        def work(row, source=source, lt=lt, members=members, local=local):
            if not hasattr(local, "z"):
                local.z = opener(source, lt)
            try:
                return row, cut_one(local.z, members[row["filename"]], row, c), None
            except Exception as e:  # noqa: BLE001  (logged per row; the rerun retries it)
                return row, None, f"{type(e).__name__}: {e}"

        log(f"{source} {lt}: cutting {len(rows)} crops on {workers} workers ...")
        t0, consecutive = time.time(), 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for k in range(0, len(rows), batch):
                for row, res, err in ex.map(work, rows[k:k + batch]):
                    if err:
                        n_err += 1
                        consecutive += 1
                        with open(errors_path, "a") as fh:
                            fh.write(json.dumps({"label_uid": row["label_uid"], "source": source, "error": err}) + "\n")
                        if consecutive >= max_consecutive_errors:
                            raise SystemExit(f"{consecutive} crops failed in a row (last: {err}); stopping. Rerun resumes.")
                        continue
                    consecutive = 0
                    data, pad, (w, h) = res
                    name = tp_data.crop_name(row)
                    with open(os.path.join(crops_dir, name), "wb") as fh:
                        fh.write(data)
                    with open(manifest, "a") as fh:
                        fh.write(f"{row['label_uid']},{name},{tp_data.sha256_bytes(data)},{pad:.4f},{w},{h},{c['size_px']}\n")
                    n_ok += 1
                rate = (k + len(rows[k:k + batch])) / max(1e-9, time.time() - t0)
                log(f"  {source} {lt}: {min(k + batch, len(rows))}/{len(rows)} ({rate:.1f}/s)")
    return n_ok, n_err


def cmd_crops(args):
    cfg = pilot.load_config(args.config)
    work = os.path.abspath(args.work)
    sample = pd.read_csv(os.path.join(work, "sample.csv"), dtype={"pano_id": "string"})
    if args.limit:
        sample = sample.groupby(["source", "label_type"], sort=False).head(args.limit)
    n_ok, n_err = cut_crops(cfg, sample, os.path.join(work, "crops"), os.path.join(work, "crops_manifest.csv"),
                            os.path.join(work, "crop_errors.jsonl"), args.workers,
                            lambda s, lt: open_source(cfg, s, lt, args.local_zips),
                            log=lambda m: print(m, flush=True))
    print(f"cut {n_ok} crops, {n_err} failed (see crop_errors.jsonl; rerun to retry them)")


def cmd_status(args):
    work = os.path.abspath(args.work)
    s = pd.read_csv(os.path.join(work, "sample.csv"), usecols=["label_uid", "label_type", "source"])
    m = os.path.join(work, "crops_manifest.csv")
    have = set(pd.read_csv(m)["label_uid"]) if os.path.exists(m) else set()
    s["cut"] = s["label_uid"].isin(have)
    print(s.groupby(["source", "label_type"])["cut"].agg(["sum", "size"]).rename(columns={"sum": "cut", "size": "rows"}).to_string())


# ------------------------------------------------------------------------------------------- export

#: Sample columns copied into the export, when present: ids, provenance and the leak flags.
EXPORT_ID_COLS = ("label_uid", "city", "label_id", "label_type", "source", "split", "in_validated", "in_unvalidated",
                  "pano_id", "lat", "lng", "train_ok_same_type", "train_ok_any_type", "leakfree_test")


def export_labels(sample, prompts, answers_by_arm):
    """One row per crop: ids and leak flags, then for each arm ``<arm>:target_visible`` and ``<arm>:<tag>``.

    A tag cell is the arm's prediction for that tag of the row's label type (present, absent or
    cannot_tell, via ``tp_score.tag_predictions``); tags of other label types are empty. Tag names repeat
    across label types (``narrow`` is a CurbRamp and an Obstacle tag), so read a tag column together with
    ``label_type``. Every row must have an answer from every arm: a gap raises rather than leaving a hole.

    >>> q = {"label_types": {"CurbRamp": {"questions": [{"key": "target_visible", "maps": []},
    ...      {"key": "domes", "maps": [{"tag": "missing-tactile-warning", "when": "absent"}]}]}}}
    >>> s = pd.DataFrame({"label_uid": ["a:1"], "label_type": ["CurbRamp"]})
    >>> ans = {"h": {"a:1": {"answers": {"target_visible": "present", "domes": "absent"}}}}
    >>> export_labels(s, q, ans).iloc[0].to_dict()
    {'label_uid': 'a:1', 'label_type': 'CurbRamp', 'h:target_visible': 'present', 'h:missing-tactile-warning': 'present'}
    """
    import tp_score
    assert sample["label_uid"].is_unique, "export: duplicate label_uid"
    out = sample[[c for c in EXPORT_ID_COLS if c in sample.columns]].reset_index(drop=True).copy()
    for arm, ans in answers_by_arm.items():
        missing = set(out["label_uid"]) - set(ans)
        if missing:
            raise SystemExit(f"{arm}: no usable answer for {len(missing)} crops, e.g. {sorted(missing)[:3]}")
        cells = []
        for uid, lt in zip(out["label_uid"], out["label_type"]):
            a = ans[uid]["answers"]
            row = {f"{arm}:target_visible": a.get("target_visible")}
            row.update({f"{arm}:{t}": v for t, v in
                        tp_score.tag_predictions(a, prompts["label_types"][lt]["questions"]).items()})
            cells.append(row)
        out = pd.concat([out, pd.DataFrame(cells)], axis=1)
    return out


def cmd_export(args):
    """Write ``<work>/teacher_labels_<run>.csv.gz`` from the run's usable responses to the current prompt.

    The arms are the run's response files (``runs/<run>/responses/<arm>.jsonl``), so no config is needed.
    """
    import tp_gemini
    p = pilot.paths(args)
    prompts = pilot.load_prompts(args.prompts)
    sample, _ = pilot.read_sample(p)
    psha = tp_gemini.prompt_sha256(prompts)
    arms = sorted(f[:-len(".jsonl")] for f in os.listdir(p["responses"]) if f.endswith(".jsonl"))
    ans = {a: pilot.latest_ok(tp_gemini.read_jsonl(pilot.arm_file(p, a)), psha) for a in arms}
    df = export_labels(sample, prompts, ans)
    dest = os.path.join(p["work"], f"teacher_labels_{args.run}.csv.gz")
    df.to_csv(dest, index=False)
    print(f"wrote {dest}: {len(df)} crops x {len(ans)} arms (prompt {psha[:12]})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--work", default=os.path.join(HERE, "work", "full"), help="the full run's work directory")
    ap.add_argument("--pilot-work", default=os.path.join(HERE, "work"), help="the pilot's (labels.csv, raw/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("population", help="both datasets -> sample.csv (free)")
    s.add_argument("--fetch", action="store_true", help="fetch missing rawLabels CSVs from the public API")
    s = sub.add_parser("crops", help="cut every crop (free, resumable)")
    s.add_argument("--workers", type=int, default=16)
    s.add_argument("--limit", type=int, default=None, help="only the first N rows per (source, label type), for a test")
    s.add_argument("--local-zips", default=None, help="directory with the validated <Type>.zip files")
    sub.add_parser("status", help="crops cut so far (free)")
    s = sub.add_parser("export", help="one table of every arm's answers -> teacher_labels_<run>.csv.gz (free)")
    s.add_argument("--run", default="full1")
    s.add_argument("--prompts", default=os.path.join(HERE, "prompts_v1.json"))
    a = ap.parse_args(argv)
    {"population": cmd_population, "crops": cmd_crops, "status": cmd_status, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
