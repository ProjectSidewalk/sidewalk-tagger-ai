# Gemini teacher pilot

Measures, per tag, how well Gemini models on Vertex AI label Project Sidewalk tags on expert-validated crops, and
what that costs. The result decides whether to label the two published datasets (about 111K crops) with a teacher
model for later distillation.

**Teacher outputs are training signal only. They must never be copied into a calibration or test set.**

**The Google.org credit expires 2026-12-07.** The script refuses paid calls on or after that date (UTC), checked
before every request, not only at the start of a run. It submits no batch job after `[batch].last_submit_date`
(2026-12-05 UTC), because a job can finish and bill a day later. It refuses paid calls while a needed price is
missing, and stops at `--max-usd` (default $300).

## Files

| File | What it is |
|---|---|
| `pilot.py` | The command line: `labels`, `sample`, `crops`, `run`, `batch-check`, `collect`, `status`, `score` |
| `config.toml` | Project, budget, prices, arms, sampling, scoring bar, gold caveats, the unvalidated dataset's pins |
| `config_full.toml` | The full run: a copy of `config.toml` with two arms, per-arm token limits and a $1,700 cap |
| `full_run.py` | Builds the full run's population (both HF datasets) and cuts its crops in parallel |
| `review.py` | Local page for the expert review of disagreements (standard library only) |
| `prompts_v1.json` | The prompt, frozen 2026-11-27 (sha256 `e0618fd99321`): one observable question per tag, per label type |
| `tp_data.py` | HF zips over HTTP range requests, the `(city, label_id)` join, sampling, crops |
| `tp_gemini.py` | Requests, auth, retries, the spend ledger, online and batch runs |
| `tp_score.py` | Response parsing, Wilson bound, weighted per-tag scoring |
| `tests/test_pilot.py` | Unit tests; no network |

Everything a run produces goes under `teacher_pilot/work/` (git-ignored).

## Before the first paid call

1. **Prices.** Open <https://cloud.google.com/vertex-ai/generative-ai/pricing> and fill in `[prices.*]` in
   `config.toml` for all four models: `input`, `output` (thinking tokens bill as output), and `batch_factor` if you
   will use batch. They ship as `"TODO"`.
2. **Auth.** Either `gcloud auth application-default login` (then nothing else is needed), or pass
   `--gcloud-account <your UW account>` to use `gcloud auth print-access-token`. Project `rampnet` is in
   `config.toml`. The script never prints or stores a token.
3. **Batch only:** set `[batch].gcs_bucket` to an existing bucket in the project.
4. **Prompts.** Read `prompts_v1.json` and edit the wording now. After the first paid call the prompt is frozen for
   that run name: the script refuses to continue a run with a changed prompt, setting or crop.

## Run order

All commands run from the repository root. Steps 1 to 4 are free.

```bash
# 1. Label table: HF split CSVs (pinned revision, sha256-checked) joined to pano_id from the public rawLabels API.
#    One request per city and label type (up to 40, sequential, 2 s apart) to the Project Sidewalk servers,
#    cached in work/raw/. Run it once.
uv run teacher_pilot/pilot.py labels --fetch

# 2. Sample. Prints the per-tag positive counts; read them before going on (see "Which pool").
uv run teacher_pilot/pilot.py sample

# 3. Crops: one range request per crop to HuggingFace, about 3 MB each (about 4.5 GB for 1,500). Resumes.
uv run teacher_pilot/pilot.py crops

# 4. Dry run: builds every request, writes one example per arm and label type, estimates cost. No network.
uv run teacher_pilot/pilot.py run --dry-run

# 5. Batch check: about 10 crops per model as a batch job. Reports whether batch works (work/runs/pilot1/batch_check.json).
uv run teacher_pilot/pilot.py batch-check

# 6. Calibrate cost: 10 crops per label type per arm, online. Then look at real tokens and $ per 1,000.
uv run teacher_pilot/pilot.py run --mode online --limit 10
uv run teacher_pilot/pilot.py score

# 7. The pilot. Same command again resumes; finished items are skipped.
uv run teacher_pilot/pilot.py run --mode online          # or: --mode batch, for models where batch works
                                                         #     (each arm must first pass the batch brake, below)
uv run teacher_pilot/pilot.py status                     # spend and counts so far

# 8. Score: work/runs/pilot1/score/summary.md plus per_tag.csv, cost.csv, cost_by_type.csv,
#    review_unscored_tags.csv and review_disagreements.csv
uv run teacher_pilot/pilot.py score

# 9. Expert review of the rows of review_disagreements.csv marked in_review_sample (about 20 per tag),
#    in a local page (stdlib only, 127.0.0.1); answers save on each click:
python3 teacher_pilot/review.py --run pilot1
```

Useful options: `--arms neon-low hydrogen-low` (a subset), `--max-usd 150`, `--run pilot2` (a new run directory, for a
changed prompt), `run --mode batch --no-wait` then `collect` later.

Tests:

```bash
uv run --no-project --with pytest --with numpy --with pandas --with pillow --with requests --with google-auth \
  pytest teacher_pilot/tests -q
```

## The full run

Decided from pilot2 (2026-11-27): `hydrogen-low` (the cheapest arm, $3.94 per 1,000 crops in batch) and `carbon-low`
($5.28; no thinking tokens at LOW) on every crop of both HF datasets, two independent votes per crop, about $1,000.

```bash
# 1. Population: the pilot's labels.csv (validated, 24,008) plus the unvalidated set (87,495), merged on label_uid
#    (3,315 in both) -> 108,188 rows in work/full/sample.csv. Fetches rawLabels for the new city/type pairs.
uv run teacher_pilot/full_run.py population --fetch
# 2. Crops: 16 threads of HF range reads, about 16 crops/s from home, about 20 GB. Resumes; failures go to
#    work/full/crop_errors.jsonl and are retried by the next run.
uv run teacher_pilot/full_run.py crops --workers 16
uv run teacher_pilot/full_run.py status
# 3. Dry run (free), then 3 crops per type per arm online so the batch brake has observations (cents).
F="--config teacher_pilot/config_full.toml --work teacher_pilot/work/full --run full1 --gcloud-account <your-account>"
uv run teacher_pilot/pilot.py $F run --dry-run
uv run teacher_pilot/pilot.py $F run --mode online --limit 3
# 4. Batch in chunks, so each job's worst-case reservation fits under the cap; rerun until nothing is left.
#    Last submission 2026-12-05 UTC (the script refuses after that).
uv run teacher_pilot/pilot.py $F run --mode batch --chunk 36100 --wait-minutes 600
# 5. Score against the validated gold, and export every answer (free).
uv run teacher_pilot/pilot.py $F score
uv run teacher_pilot/full_run.py export --run full1   # -> work/full/teacher_labels_full1.csv.gz
```

In zsh, `$F` is not split into words: write the options out, or use `${=F}`.

- **Unvalidated set.** Dataset 2 on HF, pinned in `[dataset_unvalidated]`. Every label there has a crowd "agree" vote
  on its type; its tags are unvalidated. Its CurbRamp and SurfaceProblem zips are split archives (`.z01`, `.z02`,
  `.zip`), which Python's `zipfile` refuses; `tp_data.SpannedZip` reads members across the parts and CRC-checks them.
- **Columns.** Validated gold tags stay `tag:<name>`; the unvalidated crowd tags are `crowd:<name>`. `source` says
  which zip a crop was cut from (validated wins for labels in both); `in_validated` and `in_unvalidated` say where a
  label appears.
- **Leaks.** 2,947 unvalidated-only crops share a panorama with a validated test label of the same type (4,020 of
  any type). A student evaluated on the validated test split must train only on rows with `train_ok_same_type`
  (or `train_ok_any_type` for a shared trunk): known panorama, not a test row, not on a test panorama.
- **Token limits per arm.** `max_output_tokens` in an `[[arms]]` entry overrides `[generation]` for the request, the
  batch brake and the worst case the spend guard reserves: 1,024 for carbon-low (pilot2 max 252) and 2,560 for
  hydrogen-low (pilot2 max 1,258).
- **Uploads.** Crops upload on 16 threads, and each upload is recorded in `work/full/gcs_uploads.jsonl`, so the second
  arm and later chunks don't upload again. An entry older than the bucket's 7-day lifecycle minus a day is redone.
  Uploads have their own pacing (`[batch].upload_min_interval_s`): sharing `[online]`'s 0.25 s held them to 4 crops/s
  (2.5 h per chunk); on their own they ran at 50 to 60 crops/s from home.
- **Export.** `teacher_labels_<run>.csv.gz` has one row per crop: ids, `source`, `split`, the leak flags, and for each
  arm `<arm>:target_visible` and `<arm>:<tag>` (present, absent or cannot_tell). Tag names repeat across label types,
  so read a tag column with `label_type`. Teacher labels are training signal only.
- **Cost guard.** The worst case per request is about $0.0154 for carbon-low and $0.0116 for hydrogen-low, so 108K
  of each would reserve far more than the cap. `--chunk 36100` submits a third per arm per call; three calls, each
  waiting for its jobs, cover everything under the $1,700 cap while the expected spend is about $1,000.

### Results of `full1` (2026-11-28)

All 108,188 crops have a usable answer from both arms (11 carbon-low truncations succeeded on retry), for $968.32
in three batch rounds: hydrogen-low $418.39, carbon-low $549.93. Scored on the 24,008 validated crops (`score/`):

- **Clearing the ADD bar:** CurbRamp `missing-tactile-warning` (both arms, 4,225 gold positives), Obstacle
  `parked-car` (both) and `trash-recycling-can` (hydrogen-low, and both arms agreeing).
- **Near misses:** Obstacle `pole` when both arms agree (0.93, Wilson bound 0.899), `parked-bike` (0.93 [0.84]),
  SurfaceProblem `rail-tram-track` (1.00 [0.87], 26 positives).
- **pilot2 was optimistic on rare tags.** On the 1,603 shared crops the arms gave the same answer 97% of the time, so
  the teacher didn't change; the larger gold set did. Fire-hydrant was 36 of 36 on pilot2's crops and 46 of 55 on all
  validated crops.
- **SurfaceProblem precision is low against gold** (cracks 0.70, bumpy 0.30) with high recall, the pattern of gold
  omissions: a gold 0 means nobody applied the tag. 28,033 (crop, tag) disagreements are in
  `review_disagreements.csv`, 779 of them marked for expert review; that review decides the true precision.
- **The arms agree moderately:** median Cohen's kappa 0.72 across tags, the same on validated and unvalidated crops.

## Design decisions

**Keys.** `label_id` is per city. Every table is keyed on `label_uid = "<deployment>:<label_id>"`
(`seattle-wa:12345`), asserted unique; every merge passes `validate=`. The HF CSVs have no city column: the city is
parsed from the crop filename (`gsv-walla_walla-124-CurbRamp.png`) and mapped to the deployment id, the same way
RampNet's `tag_benchmark_86.py` did it. The join also checks that the live label's type equals the filename's.

**Leak-free.** The published split is by label, so a test label can share a panorama with a train label.
`labels.csv` carries two definitions. `same-type` (default, RampNet's): the panorama carries a train label of the
same label type. `any-type`: of any of the four types. `any-type` removes far more, because crosswalks and curb
ramps share corners; in Walla Walla it leaves 0 of 8 test crosswalks. Set `[sampling].leak_scope`.

**Which pool.** `[sampling].pool` decides which rows can be sampled:

- `leakfree-test`: leak-free test rows only.
- `test`: all test rows.
- `all` (default): train and test, with leak-free test rows sampled at a higher rate (`other_ratio`).

Gemini was not trained on either split, so its accuracy does not depend on the split. The split matters for the
later student model. The default pool is small for rare tags: the whole test set has 3 fire hydrants, 3 stairs,
0 mailboxes and 0 seating, so the identity tags a teacher is expected to do best on cannot be measured there.
`sample` prints the counts for the pool you chose. `--pool all` reaches about 40 positives for most tags, at the
cost of large sampling weights (up to about 70) for crops outside the leak-free test set.

**Sampling.** Poisson sampling with known inclusion probabilities, per label type. Each row has a base
probability; a row carrying tag `t` is raised to `min(1, min_pos_per_tag / N_t)`, so rare-tag positives are all
taken. A row is in when `hash(seed, label_uid) < pi`, which makes the draw reproducible and independent of row
order. The realised size varies around the target.

**Why precision is weighted.** Taking rare-tag positives on purpose raises a tag's share of positives in the
sample, which inflates unweighted precision. The scorer weights each crop by `1 / pi`. `per_tag.csv` has both
(`add_precision`, `add_precision_raw`).

**Crops.** A 960 px square centred on the label point, cut from the 1440x960 HF image and padded with grey where
it leaves the image (labels sit low in the frame, so 10 to 25% bottom padding is common). The tagger's own
`crop.py` clamps a 640 px box to the image instead, which moves the label off-centre near an edge; the prompt
says the feature is at the exact centre, so this pads. Nothing is drawn on the image.

**Prompt.** One request per crop. Each label type has its own list of observable questions ("Is a panel of raised
truncated domes visible on the ramp?"), each answered `present`, `absent` or `cannot_tell` through a response
schema. A question maps to one or more dataset tags; the domes question gives both `tactile-warning` (present) and
`missing-tactile-warning` (absent). Two questions map to no tag (`target_visible`, CurbRamp `debris`).

**Prompts are frozen per run.** `prompt_sha256` and a per-request fingerprint (prompt, model, thinking level,
generation settings, image sha256) are stored with every response. A rerun reuses a stored answer only if the
fingerprint matches, and refuses to continue a run directory whose prompt file changed.

**Spend guard.** Cost is computed from each response's `usageMetadata` (prompt tokens at the input price;
candidates and thinking tokens at the output price) and stored with the response. Before every online request the
worker reserves the worst case (`prompt_tokens_upper_bound` in, `max_output_tokens` out). Before every batch
submission the whole batch is reserved at the worst case. A reservation that would pass `--max-usd` or
`arm_max_usd` is refused and the run stops cleanly. Spend is recomputed from the stored responses at every start,
so the cap covers the whole run directory across reruns. Cached-token discounts are ignored (cost can only be
overstated). A request that times out after it was sent is recorded at the worst-case cost, since it may have been
billed, and is sent again only on a later rerun.

**Transient errors.** HTTP 429, 5xx, network errors and a 404 whose body is HTML (seen on the `global` endpoint on
2026-11-27) are retried with exponential backoff and full jitter, at most 6 times per request. Requests start at
most 4 per second across 4 threads. Twenty transient failures in a row pause everything for 5 minutes; a second
time stops the run. A 404 with a JSON body, a 400 or a 403 stops the run immediately. Failed attempts go to
`errors.jsonl` (status and the first 300 characters of the body, never headers).

**Storage.** `work/runs/<run>/responses/<arm>.jsonl`, one line per billed response: the full raw response JSON
(usage and `modelVersion` included), the parsed answers, tokens, price used and cost. A response is `ok` only if
it is complete JSON with exactly the expected keys; anything else is stored, billed and retried at most once more.

**Scoring.** Per arm and tag: n, gold positives, weighted precision and recall, coverage (share not answered
`cannot_tell`), the Wilson 95% lower bound (Kish effective n of the fired crops), a panorama-clustered bootstrap
interval, and the bar from `notebooks/analyze_thresholds.py`: precision >= 0.92 and lower bound >=
max(0.90, base rate + 0.05). The same is computed for `absent` answers (the REMOVE direction). Cost per 1,000 crops
and tokens per crop (prompt, output, thinking) are in `cost.csv`.

**Visibility.** Every crop is asked `target_visible` first. per_tag.csv scores each tag twice: `subset = all` and
`subset = target_visible` (only crops where the teacher says it can see the labelled feature). The summary gives
each arm's visible rate per label type. A big gap between the two subsets means answers about unseen features
are dragging the numbers.

**Batch brake.** A batch job cannot be stopped part way, so an arm goes to a full batch job only after at least
`[batch].min_observed_before_full` (10) of its own responses show token use within the worst case the reservation
assumes: answer + thinking tokens at most `max_output_tokens`, prompt tokens at most `prompt_tokens_upper_bound`.
Step 6 (or `batch-check`, for each model's first arm) provides those responses. If thinking turns out not to be
capped by `maxOutputTokens`, the brake refuses batch for that arm and online mode, which checks every response,
is the way to run it. `collect` also warns if any batch response cost more than the per-request worst case.

**Disagreements.** A 0 in the gold means nobody applied the tag, which is not always an expert's "absent", so some
teacher "false positives" may be the teacher being right. `review_disagreements.csv` lists every (crop, tag) pair
where any arm said present and the gold says 0, with the arms that said so, and marks up to
`[scoring].review_per_tag` (20) per tag by a seeded hash. An expert fills `expert_verdict` for those rows; the share
judged present says how far the measured precision understates the teacher. `review.py` shows one (crop, tag) at a
time with a center mark, the prompt question behind the tag, and keys 1/2/3 for applies / doesn't apply / can't tell.
It hides which arms said present and the gold status, so they can't anchor the answer. Answers go to
`work/expert_verdicts.csv`, keyed by (label_uid, tag), and into the run's `review_disagreements.csv`; `score` reads
the former back, so rescoring keeps every answer, and `summary.md` counts them per tag.

**Gold caveats.** A 0 in the HF CSV is a negative only if the tag was on that city's menu when the label was made.
`[gold]` in `config.toml` marks tags `late` (scored, flagged: precision is a lower bound) or `unscored` (teacher
positives go to `review_unscored_tags.csv`). Launch dates and per-city exclusions were not reconstructed;
`available_from` and `excluded_cities` are supported and empty.

## Not verified

- **No Gemini call was made while writing this.** The request body, `thinkingConfig.thinkingLevel`,
  `responseSchema`, `labels`, and the `usageMetadata` field names follow the Vertex REST API as mirrored in
  `google-genai` 3.6.1's type definitions (which list `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH`); none was
  confirmed against a Gemini 4 model. A wrong field returns a 400, which stops the run before it spends anything.
- **Batch.** Whether `batchPredictionJobs` accepts Gemini 4 models at location `global`, the JSONL line shape
  (`{"request": ...}` with `fileData` URIs), the output layout, and whether output lines echo the request (used to
  match a line to its `label_uid`) are all unverified. `batch-check` is how to find out.
- **Whether thinking tokens count against `maxOutputTokens`** for these models. The worst-case reservation assumes
  they do; online, a response that costs more than the reservation stops the arm, and the batch brake refuses a
  full batch job until the arm's own responses show the assumption holds.
- **Token estimates** in `[estimates]` are assumptions. Step 6 gives the real numbers.
- **Whether `gemini-4-argon` accepts the same thinking levels** as the other three.
- **The other three label types' leak-free counts.** Only Walla Walla was joined while writing this.
