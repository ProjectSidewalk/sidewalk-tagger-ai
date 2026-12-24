"""Vertex AI side of the Gemini teacher pilot: requests, auth, retries, the spend ledger, online and batch runs.

Plain REST (``requests`` + ``google-auth``) rather than the ``google-genai`` SDK, so that the raw
response JSON is stored exactly as received and a bare HTML 404 from the ``global`` endpoint can be
told apart from a real "model not found". Field names are the REST ones
(``generationConfig.thinkingConfig.thinkingLevel``, ``usageMetadata.thoughtsTokenCount``).

Access tokens live in memory only. Nothing in this module prints, logs or writes a token, a header
or a credential.
"""
import base64
import datetime as dt
import hashlib
import json
import os
import random
import subprocess
import threading
import time
import urllib.parse

import tp_score

TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
TERMINAL_JOB_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
                       "JOB_STATE_PARTIALLY_SUCCEEDED"}


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def expiry_reached(cfg, now=None):
    """True once the credit's expiry date (UTC) has begun: no paid request may start from then on.

    Checked before every request and every batch submission, not only when a run starts, so a run
    started just before the cutoff cannot carry on past it.

    >>> expiry_reached({"project": {"credit_expires": "2026-12-07"}}, dt.datetime(2026, 12, 6, 23, 59, tzinfo=dt.timezone.utc))
    False
    >>> expiry_reached({"project": {"credit_expires": "2026-12-07"}}, dt.datetime(2026, 12, 7, 0, 0, tzinfo=dt.timezone.utc))
    True
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.date() >= dt.date.fromisoformat(cfg["project"]["credit_expires"])


def batch_submit_closed(cfg, now=None):
    """True once batch submissions are closed: after ``[batch].last_submit_date`` (UTC, inclusive) or
    once the credit has expired. A batch job can finish, and bill, a day after it is submitted, so
    the last submission day sits well before the expiry.

    >>> c = {"project": {"credit_expires": "2026-12-07"}, "batch": {"last_submit_date": "2026-12-05"}}
    >>> batch_submit_closed(c, dt.datetime(2026, 12, 5, 23, 0, tzinfo=dt.timezone.utc))
    False
    >>> batch_submit_closed(c, dt.datetime(2026, 12, 6, 0, 0, tzinfo=dt.timezone.utc))
    True
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    last = cfg["batch"].get("last_submit_date")
    return expiry_reached(cfg, now) or (last is not None and now.date() > dt.date.fromisoformat(last))


def output_side_tokens(tokens):
    """Tokens billed at the output price for one stored row: candidates + thoughts + other."""
    return int(tokens.get("candidates", 0)) + int(tokens.get("thoughts", 0)) + int(tokens.get("other", 0))


def max_output_tokens(cfg, arm=None):
    """``maxOutputTokens`` for an arm: its own ``max_output_tokens`` if it sets one, else ``[generation]``'s.

    >>> max_output_tokens({"generation": {"max_output_tokens": 4096}}, {"name": "a", "max_output_tokens": 1024})
    1024
    """
    return int((arm or {}).get("max_output_tokens") or cfg["generation"]["max_output_tokens"])


def batch_brake(cfg, rows, arm=None):
    """Decide whether one arm may go to a full batch job, from that arm's responses so far.

    A batch job cannot be stopped part way, so the per-request worst case its reservation assumes
    must have been shown to hold: at least ``[batch].min_observed_before_full`` responses of this
    arm (same model and thinking level), none with more output-side tokens (answer + thinking)
    than ``max_output_tokens`` and none with more prompt tokens than ``prompt_tokens_upper_bound``.
    Whether Gemini 4 counts thinking against ``maxOutputTokens`` is unverified; this is how we find
    out before committing a whole job to the assumption.

    Returns ``(ok, reason)``.
    """
    need = int(cfg["batch"].get("min_observed_before_full", 10))
    max_out = max_output_tokens(cfg, arm)
    max_in = int(cfg["estimates"]["prompt_tokens_upper_bound"])
    seen = [r["tokens"] for r in rows if r.get("tokens")]
    if len(seen) < need:
        return False, (f"only {len(seen)} observed responses for this arm; need {need} (run `run --mode online --limit 3` "
                       f"or `batch-check` for it first) to show its token use stays within the reserved worst case")
    worst_out = max(output_side_tokens(t) for t in seen)
    worst_in = max(int(t.get("prompt", 0)) for t in seen)
    if worst_out > max_out:
        return False, (f"a response used {worst_out} output-side tokens (answer + thinking), above max_output_tokens "
                       f"{max_out}: thinking is apparently not capped by maxOutputTokens, so a batch job's cost has no "
                       f"ceiling. Use online mode, or lower the thinking level")
    if worst_in > max_in:
        return False, f"a prompt used {worst_in} tokens, above prompt_tokens_upper_bound {max_in}; raise the bound"
    return True, f"{len(seen)} responses observed; max output-side {worst_out} <= {max_out}, max prompt {worst_in} <= {max_in}"


def canonical_sha256(obj):
    """sha256 of an object's canonical JSON (sorted keys, no whitespace)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


# ----------------------------------------------------------------------------------------- requests

def prompt_sha256(prompts):
    """Hash of everything in the prompt file that reaches the model or the scorer (``status`` is a note
    to humans and is left out, so marking a reviewed draft as frozen doesn't change the hash)."""
    return canonical_sha256({k: v for k, v in prompts.items() if k != "status"})


def user_text(prompts, label_type):
    """The user-turn text for one label type: the template with numbered, keyed questions."""
    spec = prompts["label_types"][label_type]
    qs = "\n".join(f"{i}. {q['key']}: {q['question']}" for i, q in enumerate(spec["questions"], 1))
    return prompts["user_template"].format(feature=spec["feature"], type_note=spec["type_note"], questions=qs)


def response_schema(prompts, label_type):
    """Vertex ``responseSchema``: one required enum string per question key, in question order."""
    keys = [q["key"] for q in prompts["label_types"][label_type]["questions"]]
    return {"type": "OBJECT",
            "properties": {k: {"type": "STRING", "enum": list(prompts["answer_values"])} for k in keys},
            "required": keys, "propertyOrdering": keys}


def generation_config(cfg, arm, prompts, label_type):
    g = cfg["generation"]
    gc = {"maxOutputTokens": max_output_tokens(cfg, arm),
          "responseMimeType": "application/json",
          "thinkingConfig": {"thinkingLevel": arm["thinking_level"]}}
    # Vertex batch rejected our schema on 2026-11-27 ("Constraint is too tall: 6977-8907 (vs max of
    # 5888)") while online accepted it. With response_schema = false the model gets JSON mode only and
    # parse_response's strict key/value check does the enforcing.
    if g.get("response_schema", True):
        gc["responseSchema"] = response_schema(prompts, label_type)
    if "temperature" in g:
        gc["temperature"] = g["temperature"]
    if "media_resolution" in g:
        gc["mediaResolution"] = g["media_resolution"]
    return gc


def build_request(cfg, arm, prompts, label_type, image_part):
    """The ``generateContent`` body for one crop. ``image_part`` is an ``inlineData`` or ``fileData`` part.

    The image comes before the text, and nothing is drawn on it: the prompt says the labelled feature
    is at the centre.
    """
    body = {"systemInstruction": {"parts": [{"text": prompts["system"]}]},
            "contents": [{"role": "user", "parts": [image_part, {"text": user_text(prompts, label_type)}]}],
            "generationConfig": generation_config(cfg, arm, prompts, label_type)}
    if cfg["generation"].get("billing_labels"):
        body["labels"] = {"experiment": "tagger-teacher-pilot", "arm": arm["name"]}
    return body


def request_fingerprint(cfg, arm, prompts, label_type, image_sha256):
    """Identity of a request apart from how the image is transported: prompt, model, settings, image.

    A stored response is reused on a rerun only if its fingerprint matches, so an edited prompt, a
    different thinking level or a re-cut crop can never be silently mixed into one arm's results.
    """
    return canonical_sha256({"prompt": prompt_sha256(prompts), "model": arm["model"], "label_type": label_type,
                             "system": prompts["system"], "text": user_text(prompts, label_type),
                             "generationConfig": generation_config(cfg, arm, prompts, label_type),
                             "image": image_sha256})


def inline_part(jpeg):
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(jpeg).decode()}}


def file_part(uri):
    return {"fileData": {"mimeType": "image/jpeg", "fileUri": uri}}


def model_url(cfg, model, method="generateContent"):
    p = cfg["project"]
    return (f"{p['api_host']}/v1/projects/{p['project']}/locations/{p['location']}"
            f"/publishers/google/models/{model}:{method}")


# --------------------------------------------------------------------------------------------- auth

class Auth:
    """Bearer tokens from Application Default Credentials or from ``gcloud auth print-access-token``.

    The token is cached in memory for ``max_age_s`` and fetched again on demand or after a 401.
    """

    def __init__(self, gcloud_account=None, max_age_s=1500):
        self._account = gcloud_account
        self._max_age = max_age_s
        self._lock = threading.Lock()
        self._token, self._at, self._creds = None, 0.0, None

    def token(self, force=False):
        with self._lock:
            if force or self._token is None or time.time() - self._at > self._max_age:
                self._token, self._at = self._fetch(), time.time()
            return self._token

    def _fetch(self):
        if self._account:
            r = subprocess.run(["gcloud", "auth", "print-access-token", f"--account={self._account}"],
                               capture_output=True, text=True, timeout=60)
            if r.returncode != 0 or not r.stdout.strip():
                raise RuntimeError("gcloud auth print-access-token failed; run `gcloud auth login` for that account")
            return r.stdout.strip()
        import google.auth
        import google.auth.transport.requests
        if self._creds is None:
            self._creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        self._creds.refresh(google.auth.transport.requests.Request())
        return self._creds.token


# --------------------------------------------------------------------------------------------- http

class Abort(Exception):
    """The run must stop (circuit breaker tripped twice, or a non-retryable API error)."""


class Throttle:
    """Shared pacing and circuit breaker for every HTTP call a run makes.

    ``wait()`` spaces request starts at least ``min_interval_s`` apart across all threads.
    ``failure()`` counts consecutive transient failures; at the threshold it pauses every thread once
    for ``breaker_pause_s``, and if the threshold is reached again it raises ``Abort``. ``success()``
    resets the count.
    """

    def __init__(self, min_interval_s, breaker_n, breaker_pause_s, log=print):
        self._min, self._n, self._pause = min_interval_s, breaker_n, breaker_pause_s
        self._lock = threading.Lock()
        self._next, self._fails, self._tripped, self._pause_until = 0.0, 0, 0, 0.0
        self.stop = threading.Event()
        self._log = log

    def wait(self):
        while True:
            if self.stop.is_set():
                raise Abort("stopped")
            with self._lock:
                now = time.time()
                start = max(self._next, self._pause_until)
                if now >= start:
                    self._next = now + self._min
                    return
            time.sleep(min(1.0, start - now))

    def success(self):
        with self._lock:
            self._fails = 0

    def failure(self):
        with self._lock:
            self._fails += 1
            if self._fails < self._n:
                return
            self._fails = 0
            self._tripped += 1
            if self._tripped == 1:
                self._pause_until = time.time() + self._pause
                self._log(f"[breaker] {self._n} transient failures in a row; pausing all requests {self._pause:.0f}s")
                return
        self.stop.set()
        raise Abort(f"circuit breaker tripped twice ({self._n} transient failures in a row, twice); stopping")


def classify(status, content_type, text):
    """Classify an HTTP response as ``ok``, ``transient`` or ``fatal`` (with a short reason).

    The ``global`` endpoint was seen (2026-11-27) to answer every model with a bare HTML 404 page for
    a while and then recover, so a 404 whose body is HTML is transient; a 404 with a JSON error body
    is a real "not found" and is fatal.

    >>> classify(404, "text/html; charset=UTF-8", "<!DOCTYPE html><title>Error 404</title>")
    ('transient', 'html_404')
    >>> classify(404, "application/json", '{"error": {"code": 404}}')
    ('fatal', 'http_404')
    """
    looks_html = "html" in (content_type or "").lower() or (text or "").lstrip()[:1] == "<"
    if status == 200:
        return ("transient", "html_200") if looks_html else ("ok", "")
    if status == 404 and looks_html:
        return "transient", "html_404"
    if status in TRANSIENT_STATUS:
        return "transient", f"http_{status}"
    return "fatal", f"http_{status}"


def http_json(method, url, auth, throttle, ocfg, body=None, raw_body=None, headers=None, errlog=None,
              project=None, want_json=True, retry_read_timeout=True, retry_ambiguous=True):
    """One logical HTTP call with pacing, bounded retries, backoff with full jitter and a 401 refresh.

    Returns ``(status, payload)`` where payload is parsed JSON (or bytes when ``want_json`` is False).
    Raises ``Abort`` on a fatal status, ``TimeoutError`` on a read timeout when
    ``retry_read_timeout`` is False, and ``IOError`` when retries run out.

    A read timeout means the server may have processed the request, so calls that cost money or
    create something (``generateContent``, creating a batch job) pass ``retry_read_timeout=False``:
    retrying could pay twice or create a second job. Reads and idempotent uploads retry.

    ``retry_ambiguous=False`` is the stricter rule for creating a batch job, where one duplicate costs
    hundreds of dollars. Any failure that can happen after the server acted (a read timeout, a 5xx, a
    dropped connection, a 200 whose body isn't JSON) raises ``TimeoutError`` instead of retrying. A
    connect timeout, 429 or HTML 404 still retries, because no job was created.

    ``errlog(record)`` receives one dict per failed attempt: status, reason and the first 300
    characters of the body. Request headers are never recorded.
    """
    import requests
    last_reason, read_timeout, refreshed = "", False, False
    for attempt in range(int(ocfg["max_retries"]) + 1):
        throttle.wait()
        h = {"Authorization": f"Bearer {auth.token()}", **(headers or {})}
        if project:
            h["x-goog-user-project"] = project
        if body is not None:
            h["Content-Type"] = "application/json"
        ambiguous = False
        try:
            r = requests.request(method, url, headers=h, json=body, data=raw_body, timeout=(30, ocfg["timeout_s"]))
            ctype, status = r.headers.get("Content-Type", ""), r.status_code
            kind, reason = classify(status, ctype, r.text[:200] if want_json or status != 200 else "")
            snippet = r.text[:300] if kind != "ok" else ""
            retry_after = r.headers.get("Retry-After")
            read_timeout, ambiguous = False, status >= 500 or (status == 200 and kind != "ok")
        except requests.exceptions.ReadTimeout:
            kind, reason, snippet, status, retry_after, read_timeout = "transient", "read_timeout", "", None, None, True
        except requests.exceptions.RequestException as e:
            kind, reason, snippet, status, retry_after = "transient", type(e).__name__, "", None, None
            read_timeout, ambiguous = False, not isinstance(e, requests.exceptions.ConnectTimeout)
        if kind == "ok":
            throttle.success()
            if not want_json:
                return status, r.content
            try:
                return status, r.json()
            except ValueError:
                kind, reason, snippet, ambiguous = "transient", "not_json", r.text[:300], True
        if status == 401 and not refreshed:
            auth.token(force=True)
            refreshed = True
            continue
        if errlog:
            errlog({"ts": utcnow(), "url": url.split("?")[0], "attempt": attempt, "status": status,
                    "reason": reason, "body": snippet})
        if (read_timeout and not (retry_read_timeout and retry_ambiguous)) or (ambiguous and not retry_ambiguous):
            throttle.failure()
            raise TimeoutError(reason)
        if kind == "fatal":
            raise Abort(f"{reason} from {url.split('?')[0]}: {snippet}")
        last_reason = reason
        throttle.failure()
        delay = random.uniform(0, min(ocfg["backoff_cap_s"], ocfg["backoff_base_s"] * 2 ** attempt))
        delay = max(delay, ocfg["backoff_base_s"])
        if retry_after and retry_after.isdigit():
            delay = max(delay, min(float(retry_after), ocfg["backoff_cap_s"]))
        time.sleep(delay)
    raise IOError(f"gave up after {int(ocfg['max_retries']) + 1} attempts: {last_reason}")


# ------------------------------------------------------------------------------------------- ledger

class Ledger:
    """Running spend for a run directory, and the hard spend guard.

    Spend is whatever the stored response rows say (``cost_usd``, computed from ``usageMetadata`` and
    the configured prices when each row was written), summed over every arm in the run directory,
    plus reservations: the worst-case cost of each request in flight and of each batch job submitted
    but not yet collected. ``reserve`` succeeds only if spend + reservations + the new amount stays
    within both the run cap and the arm cap, so the caps hold even if every in-flight request comes
    back at its worst case.
    """

    def __init__(self, max_usd, arm_max_usd=None):
        self.max_usd, self.arm_max_usd = float(max_usd), arm_max_usd
        self._lock = threading.Lock()
        self.spent, self.reserved = {}, {}

    def add_spent(self, arm, usd):
        with self._lock:
            self.spent[arm] = self.spent.get(arm, 0.0) + float(usd)

    def add_reserved(self, arm, usd):
        with self._lock:
            self.reserved[arm] = self.reserved.get(arm, 0.0) + float(usd)

    def total(self):
        with self._lock:
            return sum(self.spent.values()) + sum(self.reserved.values())

    def reserve(self, arm, usd):
        """Reserve ``usd`` for ``arm``; returns False (reserving nothing) if a cap would be exceeded."""
        with self._lock:
            total = sum(self.spent.values()) + sum(self.reserved.values())
            arm_total = self.spent.get(arm, 0.0) + self.reserved.get(arm, 0.0)
            if total + usd > self.max_usd + 1e-9:
                return False
            if self.arm_max_usd is not None and arm_total + usd > self.arm_max_usd + 1e-9:
                return False
            self.reserved[arm] = self.reserved.get(arm, 0.0) + usd
            return True

    def settle(self, arm, reserved_usd, actual_usd):
        """Replace a reservation with the actual cost of the finished request."""
        with self._lock:
            self.reserved[arm] = self.reserved.get(arm, 0.0) - reserved_usd
            self.spent[arm] = self.spent.get(arm, 0.0) + actual_usd


def worst_case_usd(cfg, price, prompt_upper=None, arm=None):
    """Most one request can cost: the prompt-token upper bound in, the arm's ``max_output_tokens`` out.

    ASSUMPTION, unverified for Gemini 4: thinking tokens count against ``maxOutputTokens``. The runner
    checks every response against this bound and stops the arm if one exceeds it.
    """
    up = prompt_upper or cfg["estimates"]["prompt_tokens_upper_bound"]
    return tp_score.cost_usd((up, max_output_tokens(cfg, arm), 0, 0), price)


def estimate_usd(cfg, arm, price):
    """Expected cost of one request from the ``[estimates]`` assumptions (dry runs only)."""
    e = cfg["estimates"]
    # An arm may carry its own measured mean (Carbon and Argon spend no thinking tokens at LOW; Hydrogen does).
    think = arm.get("est_thinking_tokens", e["thinking_tokens"].get(arm["thinking_level"]))
    if think is None:
        raise SystemExit(f"[estimates.thinking_tokens] has no entry for {arm['thinking_level']}")
    return tp_score.cost_usd((e["prompt_tokens_per_request"], e["candidate_tokens_per_request"], think, 0), price)


# -------------------------------------------------------------------------------------------- jsonl

_write_lock = threading.Lock()


def append_jsonl(path, record):
    """Append one record as one line, flushed and fsynced, so a crash loses at most the line in flight."""
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _write_lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


def read_jsonl(path):
    """Records of a JSONL file. A torn final line (a crash mid-write) is skipped; any other bad line raises."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            if i == len(lines) - 1:
                continue
            raise RuntimeError(f"{path}: line {i + 1} is not JSON")
    return out


def make_row(arm, item, mode, resp, price, keys, latency_s=None, job=None):
    """One stored record for a billed response: identity, the full raw response, the parse and the cost."""
    status, answers, detail = tp_score.parse_response(resp, keys)
    tokens = tp_score.usage_tokens(resp)
    return {"arm": arm["name"], "model": arm["model"], "thinking_level": arm["thinking_level"],
            "label_uid": item["label_uid"], "label_type": item["label_type"], "mode": mode, "ts": utcnow(),
            "fingerprint": item["fingerprint"], "prompt_version": item["prompt_version"],
            "prompt_sha256": item["prompt_sha256"], "image_sha256": item["image_sha256"],
            "status": status, "detail": detail, "answers": answers,
            "tokens": dict(zip(("prompt", "candidates", "thoughts", "other"), tokens)),
            "price_per_mtok": {"input": price[0], "output": price[1]},
            "cost_usd": tp_score.cost_usd(tokens, price), "cost_is_estimate": False,
            "model_version": resp.get("modelVersion"), "latency_s": latency_s, "batch_job": job,
            "response": resp}


# ------------------------------------------------------------------------------------------- online

def run_online(cfg, arm, items, price, ledger, auth, throttle, out_path, err_path, log=print):
    """Send ``items`` for one arm through ``generateContent`` with a small thread pool.

    Before each request the worker reserves the worst-case cost; if the reservation is refused the
    arm stops taking new work and requests already in flight finish. Returns a dict of counts.

    A read timeout is recorded as a row with status ``timeout_unknown_billing`` and the worst-case
    cost, because the server may have processed (and billed) a request whose answer never arrived.
    """
    keys_by_type = {lt: [q["key"] for q in spec["questions"]] for lt, spec in items.prompts["label_types"].items()}
    worst = worst_case_usd(cfg, price, arm=arm)
    url = model_url(cfg, arm["model"])
    todo = list(items.rows)
    lock = threading.Lock()
    counts = {"ok": 0, "unusable": 0, "failed": 0, "budget_stop": False, "aborted": None}
    halt = threading.Event()

    def errlog(rec):
        append_jsonl(err_path, {"arm": arm["name"], **rec})

    def worker():
        while not halt.is_set() and not throttle.stop.is_set():
            with lock:
                if not todo:
                    return
                item = todo.pop(0)
            if expiry_reached(cfg):
                counts["aborted"] = (f"the credit expiry date {cfg['project']['credit_expires']} (UTC) has begun; "
                                     f"no further paid requests")
                halt.set()
                return
            if not ledger.reserve(arm["name"], worst):
                counts["budget_stop"] = True
                halt.set()
                return
            settled = False
            try:
                with open(item["crop_path"], "rb") as fh:
                    body = build_request(cfg, arm, items.prompts, item["label_type"], inline_part(fh.read()))
                t0 = time.time()
                _, resp = http_json("POST", url, auth, throttle, cfg["online"], body=body,
                                    errlog=lambda r, it=item: errlog({"label_uid": it["label_uid"], **r}),
                                    project=cfg["project"]["project"], retry_read_timeout=False)
                row = make_row(arm, item, "online", resp, price, keys_by_type[item["label_type"]], time.time() - t0)
                append_jsonl(out_path, row)
                ledger.settle(arm["name"], worst, row["cost_usd"])
                settled = True
                with lock:
                    counts["ok" if row["status"] == "ok" else "unusable"] += 1
                if row["cost_usd"] > worst:
                    counts["aborted"] = (f"a response cost ${row['cost_usd']:.4f}, above the worst case "
                                         f"${worst:.4f} the guard reserves; raise prompt_tokens_upper_bound")
                    halt.set()
            except TimeoutError:
                append_jsonl(out_path, {"arm": arm["name"], "model": arm["model"], "label_uid": item["label_uid"],
                                        "label_type": item["label_type"], "mode": "online", "ts": utcnow(),
                                        "fingerprint": item["fingerprint"], "status": "timeout_unknown_billing",
                                        "answers": None, "tokens": None, "cost_usd": worst, "cost_is_estimate": True,
                                        "response": None})
                ledger.settle(arm["name"], worst, worst)
                settled = True
                with lock:
                    counts["failed"] += 1
            except Abort as e:
                counts["aborted"] = str(e)
                halt.set()
            except IOError:
                with lock:
                    counts["failed"] += 1
            except Exception as e:  # a bug must stop the arm, not kill one thread quietly
                counts["aborted"] = f"unexpected {type(e).__name__}: {e}"
                halt.set()
            finally:
                if not settled:
                    ledger.settle(arm["name"], worst, 0.0)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(int(cfg["online"]["concurrency"]))]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        log("interrupted: letting requests in flight finish (their responses are billed, so they are kept)")
        halt.set()
        for t in threads:
            t.join()
        counts["aborted"] = "interrupted"
    counts["not_sent"] = len(todo)
    return counts


# ---------------------------------------------------------------------------------------------- gcs

def gcs_upload(cfg, auth, throttle, name, data, content_type, errlog=None, if_absent=False):
    """Upload bytes to ``gs://<bucket>/<name>``. With ``if_absent`` an existing object is left alone
    (crop objects are named by their content hash, so an existing one is already correct)."""
    b = cfg["batch"]["gcs_bucket"]
    url = (f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o?uploadType=media"
           f"&name={urllib.parse.quote(name, safe='')}")
    if if_absent:
        url += "&ifGenerationMatch=0"
    try:
        http_json("POST", url, auth, throttle, cfg["online"], raw_body=data, headers={"Content-Type": content_type},
                  errlog=errlog, project=cfg["project"]["project"])
    except Abort as e:
        if not (if_absent and "http_412" in str(e)):
            raise
    return f"gs://{b}/{name}"


def gcs_list(cfg, auth, throttle, prefix):
    """Object names under a prefix (all pages)."""
    b, names, page = cfg["batch"]["gcs_bucket"], [], None
    while True:
        url = f"https://storage.googleapis.com/storage/v1/b/{b}/o?prefix={urllib.parse.quote(prefix, safe='')}"
        if page:
            url += f"&pageToken={urllib.parse.quote(page, safe='')}"
        _, js = http_json("GET", url, auth, throttle, cfg["online"], project=cfg["project"]["project"])
        names += [o["name"] for o in js.get("items", [])]
        page = js.get("nextPageToken")
        if not page:
            return names


def gcs_download(cfg, auth, throttle, name):
    b = cfg["batch"]["gcs_bucket"]
    url = f"https://storage.googleapis.com/storage/v1/b/{b}/o/{urllib.parse.quote(name, safe='')}?alt=media"
    _, data = http_json("GET", url, auth, throttle, cfg["online"], project=cfg["project"]["project"], want_json=False)
    return data


# -------------------------------------------------------------------------------------------- batch

def batch_jobs_url(cfg, name=None):
    p = cfg["project"]
    if name:
        return f"{p['api_host']}/v1/{name}"
    return f"{p['api_host']}/v1/projects/{p['project']}/locations/{cfg['batch']['location']}/batchPredictionJobs"


def batch_line(cfg, arm, prompts, item, uri):
    """One input line of a Vertex batch job: ``{"request": <generateContent body>}`` with the image by GCS URI."""
    return {"request": build_request(cfg, arm, prompts, item["label_type"], file_part(uri))}


def submit_batch(cfg, arm, items, uris, auth, throttle, run_name, errlog=None):
    """Upload one arm's input JSONL and create the batch prediction job. Returns the job resource.

    UNVERIFIED against Gemini 4 on ``global``: the request body follows the documented Vertex
    ``batchPredictionJobs`` shape (``instancesFormat: jsonl``, ``gcsSource``, ``gcsDestination``);
    ``batch-check`` exists to find out whether it is accepted.
    """
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{cfg['batch']['gcs_prefix']}/{run_name}/{arm['name']}/{stamp}"
    lines = "\n".join(json.dumps(batch_line(cfg, arm, items.prompts, it, uris[it["label_uid"]]),
                                 ensure_ascii=False, separators=(",", ":")) for it in items.rows) + "\n"
    in_uri = gcs_upload(cfg, auth, throttle, f"{base}/input.jsonl", lines.encode(), "application/jsonl", errlog)
    out_prefix = f"gs://{cfg['batch']['gcs_bucket']}/{base}/output"
    body = {"displayName": f"tagger-teacher-{run_name}-{arm['name']}-{stamp}",
            "model": f"publishers/google/models/{arm['model']}",
            "inputConfig": {"instancesFormat": "jsonl", "gcsSource": {"uris": [in_uri]}},
            "outputConfig": {"predictionsFormat": "jsonl", "gcsDestination": {"outputUriPrefix": out_prefix}}}
    if cfg["generation"].get("billing_labels"):
        body["labels"] = {"experiment": "tagger-teacher-pilot", "arm": arm["name"]}
    _, job = http_json("POST", batch_jobs_url(cfg), auth, throttle, cfg["online"], body=body, errlog=errlog,
                       project=cfg["project"]["project"], retry_read_timeout=False, retry_ambiguous=False)
    return job, f"{base}/output"


def batch_output_uid(line, uri_to_uid):
    """``label_uid`` of a batch output line, found from the image URI in the echoed request.

    Vertex batch output repeats the input request next to its response; the crop's object name is
    unique per ``label_uid``, so no separate key field is needed (whether Vertex passes custom
    top-level fields through was not verified).
    """
    for content in (line.get("request") or {}).get("contents") or []:
        for part in content.get("parts") or []:
            fd = part.get("fileData") or part.get("file_data") or {}
            uri = fd.get("fileUri") or fd.get("file_uri")
            if uri in uri_to_uid:
                return uri_to_uid[uri]
    return None
