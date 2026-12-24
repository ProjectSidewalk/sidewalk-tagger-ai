"""Data side of the Gemini teacher pilot: HF zips, the (city, label_id) join, the sample, the crops.

Nothing in this module calls a paid API. It reads the pinned HuggingFace dataset over HTTP range
requests (so the 71 GB of zips are never downloaded whole) and Project Sidewalk's public ``rawLabels``
API, which is the only source of each label's ``pano_id``.

Project Sidewalk ``label_id`` is per city. Every table here is keyed on ``label_uid``
(``"<deployment>:<label_id>"``, e.g. ``seattle-wa:12345``), asserted unique, and every merge passes
``validate=``.
"""
import hashlib
import io
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

LABEL_TYPES = ("CurbRamp", "SurfaceProblem", "Obstacle", "Crosswalk")
#: Columns of a split CSV that are not tags. Everything after ``normalized_y`` is a tag column.
CSV_FRONT = ("filename", "normalized_x", "normalized_y")
#: Generic client name; no personal or project contact details go to outside services.
UA = {"User-Agent": "sidewalk-research-script/1.0"}
CITIES_API = "https://sidewalk-sea.cs.washington.edu/v3/api/cities?filetype=csv"
FILENAME_RE = re.compile(r"^gsv-(?P<city>.+)-(?P<label_id>\d+)-(?P<label_type>[A-Za-z]+)\.png$")


# --------------------------------------------------------------------------------------------- keys

def parse_filename(filename):
    """Split an HF crop filename into ``(hf_city, label_id, label_type)``.

    The city token uses underscores where the deployment id uses hyphens.

    >>> parse_filename("gsv-walla_walla-124-CurbRamp.png")
    ('walla-walla', 124, 'CurbRamp')
    """
    m = FILENAME_RE.match(os.path.basename(str(filename)))
    if not m:
        raise ValueError(f"not an HF crop filename: {filename!r}")
    return m["city"].replace("_", "-"), int(m["label_id"]), m["label_type"]


def make_label_uid(city, label_id):
    """``label_uid`` for one row or for two aligned Series: ``"<city>:<label_id>"``.

    >>> make_label_uid("seattle-wa", 12345)
    'seattle-wa:12345'
    """
    if isinstance(city, pd.Series):
        return city.astype(str) + ":" + label_id.astype("int64").astype(str)
    return f"{city}:{int(label_id)}"


def tag_columns(df):
    """Tag columns of a split CSV: everything after ``normalized_y`` (the rule in notebooks/evaluate.py)."""
    cols = list(df.columns)
    return cols[cols.index("normalized_y") + 1:]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------------------- zip access

class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, so ``zipfile`` can read single members of a
    remote archive. Same approach as RampNet's ``tag_benchmark_86.py``.

    ``expected_sha256`` is checked against HuggingFace's ``X-Linked-ETag`` header, which is the LFS
    sha256 of the whole file. That verifies the archive's identity without downloading it; each
    member read is additionally CRC-checked by ``zipfile``.
    """

    def __init__(self, url, expected_sha256=None, session=None, retries=4):
        import requests
        self._s = session or requests.Session()
        self._retries = retries
        head = self._s.head(url, headers=UA, allow_redirects=False, timeout=60)
        etag = (head.headers.get("X-Linked-ETag") or "").strip('"')
        if expected_sha256 is not None and etag != expected_sha256:
            raise RuntimeError(f"sha256 mismatch for {url}: HuggingFace reports {etag!r}, pinned {expected_sha256!r}")
        self._origin = url
        self._resolve()
        self.pos = 0

    def _resolve(self):
        """Follow the redirect to the CDN. The signed CDN URL expires, so this is redone on a 403."""
        r = self._s.head(self._origin, headers=UA, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n <= 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        last = None
        for attempt in range(self._retries + 1):
            try:
                r = self._s.get(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"}, timeout=180)
                if r.status_code == 403:
                    self._resolve()
                    raise IOError("signed URL expired (403); resolved again")
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end - self.pos + 1:
                    raise IOError(f"range request returned {r.status_code} with {len(r.content)} bytes")
                b[:len(r.content)] = r.content
                self.pos += len(r.content)
                return len(r.content)
            except Exception as e:  # network errors are retried a few times, slowly
                last = e
                time.sleep(min(60, 2 ** attempt))
        raise IOError(f"range read failed after {self._retries + 1} attempts: {last}")


def zip_url(cfg, label_type):
    d = cfg["dataset"]
    return f"https://huggingface.co/datasets/{d['hf_repo']}/resolve/{d['revision']}/Validated/{label_type}.zip"


def open_zip(cfg, label_type, local_dir=None):
    """Open one label type's zip: a local copy in ``local_dir`` if present, else over HTTP ranges.

    A local copy is trusted to be the pinned file only if you verified it yourself (the repo's
    ``download_and_process_test_dataset.sh`` does). The remote path checks the pinned sha256.
    """
    if local_dir:
        p = os.path.join(local_dir, f"{label_type}.zip")
        if os.path.exists(p):
            return zipfile.ZipFile(p)
    rf = RangeFile(zip_url(cfg, label_type), expected_sha256=cfg["dataset"]["zip_sha256"][label_type])
    return zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))


def _read_exact(f, off, n):
    """``n`` bytes of ``f`` at ``off``; a short read is an error, never silently truncated data."""
    f.seek(off)
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            raise IOError(f"short read: wanted {n} bytes at {off}, got {len(out)}")
        out += b
    return bytes(out)


class SpannedZip:
    """Read members of a split ("spanned") zip, the ``X.z01, X.z02, ..., X.zip`` sets that ``zip -s`` writes.

    Python's ``zipfile`` refuses these ("zipfiles that span multiple disks are not supported"). Each
    central-directory entry gives the disk (part) a member starts on and its offset within that part,
    so the absolute position is the summed size of the earlier parts plus that offset; member data may
    run across a part boundary, which reading through the concatenation handles. Zip64 is supported
    (the parts here are 48 GB). Only what the crop step needs is implemented: ``namelist()``,
    ``infolist()`` (name, sizes) and ``read(name)``, which CRC-checks like ``zipfile`` does.

    ``parts`` are seekable binary files in disk order (``.z01`` first, ``.zip`` last), for example
    ``RangeFile`` objects or local files opened ``"rb"``.
    """

    class Info:
        __slots__ = ("filename", "compress_size", "file_size", "crc", "method", "disk", "offset")

        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    def __init__(self, parts):
        import struct
        self._parts = list(parts)
        sizes = [p.seek(0, 2) for p in self._parts]
        self._cum = [0]
        for s in sizes:
            self._cum.append(self._cum[-1] + s)
        last = self._parts[-1]
        tail_n = min(sizes[-1], 65536 + 22)
        tail = _read_exact(last, sizes[-1] - tail_n, tail_n)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise RuntimeError("no end-of-central-directory record in the last part")
        (_, disk_no, disk_cd, _, n_total, cd_size, cd_off, _) = struct.unpack("<4s4H2LH", tail[i:i + 22])
        if 0xFFFF in (disk_no, disk_cd, n_total) or 0xFFFFFFFF in (cd_size, cd_off):
            loc = tail[i - 20:i]
            sig, disk_e64, off_e64, total_disks = struct.unpack("<4sLQL", loc)
            if sig != b"PK\x06\x07":
                raise RuntimeError("zip64 end-of-central-directory locator missing")
            e64 = self._read_abs(self._cum[disk_e64] + off_e64, 56)
            (sig, _, _, _, disk_no, disk_cd, _, n_total, cd_size, cd_off) = struct.unpack("<4sQ2H2L4Q", e64)
            if sig != b"PK\x06\x06":
                raise RuntimeError("zip64 end-of-central-directory record missing")
        else:
            total_disks = disk_no + 1
        if total_disks != len(self._parts):
            raise RuntimeError(f"archive says it has {total_disks} parts, {len(self._parts)} given")
        cd = self._read_abs(self._cum[disk_cd] + cd_off, cd_size)
        self._entries, pos = {}, 0
        while pos < len(cd):
            (sig, _, _, flags, method, _, _, crc, csize, usize, nlen, xlen, clen, disk, _, _, off) = \
                struct.unpack("<4s6H3L5H2L", cd[pos:pos + 46])
            if sig != b"PK\x01\x02":
                raise RuntimeError(f"bad central-directory entry at {pos}")
            raw = cd[pos + 46:pos + 46 + nlen]
            name = raw.decode("utf-8" if flags & 0x800 else "cp437")
            extra = cd[pos + 46 + nlen:pos + 46 + nlen + xlen]
            j = 0
            while j + 4 <= len(extra):  # zip64 extra field: the 8-byte values whose 4-byte fields are saturated
                hid, hlen = struct.unpack("<2H", extra[j:j + 4])
                if hid == 0x0001:
                    vals, k = extra[j + 4:j + 4 + hlen], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<L", vals[k:k + 4])[0]
                j += 4 + hlen
            self._entries[name] = self.Info(filename=name, compress_size=csize, file_size=usize, crc=crc,
                                            method=method, disk=disk, offset=off)
            pos += 46 + nlen + xlen + clen
        if len(self._entries) != n_total:
            raise RuntimeError(f"central directory lists {len(self._entries)} entries, the end record says {n_total}")

    def _read_abs(self, off, n):
        """Read ``n`` bytes at absolute offset ``off`` of the concatenated parts."""
        out = bytearray()
        while n > 0:
            k = max(i for i in range(len(self._parts)) if self._cum[i] <= off)
            take = min(n, self._cum[k + 1] - off)
            out += _read_exact(self._parts[k], off - self._cum[k], take)
            off, n = off + take, n - take
        return bytes(out)

    def namelist(self):
        return list(self._entries)

    def infolist(self):
        return list(self._entries.values())

    def read(self, name):
        import struct
        import zlib
        e = self._entries[name.filename if isinstance(name, self.Info) else name]
        start = self._cum[e.disk] + e.offset
        sig, _, _, _, _, _, _, _, _, nlen, xlen = struct.unpack("<4s5H3L2H", self._read_abs(start, 30))
        if sig != b"PK\x03\x04":
            raise RuntimeError(f"{e.filename}: no local header at its central-directory offset")
        data = self._read_abs(start + 30 + nlen + xlen, e.compress_size)
        if e.method == 8:
            data = zlib.decompress(data, -15)
        elif e.method != 0:
            raise RuntimeError(f"{e.filename}: compression method {e.method} not supported")
        if len(data) != e.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != e.crc:
            raise RuntimeError(f"{e.filename}: size or CRC mismatch")
        return data


def unvalidated_part_urls(cfg, label_type):
    """HTTP URLs of one label type's unvalidated zip parts, in disk order, with their pinned sha256."""
    d = cfg["dataset_unvalidated"]
    return [(f"https://huggingface.co/datasets/{d['hf_repo']}/resolve/{d['revision']}/{name}", d["sha256"][name])
            for name in d["parts"][label_type]]


def open_unvalidated_zip(cfg, label_type):
    """The unvalidated dataset's zip for one label type over HTTP ranges: ``zipfile`` for a single file,
    ``SpannedZip`` for a split set. Every part is checked against its pinned sha256 first."""
    parts = [RangeFile(u, expected_sha256=sha) for u, sha in unvalidated_part_urls(cfg, label_type)]
    if len(parts) == 1:
        return zipfile.ZipFile(io.BufferedReader(parts[0], buffer_size=1 << 20))
    return SpannedZip(parts)


def read_split_csvs(z, label_type, csv_sha256=None):
    """``{"train": df, "test": df}`` from a zip, each CSV checked against its pinned sha256 if given."""
    out = {}
    for name in z.namelist():
        base = os.path.basename(name)
        if base in ("train.csv", "test.csv") and "/csv/" in name:
            raw = z.read(name)
            split = base[:-4]
            want = (csv_sha256 or {}).get(f"{label_type}/{split}")
            if want and sha256_bytes(raw) != want:
                raise RuntimeError(f"{label_type}/{split}.csv sha256 {sha256_bytes(raw)} differs from pinned {want}")
            out[split] = pd.read_csv(io.BytesIO(raw))
    if set(out) != {"train", "test"}:
        raise RuntimeError(f"{label_type}: expected train.csv and test.csv, found {sorted(out)}")
    return out


# ------------------------------------------------------------------------------------------- labels

def hf_label_frame(splits, label_type, city_to_deployment):
    """Long-format-free table of one label type's HF rows with ``city``, ``label_id``, ``label_uid``.

    Tag columns are renamed ``tag:<name>`` so that four label types with overlapping tag names
    (``narrow``, ``bumpy``, ...) can share one table; a tag a type doesn't have is NaN there.
    """
    frames = []
    tags = None
    for split, df in splits.items():
        t = tag_columns(df)
        if tags is not None and t != tags:
            raise RuntimeError(f"{label_type}: tag columns differ between splits")
        tags = t
        vals = set(np.unique(df[t].values))
        if not vals <= {0, 1}:
            raise RuntimeError(f"{label_type}/{split}: tag cells are not all 0/1: {sorted(vals)[:5]}")
        d = df[list(CSV_FRONT) + t].copy()
        d.insert(0, "split", split)
        frames.append(d)
    lab = pd.concat(frames, ignore_index=True)
    parsed = [parse_filename(f) for f in lab["filename"]]
    wrong = {p[2] for p in parsed} - {label_type}
    if wrong:
        raise RuntimeError(f"{label_type} zip lists crops of other types: {wrong}")
    hf_city = pd.Series([p[0] for p in parsed], index=lab.index)
    unknown = set(hf_city) - set(city_to_deployment)
    if unknown:
        raise RuntimeError(f"unmapped HF city tokens: {sorted(unknown)}; add them to [dataset.city_to_deployment]")
    lab.insert(1, "label_type", label_type)
    lab.insert(2, "city", hf_city.map(city_to_deployment))
    lab.insert(3, "label_id", [p[1] for p in parsed])
    lab.insert(4, "label_uid", make_label_uid(lab["city"], lab["label_id"]))
    return lab.rename(columns={t: f"tag:{t}" for t in tags}), tags


def fetch_raw_labels(city, label_type, dest, base_url, pause_s=2.0):
    """Download one deployment's ``rawLabels`` CSV for one label type from the public API to ``dest``.

    One request per (city, label type), run one after another with a pause; the result is cached on
    disk and never fetched twice. The production servers are shared, so this must stay sequential.
    """
    import requests
    url = f"{base_url.rstrip('/')}/v3/api/rawLabels?filetype=csv&labelType={label_type}"
    r = requests.get(url, headers=UA, timeout=900)
    r.raise_for_status()
    if not r.content.startswith(b"label_id,"):
        raise RuntimeError(f"{url} did not return a rawLabels CSV (starts {r.content[:60]!r})")
    tmp = dest + ".part"
    with open(tmp, "wb") as fh:
        fh.write(r.content)
    os.replace(tmp, dest)
    time.sleep(pause_s)


def deployment_urls():
    """``{city_id: base_url}`` from Project Sidewalk's public cities API."""
    import requests
    r = requests.get(CITIES_API, headers=UA, timeout=60)
    r.raise_for_status()
    c = pd.read_csv(io.StringIO(r.text))
    return {row.city_id: row.url for row in c.itertuples() if isinstance(row.url, str)}


RAW_USECOLS = ["label_id", "pano_id", "label_type", "time_created", "latitude", "longitude"]


def load_raw_labels(raw_dir, pairs, fetch=False):
    """Concatenate cached ``rawLabels`` CSVs into one frame keyed on ``(city, label_id)``.

    ``pairs`` lists the ``(deployment id, label type)`` combinations to load, one cached CSV each.
    ``label_id`` is unique within a deployment across label types, so one frame can hold all types;
    the uniqueness of ``(city, label_id)`` is asserted, not assumed.
    """
    urls = None
    frames = []
    os.makedirs(raw_dir, exist_ok=True)
    for city, lt in pairs:
        p = os.path.join(raw_dir, f"{city}__rawLabels__{lt}.csv")
        if not os.path.exists(p):
            if not fetch:
                raise SystemExit(f"missing {p}; pass --fetch to pull it from the public rawLabels API")
            urls = urls or deployment_urls()
            base = urls.get(city, f"https://sidewalk-{city}.cs.washington.edu")
            print(f"  fetching rawLabels {city} {lt} ...", flush=True)
            fetch_raw_labels(city, lt, p, base)
        r = pd.read_csv(p, usecols=RAW_USECOLS)
        r.insert(0, "city", city)
        frames.append(r)
    live = pd.concat(frames, ignore_index=True)
    dup = live[live.duplicated(["city", "label_id"], keep=False)]
    if len(dup):
        raise RuntimeError(f"duplicate (city, label_id) in rawLabels: {dup.head().to_dict('records')}")
    return live


def join_panos(lab, live):
    """Attach ``pano_id``, ``time_created``, ``lat``, ``lng`` to the HF rows on ``(city, label_id)``.

    A label with no live row (deleted since the 2024 freeze) keeps a missing ``pano_id`` and is
    reported by the caller; it is never dropped silently. A live row whose label type differs from
    the HF filename's is an error: it would mean the key joined two different labels.
    """
    if not lab["label_uid"].is_unique:
        dup = lab[lab["label_uid"].duplicated(keep=False)]["label_uid"].head().tolist()
        raise RuntimeError(f"duplicate label_uid in the HF CSVs: {dup}")
    live = live.rename(columns={"label_type": "live_label_type", "latitude": "lat", "longitude": "lng"})
    out = lab.merge(live, on=["city", "label_id"], how="left", validate="one_to_one")
    bad = out[out["live_label_type"].notna() & (out["live_label_type"] != out["label_type"])]
    if len(bad):
        raise RuntimeError(f"label type differs between HF filename and rawLabels for {bad['label_uid'].head().tolist()}")
    assert len(out) == len(lab) and out["label_uid"].is_unique
    return out.drop(columns="live_label_type")


def add_leak_flags(lab):
    """Flag each row's panorama as shared with the train split.

    ``pano_in_train_same_type``: the panorama carries a train label of the same label type (the
    definition RampNet's CurbRamp benchmark used, and the default). ``pano_in_train_any_type``: it
    carries a train label of any of the four types. That is much stricter, because crosswalks and
    curb ramps sit at the same corners (in Walla Walla all 8 test crosswalks share a panorama with
    some train label); it is the right definition only for a student that shares one trunk across
    types. Both ``leakfree_test_same_type`` and ``leakfree_test_any_type`` are written; the sample
    step picks one (``[sampling].leak_scope``). Rows with no ``pano_id`` are ``pano_unknown`` and
    are never leak-free. ``pano_id`` is Google's and globally unique, so no city is needed here.
    """
    lab = lab.copy()
    train = lab[(lab["split"] == "train") & lab["pano_id"].notna()]
    any_panos = set(train["pano_id"])
    lab["pano_unknown"] = lab["pano_id"].isna()
    lab["pano_in_train_any_type"] = lab["pano_id"].isin(any_panos)
    same = np.zeros(len(lab), dtype=bool)
    for lt, g in train.groupby("label_type"):
        m = (lab["label_type"] == lt).values
        same[m] = lab.loc[m, "pano_id"].isin(set(g["pano_id"])).values
    lab["pano_in_train_same_type"] = same
    known_test = (lab["split"] == "test") & ~lab["pano_unknown"]
    lab["leakfree_test_same_type"] = known_test & ~lab["pano_in_train_same_type"]
    lab["leakfree_test_any_type"] = known_test & ~lab["pano_in_train_any_type"]
    return lab


# ----------------------------------------------------------------------------------------- sampling

def stable_uniform(seed, label_uid):
    """A uniform number in [0, 1) that depends only on ``(seed, label_uid)``, not on row order.

    >>> 0.0 <= stable_uniform(1, "seattle-wa:12345") < 1.0
    True
    """
    h = hashlib.sha256(f"{seed}:{label_uid}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def inclusion_probabilities(tag_matrix, base, min_pos):
    """Inclusion probability per row for one label type.

    Each row starts at its ``base`` probability. A row carrying tag ``t`` is raised to
    ``min(1, min_pos / N_t)``, where ``N_t`` is the tag's positives among rows with ``base > 0``, so a
    tag with ``N_t <= min_pos`` has all of its positives taken and a common tag is left near ``base``.

    Args:
        tag_matrix: (n, k) array of 0/1 (NaN allowed, treated as 0).
        base: (n,) array of base probabilities in [0, 1]; 0 puts a row outside the pool.
        min_pos: target number of positives per tag.
    """
    y = np.nan_to_num(np.asarray(tag_matrix, dtype=float)) > 0
    base = np.asarray(base, dtype=float)
    pi = base.copy()
    in_pool = base > 0
    for j in range(y.shape[1]):
        pos = y[:, j] & in_pool
        n_t = int(pos.sum())
        if n_t:
            pi[pos] = np.maximum(pi[pos], min(1.0, min_pos / n_t))
    return pi


def solve_base(tag_matrix, rel, target_n, min_pos):
    """Scale ``b`` such that ``sum(inclusion_probabilities(tags, b * rel, min_pos)) == target_n``.

    ``rel`` gives each row's base probability relative to the others (1 for the core pool, a smaller
    number for supplementary rows, 0 for rows outside the pool). Returns ``b`` capped so that no base
    probability exceeds 1; if the pool is smaller than ``target_n`` everything in it is taken.
    """
    rel = np.asarray(rel, dtype=float)
    if not len(rel) or rel.max() <= 0:
        return 0.0
    hi = 1.0 / rel.max()

    def expected(b):
        return inclusion_probabilities(tag_matrix, np.minimum(1.0, b * rel), min_pos).sum()

    if expected(hi) <= target_n:
        return hi
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expected(mid) < target_n:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def pool_relative_base(lab, pool, other_ratio):
    """Relative base probability per row for a named pool.

    ``leakfree-test``: test rows whose panorama is known and carries no train label. ``test``: every
    test row. ``all``: every row, with rows outside the leak-free test set at ``other_ratio``.
    """
    core = lab["leakfree_test"].values.astype(float)
    if pool == "leakfree-test":
        return core
    if pool == "test":
        return (lab["split"] == "test").values.astype(float)
    if pool == "all":
        return np.where(core > 0, 1.0, float(other_ratio))
    raise ValueError(f"unknown pool {pool!r}")


def draw_sample(lab, tags_by_type, pool, target_n, min_pos, seed, other_ratio=0.25):
    """Poisson sample with known inclusion probabilities, per label type.

    A row is included when ``stable_uniform(seed, label_uid) < pi``. The draw is therefore
    reproducible, independent of row order, and each row's ``pi`` is exact, which is what lets the
    scorer undo the oversampling of rare-tag positives (weight ``1 / pi``). The realised sample size
    varies around ``target_n``.

    Returns the sampled rows with ``pi``, ``weight`` and ``u`` columns, sorted by ``u`` within each
    label type so that ``--limit N`` takes a random subset.
    """
    out = []
    for lt, tags in tags_by_type.items():
        g = lab[lab["label_type"] == lt].copy()
        if not g["label_uid"].is_unique:
            raise RuntimeError("duplicate label_uid")
        rel = pool_relative_base(g, pool, other_ratio)
        y = g[[f"tag:{t}" for t in tags]].values
        b = solve_base(y, rel, target_n[lt], min_pos)
        g["pi"] = inclusion_probabilities(y, np.minimum(1.0, b * rel), min_pos)
        g["u"] = [stable_uniform(seed, uid) for uid in g["label_uid"]]
        s = g[g["u"] < g["pi"]].copy()
        s["weight"] = 1.0 / s["pi"]
        out.append(s.sort_values("u"))
    samp = pd.concat(out, ignore_index=True)
    assert samp["label_uid"].is_unique
    return samp


def positive_counts(df, tags_by_type):
    """Per (label_type, tag): rows and positives in ``df``, as a tidy frame."""
    rows = []
    for lt, tags in tags_by_type.items():
        g = df[df["label_type"] == lt]
        for t in tags:
            rows.append({"label_type": lt, "tag": t, "n": len(g), "positives": int(np.nansum(g[f"tag:{t}"].values))})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------------------------- crops

def centered_crop(img, nx, ny, size, pad_gray=127):
    """Square ``size`` px window centred on the label point, padded with grey where it leaves the image.

    The tagger's ``crop.py`` clamps its window to the image, which moves the label off-centre near an
    edge. The prompt tells the model the feature is at the exact centre, so this pads instead.

    Returns ``(crop, pad_frac)`` where ``pad_frac`` is the share of the window that is padding.
    """
    from PIL import Image
    w, h = img.size
    cx, cy = int(round(nx * w)), int(round(ny * h))
    half = size // 2
    left, top = cx - half, cy - half
    box = (max(0, left), max(0, top), min(w, left + size), min(h, top + size))
    out = Image.new("RGB", (size, size), (pad_gray,) * 3)
    piece = img.convert("RGB").crop(box)
    out.paste(piece, (box[0] - left, box[1] - top))
    pad_frac = 1.0 - (piece.size[0] * piece.size[1]) / float(size * size)
    return out, pad_frac


def crop_name(row):
    """Local and GCS file name of a crop; it encodes the full key, so a batch output line can be matched
    back to its ``label_uid`` from the image URI alone."""
    return f"{row['city']}__{int(row['label_id'])}__{row['label_type']}.jpg"


def jpeg_bytes(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
