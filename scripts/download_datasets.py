#!/usr/bin/env python
"""Download the open datasets for the proposal
"Evidence-Grounded Multimodal Large Language Models" -- reduced version (~6 GB on disk).

Only data the experiments use is downloaded:
  * all test sets in full (POPE, AMBER, HallusionBench, MHaluBench image-to-text, ChartQA val/test)
  * COCO val2014: only the images referenced by POPE, M-HalDetect and MHaluBench
  * COCO train2014: a 20K-image subset that also has Visual Genome annotations (Phase 1)
  * Visual Genome: annotations only (its images are the COCO images above)
  * RDD2022: only the United States files, pulled out of the remote zip
  * InfoSeek: a 2K-question val subset, its images streamed out of one OVEN shard,
    and Wikipedia passages for its entities as of 2022-10-01 (the InfoSeek KB date)

    python scripts/download_datasets.py               # everything
    python scripts/download_datasets.py --list
    python scripts/download_datasets.py --only coco splits
    python scripts/download_datasets.py --coco-train 30000   # grow the subset later

Re-running is safe: finished files are skipped, partial downloads resume.
Requirements: pip install requests huggingface_hub gdown
InfoSeek images need a Hugging Face login and accepted terms (see infoseek_images).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import subprocess
import tarfile
import time
import zipfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import requests

UA = "MLFinalProject-dataset-downloader/1.0 (academic research; python-requests)"
CHUNK = 8 * 1024 * 1024
COCO_VAL_RE = re.compile(r"COCO_val2014_(\d{12})")


@dataclass
class Cfg:
    root: Path
    keep: bool          # keep archives after extraction
    coco_train: int     # COCO train2014 images for Phase 1
    infoseek_n: int     # InfoSeek val questions
    seed: int
    limit: int | None   # cap per-step file counts (quick testing only)


# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def fetch(url: str, dest: Path) -> Path:
    """HTTP download with resume. The file appears at `dest` only when complete."""
    if dest.exists():
        print(f"  [skip] {dest.name} already downloaded")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    pos = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": UA, **({"Range": f"bytes={pos}-"} if pos else {})}

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # .part already complete
            part.rename(dest)
            return dest
        r.raise_for_status()
        if pos and r.status_code == 200:  # server ignored Range: start over
            pos = 0
        total = int(r.headers.get("content-length", 0)) + pos
        print(f"  downloading {dest.name} ({human(total) if total else 'unknown size'})")
        done, last = pos, -1
        with open(part, "ab" if pos else "wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if total and (pct := done * 100 // total) != last:
                    print(f"\r    {pct:3d}%  {human(done)} / {human(total)}", end="", flush=True)
                    last = pct
        print()
    if total and part.stat().st_size != total:
        raise IOError(f"{dest.name}: incomplete download. Re-run to resume.")
    part.rename(dest)
    return dest


def fetch_many(items: list[tuple[str, Path]], label: str, workers: int = 16) -> None:
    """Download many small files in parallel; skips files that exist."""
    todo = [(u, p) for u, p in items if not p.exists()]
    print(f"  {label}: {len(items)} files, {len(items) - len(todo)} already present, {len(todo)} to fetch")
    if not todo:
        return
    sess = requests.Session()
    sess.headers["User-Agent"] = UA

    def one(url: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                r = sess.get(url, timeout=60)
                r.raise_for_status()
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return len(r.content)
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        return 0

    done = failed = nbytes = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, u, p) for u, p in todo]
        for f in as_completed(futs):
            try:
                nbytes += f.result()
            except Exception:
                failed += 1
            done += 1
            if done % 200 == 0 or done == len(todo):
                print(f"\r    {done}/{len(todo)}  {human(nbytes)}", end="", flush=True)
    print()
    if failed:
        raise IOError(f"{failed} {label} files failed. Re-run to retry them.")


def unzip(archive: Path, out_dir: Path, keep: bool) -> None:
    """Extract a local zip (zipfile strips absolute paths and '..')."""
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        print(f"  [skip] {archive.name} already extracted")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  extracting {archive.name}")
    with zipfile.ZipFile(archive) as z:
        z.extractall(out_dir)
    marker.touch()
    if not keep:
        archive.unlink()


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests.
    Lets zipfile read the central directory and selected members of a remote
    zip without downloading the whole archive."""

    def __init__(self, url: str, block: int = 8 * 1024 * 1024):
        self.src = url
        self.block = block
        self.sess = requests.Session()
        self.sess.headers["User-Agent"] = UA
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.pos = 0
        self.fetched = 0
        self._resolve()

    def _resolve(self) -> None:
        r = self.sess.get(self.src, headers={"Range": "bytes=0-0"}, timeout=60)
        if r.status_code != 206:
            raise IOError(f"server does not support range requests ({r.status_code})")
        self.url = r.url  # follow redirects once (e.g. to a signed S3 URL)
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def _get_block(self, idx: int) -> bytes:
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]
        start = idx * self.block
        end = min(self.size, start + self.block) - 1
        for attempt in range(5):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code in (401, 403):  # signed URL expired
                    self._resolve()
                    continue
                r.raise_for_status()
                data = r.content
                if len(data) != end - start + 1:
                    raise IOError("short read")
                break
            except (requests.RequestException, IOError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        self.fetched += len(data)
        self.cache[idx] = data
        if len(self.cache) > 4:
            self.cache.popitem(last=False)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b) -> int:
        n = 0
        want = min(len(b), self.size - self.pos)
        while n < want:
            idx, off = divmod(self.pos, self.block)
            chunk = self._get_block(idx)[off:off + want - n]
            b[n:n + len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n


def remote_unzip(url: str, out_dir: Path, only, tag: str, limit: int | None = None) -> None:
    """Extract only the members of a remote zip for which only(name) is True."""
    marker = out_dir / f".extracted_{tag}"
    if marker.exists():
        print(f"  [skip] {tag} already extracted")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    rf = HttpRangeFile(url)
    with zipfile.ZipFile(rf) as z:
        members = sorted((i for i in z.infolist() if not i.is_dir() and only(i.filename)),
                         key=lambda i: i.header_offset)
        if limit:
            members = members[:limit]
        need = sum(i.compress_size for i in members)
        print(f"  {tag}: extracting {len(members)} files ({human(need)}) from a {human(rf.size)} remote zip")
        for k, info in enumerate(members, 1):
            z.extract(info, out_dir)
            if k % 500 == 0 or k == len(members):
                print(f"\r    {k}/{len(members)} files, {human(rf.fetched)} downloaded", end="", flush=True)
    print()
    if not limit:
        marker.touch()


def git_clone(url: str, dest: Path) -> None:
    if (dest / ".git").exists():
        print(f"  [skip] {dest.name} already cloned")
        return
    print(f"  cloning {url}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def hf_dataset(repo_id: str, dest: Path, allow=None) -> None:
    from huggingface_hub import snapshot_download

    print(f"  Hugging Face dataset {repo_id}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest), allow_patterns=allow)


def gdrive(file_id: str, dest: Path) -> Path:
    if dest.exists():
        print(f"  [skip] {dest.name} already downloaded")
        return dest
    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown is needed for Google Drive files: pip install gdown")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Google Drive file -> {dest.name}")
    if not gdown.download(id=file_id, output=str(dest), quiet=False):
        raise IOError(f"Google Drive download failed. Download https://drive.google.com/file/d/{file_id} "
                      f"in a browser and save it as {dest}")
    return dest


def ids_in_files(paths) -> set[int]:
    ids: set[int] = set()
    for p in paths:
        ids.update(int(m) for m in COCO_VAL_RE.findall(p.read_text(encoding="utf-8", errors="ignore")))
    return ids


def coco_image_ids(ann_file: Path) -> set[int]:
    with open(ann_file, encoding="utf-8") as f:
        return {img["id"] for img in json.load(f)["images"]}


def benchmark_files(root: Path) -> dict[str, list[Path]]:
    files = {
        "POPE": list((root / "pope" / "output" / "coco").glob("*.json")),
        "MHaluBench": list((root / "mhalubench").glob("*.json")),
        "M-HalDetect": list((root / "m_haldetect").glob("*_raw.json")),
    }
    missing = [k for k, v in files.items() if not v]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not found under {root}. "
                           f"Run: --only m_haldetect pope mhalubench")
    return files


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------
def m_haldetect(cfg: Cfg) -> None:
    """M-HalDetect: Phase 2 fine-tuning labels (images = COCO val2014, fetched by 'coco')."""
    git_clone("https://github.com/hendryx-scale/mhal-detect", cfg.root / "m_haldetect")


def pope(cfg: Cfg) -> None:
    """POPE: yes/no object-existence questions (images = COCO val2014, fetched by 'coco')."""
    git_clone("https://github.com/AoiDragon/POPE", cfg.root / "pope")


def mhalubench(cfg: Cfg) -> None:
    """MHaluBench: image-to-text claim labels + images (text-to-image part skipped: not used)."""
    hf_dataset("openkg/MHaluBench", cfg.root / "mhalubench",
               allow=["*.json", "README.md", "data/image-to-text/*"])


def visual_genome(cfg: Cfg) -> None:
    """Visual Genome: annotations only; used on images that are also COCO train2014."""
    d = cfg.root / "visual_genome"
    base = "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset"
    for name in ("image_data.json.zip", "objects.json.zip", "attributes.json.zip", "relationships.json.zip"):
        if not (d / f".extracted_{name}").exists():
            unzip(fetch(f"{base}/{name}", d / name), d, cfg.keep)


def coco(cfg: Cfg) -> None:
    """COCO 2014: annotations, benchmark val2014 images, and a train2014 subset overlapping VG."""
    d = cfg.root / "coco2014"
    remote_unzip("http://images.cocodataset.org/annotations/annotations_trainval2014.zip", d,
                 only=lambda n: re.search(r"(instances|captions)_(train|val)2014\.json$", n) is not None,
                 tag="coco_annotations")
    ann = d / "annotations"
    train_ids = coco_image_ids(ann / "captions_train2014.json")
    val_ids = coco_image_ids(ann / "captions_val2014.json")

    # val2014: every image POPE, M-HalDetect or MHaluBench refers to
    files = benchmark_files(cfg.root)
    val_need = sorted(ids_in_files(sum(files.values(), [])) & val_ids)

    # train2014: images that also carry Visual Genome attributes/relations.
    # Shuffled once with a fixed seed, so a larger --coco-train keeps the same first images.
    vg_file = cfg.root / "visual_genome" / "image_data.json"
    if not vg_file.exists():
        raise RuntimeError("Visual Genome image_data.json not found. Run: --only visual_genome")
    with open(vg_file, encoding="utf-8") as f:
        vg_coco = {im["coco_id"] for im in json.load(f) if im.get("coco_id")}
    pool = sorted(train_ids & vg_coco)
    random.Random(cfg.seed).shuffle(pool)
    train_pick = sorted(pool[:cfg.coco_train])
    (d / "train2014_subset_ids.txt").write_text("\n".join(map(str, train_pick)) + "\n", encoding="utf-8")
    print(f"  train2014 images with VG annotations: {len(pool)}; using {len(train_pick)}")

    if cfg.limit:
        val_need, train_pick = val_need[:cfg.limit], train_pick[:cfg.limit]
    img = "http://images.cocodataset.org"
    fetch_many([(f"{img}/val2014/COCO_val2014_{i:012d}.jpg", d / "val2014" / f"COCO_val2014_{i:012d}.jpg")
                for i in val_need], "val2014 benchmark images")
    fetch_many([(f"{img}/train2014/COCO_train2014_{i:012d}.jpg", d / "train2014" / f"COCO_train2014_{i:012d}.jpg")
                for i in train_pick], "train2014 subset images")


def amber(cfg: Cfg) -> None:
    """AMBER: annotations from GitHub, its own image set from Google Drive (full test set)."""
    d = cfg.root / "amber"
    git_clone("https://github.com/junyangwang0410/AMBER", d)
    if not (d / "image" / ".extracted_AMBER_images.zip").exists():
        unzip(gdrive("1MaCHgtupcZUjf007anNl4_MV0o4DjXvl", d / "AMBER_images.zip"), d / "image", cfg.keep)


def hallusionbench(cfg: Cfg) -> None:
    """HallusionBench: questions from GitHub, images from Google Drive (full test set)."""
    d = cfg.root / "hallusionbench"
    git_clone("https://github.com/tianyi-lab/HallusionBench", d)
    if (d / ".extracted_hallusion_bench.zip").exists() or (d / "hf_mirror").exists():
        print("  [skip] HallusionBench images already present")
        return
    try:
        unzip(gdrive("1eeO1i0G9BSZTE1yd5XeFwmrbe1hwyf_0", d / "hallusion_bench.zip"), d, cfg.keep)
    except Exception as e:
        # Google Drive often refuses popular files ("too many accesses"). The lmms-lab
        # mirror holds the same 1,129 questions (951 with images, 178 text-only) as parquet.
        print(f"  Google Drive failed ({str(e).splitlines()[0]}); using the Hugging Face mirror")
        hf_dataset("lmms-lab/HallusionBench", d / "hf_mirror")


def chartqa(cfg: Cfg) -> None:
    """ChartQA: val (threshold tuning) and test splits with chart images."""
    hf_dataset("HuggingFaceM4/ChartQA", cfg.root / "chartqa", allow=["data/val-*", "data/test-*", "README.md"])


def rdd2022(cfg: Cfg) -> None:
    """RDD2022 road damage: United States files only, extracted from the remote figshare zip."""
    d = cfg.root / "rdd2022"
    fetch("https://ndownloader.figshare.com/files/38030820", d / "label_map.pbtxt")
    remote_unzip("https://ndownloader.figshare.com/files/38030910", d,
                 only=lambda n: "United_States" in n, tag="rdd2022_us", limit=cfg.limit)
    for nested in d.rglob("*United_States*.zip"):  # the country data is itself a zip
        if nested.is_file() and not nested.name.startswith("."):  # skip ".extracted_*" markers
            unzip(nested, nested.parent, cfg.keep)


INFOSEEK_GS = "https://storage.googleapis.com/gresearch/open-vision-language/infoseek"


# OVEN shards are grouped by image-id prefix. InfoSeek val images have ids
# oven_04* (in shard04) and oven_05* (densest in shard08); found by sampling the shards.
OVEN_SHARD_FOR_PREFIX = {"04": "shard04", "05": "shard08"}


class _CountingReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        b[:len(data)] = data
        self.n += len(data)
        return len(data)


STALL_S = 60  # reconnect if a shard stream sends no data for this many seconds


def _tar_header_at_or_after(url: str, hdr: dict, pos: int) -> int:
    """Byte offset of the first valid tar member header at or after `pos` (on a 512-byte boundary)."""
    pos -= pos % 512
    window = 4 * 1024 * 1024
    for _ in range(16):
        r = requests.get(url, headers={**hdr, "Range": f"bytes={pos}-{pos + window - 1}"}, timeout=STALL_S)
        r.raise_for_status()
        buf = r.content
        for i in range(0, len(buf) - 511, 512):
            block = buf[i:i + 512]
            if block[257:262] != b"ustar":
                continue
            try:
                ti = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
            except tarfile.HeaderError:
                continue
            if ti.isfile() and "oven_" in ti.name:
                return pos + i
        pos += len(buf)
    raise tarfile.ReadError(f"no tar header found near byte {pos}")


def _stream_oven_shard(url, hdr, start, pos_file, need, got, have, out, target) -> None:
    """Stream one OVEN shard from byte `start` (a member header), saving needed images.
    Records the next header's offset in `pos_file` so a later run or a reconnect can resume there."""
    h = dict(hdr, Range=f"bytes={start}-") if start else hdr
    with requests.get(url, headers=h, stream=True, timeout=(30, STALL_S)) as r:
        if r.status_code in (401, 403):
            raise RuntimeError("access denied: accept the terms at https://huggingface.co/datasets/ychenNLP/oven")
        r.raise_for_status()
        if start and r.status_code != 206:
            raise RuntimeError("server ignored the byte range; delete " + str(pos_file) + " and re-run")
        cr = r.headers.get("content-range", "")       # "bytes 123-456/789"
        total = int(cr.rsplit("/", 1)[1]) if "/" in cr else int(r.headers.get("content-length", 0))
        src = _CountingReader(r.raw)
        last_saved_pos = 0
        with tarfile.open(fileobj=io.BufferedReader(src, CHUNK), mode="r|") as t:
            for m in t:
                # absolute offset of the header that follows this member
                nxt = start + m.offset_data + (m.size + 511) // 512 * 512
                if nxt - last_saved_pos >= 64 * 1024 * 1024:   # remember progress every 64 MB
                    pos_file.write_text(str(nxt))
                    last_saved_pos = nxt
                if not m.isfile():
                    continue
                base = Path(m.name).name          # e.g. 08/oven_05299499.jpg -> oven_05299499.jpg
                oid = base.split(".")[0]
                if oid not in need or oid in got:
                    continue
                data = t.extractfile(m).read()
                suffix = Path(base).suffix.lower() or ".jpg"
                (out / f"{oid}{suffix}").write_bytes(data)  # our own file name, not the archive's path
                pos_file.write_text(str(nxt))
                last_saved_pos = nxt
                got.add(oid)
                have.add(oid)
                if len(got) % 25 == 0 or len(got) >= target:
                    print(f"\r    saved {len(got)}/{target}, at {human(start + src.n)}"
                          + (f" of {human(total)}" if total else ""), end="", flush=True)
                if len(got) >= target:
                    return
        print(f"\n    reached the end of the shard with {len(got)}/{target} images")


def infoseek_images(cfg: Cfg) -> None:
    """InfoSeek images: stream OVEN shards, keep only val-question images (stratified by id prefix).
    Needs: accept the terms at https://huggingface.co/datasets/ychenNLP/oven, then `hf auth login`."""
    from huggingface_hub import get_token, hf_hub_url

    d = cfg.root / "infoseek"
    val = load_jsonl(fetch(f"{INFOSEEK_GS}/infoseek_val.jsonl", d / "infoseek_val.jsonl"))
    need = {q["image_id"] for q in val}
    out = d / "images"
    out.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in out.glob("oven_*")}

    # Split the image target across prefixes in proportion to val questions, so the
    # subset keeps InfoSeek's mix of source datasets. (oven_00*, ~1% of val, is skipped:
    # those images are spread thinly over other shards.)
    total_target = cfg.limit or cfg.infoseek_n
    q_per_prefix = Counter(q["image_id"][5:7] for q in val if q["image_id"][5:7] in OVEN_SHARD_FOR_PREFIX)
    n_q = sum(q_per_prefix.values())
    targets = {p: round(total_target * c / n_q) for p, c in q_per_prefix.items()}

    token = get_token()
    if not token and any(sum(h[5:7] == p for h in have) < t for p, t in targets.items()):
        raise RuntimeError("not logged in to Hugging Face. Accept the terms at "
                           "https://huggingface.co/datasets/ychenNLP/oven, run `hf auth login`, then re-run "
                           "with --only infoseek_images infoseek")
    hdr = {"Authorization": f"Bearer {token}", "User-Agent": UA}

    for prefix, target in targets.items():
        got = {h for h in have if h[5:7] == prefix}
        shard = OVEN_SHARD_FOR_PREFIX[prefix]
        if len(got) >= target:
            print(f"  [skip] {len(got)} oven_{prefix}* images already present")
            continue
        print(f"  oven_{prefix}* images: have {len(got)}, want {target}; streaming {shard}.tar "
              f"(stops early; only matches are saved)")
        url = hf_hub_url("ychenNLP/oven", f"{shard}.tar", repo_type="dataset")
        pos_file = out / f".{shard}.offset"   # where in the shard the last run got to
        for attempt in range(1, 21):
            start = int(pos_file.read_text()) if pos_file.exists() else 0
            try:
                if start:
                    start = _tar_header_at_or_after(url, hdr, start)
                    print(f"    resuming {shard}.tar at {human(start)} (skipping what earlier runs read)")
                _stream_oven_shard(url, hdr, start, pos_file, need, got, have, out, target)
                break
            except (requests.RequestException, tarfile.ReadError, OSError, EOFError) as e:
                # A stalled or dropped connection lands here (read timeout: STALL_S without data).
                if attempt == 20:
                    raise
                print(f"\n    connection problem ({type(e).__name__}); reconnecting from the saved position "
                      f"in 10 s (try {attempt + 1}/20)")
                time.sleep(10)
        print()
    print(f"  {len(have)} InfoSeek images in {out}")


class _Paragraphs(HTMLParser):
    """Collect plain text of <p> elements, skipping footnote markers and styles."""

    def __init__(self):
        super().__init__()
        self.paras, self.buf, self.in_p, self.skip = [], [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.in_p += 1
        elif tag in ("sup", "style", "script"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag == "p" and self.in_p:
            self.in_p -= 1
            text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            if text:
                self.paras.append(text)
            self.buf = []
        elif tag in ("sup", "style", "script") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if self.in_p and not self.skip:
            self.buf.append(data)


def wiki_api(sess: requests.Session, url: str, params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": 2}
    last = ""
    for attempt in range(10):                       # waits add up to ~6 minutes
        try:
            r = sess.get(url, params=params, timeout=180)  # rendering an old revision can be slow
        except requests.RequestException as e:
            last = type(e).__name__
            time.sleep(min(60, 2 ** attempt))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            last = f"HTTP {r.status_code}"
            time.sleep(int(r.headers.get("retry-after", 0) or 0) or min(60, 2 ** attempt))
            continue
        r.raise_for_status()
        data = r.json()
        if "error" in data:                         # e.g. maxlag / ratelimited come back as JSON errors
            last = data["error"].get("code", "api error")
            if last in ("permissiondenied", "nosuchrevid", "missingtitle", "invalidtitle"):
                raise PermissionError(last)         # permanent (e.g. a hidden revision): don't retry
            time.sleep(min(60, 2 ** attempt))
            continue
        return data
    what = params.get("titles") or params.get("oldid") or params.get("action")
    raise IOError(f"{url.split('/')[2]} kept failing for {what} (last error: {last})")


def infoseek(cfg: Cfg) -> None:
    """InfoSeek: val subset + Wikipedia passages for its entities as of 2022-10-01 (replaces 7.4 GB Wiki6M)."""
    d = cfg.root / "infoseek"
    val = load_jsonl(fetch(f"{INFOSEEK_GS}/infoseek_val.jsonl", d / "infoseek_val.jsonl"))
    kb = {r["data_id"]: r for r in load_jsonl(fetch(f"{INFOSEEK_GS}/infoseek_val_withkb.jsonl",
                                                     d / "infoseek_val_withkb.jsonl"))}

    # Subset: questions whose image we have (if infoseek_images ran), else a seeded sample.
    imgs = {p.stem: p.name for p in (d / "images").glob("oven_*")}
    pool = [q for q in val if q["data_id"] in kb and (not imgs or q["image_id"] in imgs)]
    if not imgs:
        print("  NOTE: no InfoSeek images yet; sampling questions without them. "
              "Run infoseek_images, then re-run infoseek.")
    random.Random(cfg.seed).shuffle(pool)
    subset = pool[:cfg.limit or cfg.infoseek_n]
    with open(d / "infoseek_val_subset.jsonl", "w", encoding="utf-8") as f:
        for q in subset:
            row = {**q, "entity_id": kb[q["data_id"]]["entity_id"],
                   "entity_text": kb[q["data_id"]]["entity_text"], "image_file": imgs.get(q["image_id"])}
            f.write(json.dumps(row) + "\n")
    print(f"  subset: {len(subset)} questions -> infoseek_val_subset.jsonl")

    # Wikipedia passages, as of the InfoSeek KB snapshot date.
    out_file = d / "wiki_2022_subset.jsonl"
    done = {json.loads(line)["wikidata_id"] for line in open(out_file, encoding="utf-8")} if out_file.exists() else set()
    qids = sorted({kb[q["data_id"]]["entity_id"] for q in subset} - done)
    print(f"  Wikipedia: {len(done)} entities already saved, {len(qids)} to fetch")
    if not qids:
        return
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    titles: dict[str, str] = {}
    lookup_failed = 0
    for i in range(0, len(qids), 50):
        try:
            ents = wiki_api(sess, "https://www.wikidata.org/w/api.php",
                            {"action": "wbgetentities", "ids": "|".join(qids[i:i + 50]),
                             "props": "sitelinks", "sitefilter": "enwiki"})["entities"]
        except IOError as e:                      # skip this batch; a re-run picks it up
            print(f"    {e}; skipping {len(qids[i:i + 50])} entities for now")
            lookup_failed += len(qids[i:i + 50])
            continue
        for q, e in ents.items():
            if t := e.get("sitelinks", {}).get("enwiki", {}).get("title"):
                titles[q] = t

    def page(q: str, title: str) -> dict | None:
        api = "https://en.wikipedia.org/w/api.php"
        # Latest revision on or before 2022-10-01; if the page did not exist then
        # (e.g. created or renamed later) or that revision is hidden, the first readable one after.
        for direction in ("older", "newer"):
            pages = wiki_api(sess, api, {"action": "query", "prop": "revisions", "titles": title, "redirects": 1,
                                         "rvlimit": 5, "rvdir": direction, "rvstart": "2022-10-01T00:00:00Z",
                                         "rvprop": "ids|timestamp"})["query"]["pages"]
            for rev in (pages[0].get("revisions") or []) if pages else []:
                try:
                    html = wiki_api(sess, api, {"action": "parse", "oldid": rev["revid"], "prop": "text",
                                                "disableeditsection": 1, "disablelimitreport": 1})["parse"]["text"]
                except PermissionError:
                    continue
                p = _Paragraphs()
                p.feed(html)
                return {"wikidata_id": q, "title": title, "revid": rev["revid"],
                        "timestamp": rev["timestamp"], "paragraphs": p.paras}
        # Last resort: old revisions all hidden (deleted history) -> the current version.
        try:
            parsed = wiki_api(sess, api, {"action": "parse", "page": title, "redirects": 1, "prop": "text|revid",
                                          "disableeditsection": 1, "disablelimitreport": 1})["parse"]
        except PermissionError:
            return None
        p = _Paragraphs()
        p.feed(parsed["text"])
        return {"wikidata_id": q, "title": title, "revid": parsed.get("revid"),
                "timestamp": "current (older revisions hidden)", "paragraphs": p.paras}

    missing = 0
    with open(out_file, "a", encoding="utf-8") as f, ThreadPoolExecutor(2) as ex:
        futs = {ex.submit(page, q, t): q for q, t in titles.items()}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception:
                row = None
            if row and row["paragraphs"]:
                f.write(json.dumps(row) + "\n")
            else:
                missing += 1
            if k % 50 == 0 or k == len(futs):
                print(f"\r    {k}/{len(futs)} pages", end="", flush=True)
    print(f"\n  saved to {out_file.name}; {len(qids) - len(titles) - lookup_failed} entities have no English "
          f"article, {missing + lookup_failed} failed (re-run infoseek to retry them)")


def splits(cfg: Cfg) -> None:
    """Write image-ID lists so no test image is used for training (proposal Sec. 6.1.1)."""
    root, out = cfg.root, cfg.root / "splits"
    out.mkdir(parents=True, exist_ok=True)
    files = benchmark_files(root)
    test_ids = ids_in_files(files["POPE"]) | ids_in_files(files["MHaluBench"])
    mhal_ids = ids_in_files(files["M-HalDetect"])
    drop = mhal_ids & test_ids

    subset_file = root / "coco2014" / "train2014_subset_ids.txt"
    if not subset_file.exists():
        raise RuntimeError("COCO train subset list not found. Run: --only coco")
    train_subset = {int(x) for x in subset_file.read_text().split()} - test_ids
    with open(root / "visual_genome" / "image_data.json", encoding="utf-8") as f:
        vg_pairs = sorted((im["image_id"], im["coco_id"]) for im in json.load(f)
                          if im.get("coco_id") in train_subset)

    def write(name: str, lines) -> None:
        (out / name).write_text("\n".join(map(str, lines)) + "\n", encoding="utf-8")

    write("test_coco_ids.txt", sorted(test_ids))
    write("mhaldetect_drop_ids.txt", sorted(drop))
    write("synthetic_coco_ids.txt", sorted(train_subset))
    write("synthetic_vg_to_coco.tsv", [f"{v}\t{c}" for v, c in vg_pairs])
    print(f"  test COCO images (POPE + MHaluBench): {len(test_ids)}")
    print(f"  M-HalDetect images: {len(mhal_ids)}; overlapping a test set -> drop from Phase 2: {len(drop)}")
    print(f"  Phase 1 COCO images: {len(train_subset)}; with VG annotations: {len(vg_pairs)}")
    print(f"  written to {out}")


# ----------------------------------------------------------------------------
# Order matters: coco needs the benchmark files and VG; infoseek uses infoseek_images.
DATASETS = {
    "m_haldetect":     (m_haldetect,     "25 MB"),
    "pope":            (pope,            "65 MB"),
    "mhalubench":      (mhalubench,      "90 MB"),
    "visual_genome":   (visual_genome,   "220 MB"),
    "coco":            (coco,            "~4 GB (20K train + benchmark val)"),
    "amber":           (amber,           "~0.5-1 GB"),
    "hallusionbench":  (hallusionbench,  "~0.3 GB"),
    "chartqa":         (chartqa,         "140 MB"),
    "rdd2022":         (rdd2022,         "~0.4 GB"),
    "infoseek_images": (infoseek_images, "~0.3 GB kept (HF login)"),
    "infoseek":        (infoseek,        "~60 MB"),
    "splits":          (splits,          "-"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent / "data"),
                    help="where to store data (default: <project>/data)")
    ap.add_argument("--only", nargs="+", choices=list(DATASETS), help="run only these steps")
    ap.add_argument("--coco-train", type=int, default=20000, help="COCO train2014 images for Phase 1 (default 20000)")
    ap.add_argument("--infoseek-n", type=int, default=2000, help="InfoSeek val questions (default 2000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-archives", action="store_true", help="keep .zip files after extracting")
    ap.add_argument("--limit", type=int, help=argparse.SUPPRESS)  # testing: cap file counts per step
    ap.add_argument("--list", action="store_true", help="list steps and exit")
    args = ap.parse_args()

    if args.list:
        for name, (fn, size) in DATASETS.items():
            print(f"{name:16s} {size:34s} {fn.__doc__.splitlines()[0]}")
        return

    cfg = Cfg(Path(args.root).resolve(), args.keep_archives, args.coco_train, args.infoseek_n,
              args.seed, args.limit)
    cfg.root.mkdir(parents=True, exist_ok=True)
    print(f"Data root: {cfg.root}  (free space: {human(shutil.disk_usage(cfg.root).free)})")

    failed = []
    for name in args.only or list(DATASETS):
        print(f"\n=== {name} ===")
        try:
            DATASETS[name][0](cfg)
        except Exception as e:  # keep going; report at the end
            print(f"  FAILED: {e}")
            failed.append(name)

    if failed:
        print(f"\nFinished with failures: {', '.join(failed)}\nFix the cause, then re-run: "
              f"python scripts/download_datasets.py --only {' '.join(failed)}")
    else:
        print("\nDone.")


if __name__ == "__main__":
    main()
