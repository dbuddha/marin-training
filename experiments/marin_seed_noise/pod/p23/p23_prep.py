import fnmatch
import gzip
import hashlib
import inspect
import io
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import requests
import zstandard
from huggingface_hub import HfApi
from levanter.data.text._batch_tokenizer import BatchTokenizer
from levanter.store.cache import CacheMetadata, SerialCacheWriter

D = Path(__file__).resolve().parent
GS = "gs://marin-us-east5/"
NAME = "marin-community/marin-tokenizer"
SEED = 2323
M = 1.05
PJ = json.loads((D / "partitions.json").read_text())
H = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}


def tokenizer():
    import levanter.tokenizers as lt
    if "split_long_documents" in inspect.signature(lt.load_tokenizer).parameters:
        t = lt.load_tokenizer(NAME, split_long_documents=False)
    else:
        lt._safe_split_for_tokenizer = lambda s: [s]
        t = lt.load_tokenizer(NAME)
    return BatchTokenizer(t, enforce_bos=True, enforce_eos=True)


def write_cache(path, chunks, bt):
    n = 0
    with SerialCacheWriter(path, bt.output_exemplar, metadata=CacheMetadata(preprocessor_metadata=bt.metadata)) as w:
        for ids in chunks:
            w.write_batch([{"input_ids": np.asarray(x, dtype=np.int32)} for x in ids])
            n += sum(len(x) for x in ids)
    return n


def local(p, root):
    return os.path.join(root, p.removeprefix(GS))


def uncheatable(cfg, root):
    bt, u, out = tokenizer(), PJ["uncheatable"], {}
    comps = json.loads(Path(cfg).read_text())["data"]["components"]
    for s, sha in u["files"].items():
        raw = requests.get(f"https://raw.githubusercontent.com/{u['repo']}/{u['commit']}/data/{s}_20250901to20250914.json", timeout=300).content
        assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == sha, s
        docs = [{"text": x} for x in json.loads(raw)]
        assert all(isinstance(d["text"], str) and d["text"].strip() for d in docs), s
        path = os.path.join(local(comps[f"uncheatable_eval/{s}"]["cache_dir"], root), "validation")
        out[s] = {"docs": len(docs), "tokens": write_cache(path, ([x["input_ids"] for x in bt(docs[i:i + 256])] for i in range(0, len(docs), 256)), bt)}
        print("uncheatable", s, out[s], flush=True)
    return out


def hf_files(repo, rev):
    return sorted(HfApi().list_repo_files(repo, repo_type="dataset", revision=rev))


def stream_lines(url, kind):
    r = requests.get(url, headers=H if "huggingface" in url else {}, stream=True, timeout=300)
    r.raise_for_status()
    r.raw.decode_content = True
    f = zstandard.ZstdDecompressor().stream_reader(r.raw) if kind == "zst" else gzip.GzipFile(fileobj=r.raw)
    for line in io.TextIOWrapper(f, encoding="utf-8"):
        if line.strip():
            yield json.loads(line)["text"]
    r.close()


def swh(row):
    r = requests.get(f"https://softwareheritage.s3.amazonaws.com/content/{row['blob_id']}", timeout=120)
    if r.status_code != 200:
        return None
    b = gzip.decompress(r.content)
    for e in [row["src_encoding"], "utf-8"]:
        try:
            t = b.decode(e)
            break
        except (LookupError, UnicodeDecodeError, TypeError):
            t = None
    t = t if t is not None else b.decode(row["src_encoding"] or "utf-8", errors="ignore")
    return t if t.strip() else None


def parquet_groups(url, rng, cols):
    import fsspec
    import pyarrow.parquet as pq
    p = pq.ParquetFile(fsspec.open(url, "rb", block_size=2**22, headers=H).open())
    for g in rng.sample(range(p.metadata.num_row_groups), p.metadata.num_row_groups):
        yield p.read_row_group(g, columns=cols).to_pylist()


def texts(name, spec, files, rng):
    k = spec["kind"]
    if k == "hf_jsonl":
        rev = PJ["dolma3_pool_rev"] if spec["repo"] == "allenai/dolma3_pool" else PJ["dolmino_rev"]
        fs = [f for f in files[spec["repo"]] if any(fnmatch.fnmatch(f, g) for g in spec["globs"])]
        assert fs, name
        for f in rng.sample(fs, len(fs)):
            yield from stream_lines(f"https://huggingface.co/datasets/{spec['repo']}/resolve/{rev}/{f}", "zst")
    elif k == "olmo":
        fs = [u for u in files["olmo"] if f"/dolma-v1_7/{spec['prefix']}" in u]
        for u in rng.sample(fs, len(fs)):
            yield from stream_lines(u, "gz")
    elif k == "finemath":
        fs = [f for f in files["finemath"] if f.startswith("finemath-3plus/") and f.endswith(".parquet")]
        for f in rng.sample(fs, len(fs)):
            for rows in parquet_groups(f"https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/{PJ['finemath_rev']}/{f}", rng, ["text"]):
                yield from (r["text"] for r in rows)
    elif k == "stack_edu":
        fs = [f for f in files["stack_edu"] if f.startswith(spec["lang"] + "/") and f.endswith(".parquet")]
        with ThreadPoolExecutor(64) as ex:
            for f in rng.sample(fs, len(fs)):
                for rows in parquet_groups(f"https://huggingface.co/datasets/HuggingFaceTB/stack-edu/resolve/{PJ['stack_edu_rev']}/{f}", rng,
                                           ["blob_id", "src_encoding"]):
                    yield from (t for t in ex.map(swh, rows) if t is not None)


def init(f):
    global FILES
    FILES = f


def sample(args):
    name, spec, ratio, out = args
    files = FILES
    target = math.ceil(M * ratio * spec["tokens"])
    rng, bt, ids, n, docs = random.Random(f"{SEED}:{name}"), tokenizer(), [], 0, 0
    batch = []
    for t in texts(name, spec, files, rng):
        batch.append({"text": t})
        if len(batch) == 8:
            for x in bt(batch):
                x = x["input_ids"]
                ids.append(np.asarray(x, dtype=np.int32))
                n += len(x)
                docs += 1
            batch = []
            if n >= target:
                break
    assert n >= target, (name, n, target)
    np.save(out, np.concatenate(ids))
    np.save(out.replace(".npy", "_len.npy"), np.array([len(x) for x in ids], dtype=np.int64))
    print(f"part {name} target {target} got {n} docs {docs}", flush=True)
    return name, n, docs


def train(root, work, procs):
    w = json.loads((D / "cfg_C.json").read_text())["data"]
    ratio = w["experiment_budget"] / w["target_budget"]
    files = {"allenai/dolma3_pool": hf_files("allenai/dolma3_pool", PJ["dolma3_pool_rev"]),
             "allenai/dolma3_dolmino_pool": hf_files("allenai/dolma3_dolmino_pool", PJ["dolmino_rev"]),
             "finemath": hf_files("HuggingFaceTB/finemath", PJ["finemath_rev"]),
             "stack_edu": hf_files("HuggingFaceTB/stack-edu", PJ["stack_edu_rev"]),
             "olmo": requests.get("https://huggingface.co/datasets/allenai/dolma/resolve/7f48140530a023e9ea4c5cfb141160922727d4d3/urls/v1_7.txt",
                                  timeout=120).text.split()}
    os.makedirs(work, exist_ok=True)
    key = lambda c, p: f"{work}/{hashlib.md5(f'{c}|{p}'.encode()).hexdigest()}"
    jobs = sorted([(f"{c}|{p}", PJ["partitions"][p], ratio, key(c, p) + ".npy") for c, v in PJ["components"].items() for p in v["parts"]
                   if not os.path.exists(key(c, p) + "_len.npy")], key=lambda j: -j[1]["tokens"])
    t0 = time.time()
    with Pool(procs, initializer=init, initargs=(files,)) as pool:
        got = list(pool.imap_unordered(sample, jobs))
    print("sampled", len(got), "partitions in", round(time.time() - t0), "s", flush=True)
    bt, counts = tokenizer(), {}
    for c, v in sorted(PJ["components"].items()):
        def chunks(c=c, v=v):
            for p in v["parts"]:
                f = key(c, p)
                a, ln = np.load(f + ".npy"), np.load(f + "_len.npy")
                yield np.split(a, np.cumsum(ln)[:-1])
        counts[c] = write_cache(os.path.join(local(v["cache_dir"], root), "train"), chunks(), bt)
        print("cache", c, counts[c], flush=True)
    return counts


if __name__ == "__main__":
    mode, cfg, root, out = sys.argv[1:5]
    if mode == "unc":
        res = uncheatable(cfg, root)
    else:
        res = train(root, sys.argv[5], int(sys.argv[6]))
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))
