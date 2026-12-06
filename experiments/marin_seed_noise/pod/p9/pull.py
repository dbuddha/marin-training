import json, os, sys, time
from pathlib import Path
sys.path.insert(0, '/Users/deepak/dev/personal/cs221/marin-training/experiments/marin_seed_noise')
from p9_extract import extract
from huggingface_hub import HfApi, hf_hub_download
OUT = Path('/Users/deepak/dev/personal/cs221/marin-training/experiments/marin_seed_noise/results/p9_units.json')
res = json.loads(OUT.read_text()) if OUT.exists() else {}
prefixes = sys.argv[1:]
fs = [f for f in HfApi().list_repo_files('dbuddha/marin-p9-work', repo_type='dataset')
      if f.endswith('.json.gz') and '/logs/' not in f and any(f.startswith(p) for p in prefixes)]
n = 0
for f in fs:
    parts = f.split('/')
    key = f"{parts[-2]}/{parts[-1].removesuffix('.json.gz').removesuffix('_ref')}"
    if key in res or parts[-1].endswith(('_l100.json.gz', '_refB.json.gz', '_fix.json.gz')):
        continue
    for k in range(5):
        try:
            p = hf_hub_download('dbuddha/marin-p9-work', f, repo_type='dataset', local_dir='/private/tmp/claude-501/s/709456439571/scratchpad/pull')
            break
        except Exception as e:
            print('retry', f, str(e)[:100], flush=True); time.sleep(60 * (k + 1))
    r = extract(p); r['source'] = f
    res[key] = r
    os.remove(p)
    n += 1
    if n % 20 == 0:
        OUT.write_text(json.dumps(res)); print(n, key, flush=True)
OUT.write_text(json.dumps(res)); print('done', n, len(res))
