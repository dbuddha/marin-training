import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request


root = Path(__file__).resolve().parents[1] / 'experiments/marin_mixture_research'


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


for name in ['data-manifest.json', 'datadecide-manifest.json']:
    manifest = json.loads((root / name).read_text())
    rows = manifest['files'] if isinstance(manifest, dict) else manifest
    for row in rows:
        path = (root / row['file']).resolve()
        if not path.is_relative_to(root / 'data'):
            raise ValueError('Manifest path is outside the data directory')
        if path.exists():
            digest = checksum(path)
            if digest != row['sha256'] or path.stat().st_size != row['bytes']:
                raise ValueError(f'Existing file differs from manifest: {path}')
            print(f'Verified {row["file"]}')
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                with urllib.request.urlopen(row['url'], timeout=60) as response:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            digest = checksum(temp)
            if digest != row['sha256'] or temp.stat().st_size != row['bytes']:
                raise ValueError(f'Download differs from manifest: {path}')
            os.replace(temp, path)
            print(f'Downloaded {row["file"]}')
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
