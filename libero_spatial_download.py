import hashlib, json, os, sys, time, urllib.request
from pathlib import Path

manifest = Path(r'F:\实验\WAMFailureRoutes\outputs\libero_spatial_action_consequence_20261116\manifests\download_manifest.jsonl')
out = Path(os.environ['TEMP']) / 'libero_spatial_action_consequence_20261116_download'
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
chunk = 64 * 1024 * 1024

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

for index, row in enumerate(rows, 1):
    name = row['name']
    target = out / name
    part = out / (name + '.part')
    expected_size = int(row['size'])
    expected_sha = row['lfs_sha256']
    if target.exists() and target.stat().st_size == expected_size and digest(target) == expected_sha:
        print(f'SKIP {index}/10 {name}', flush=True)
        continue
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected_size:
        part.unlink()
        offset = 0
    print(f'DOWNLOAD {index}/10 {name} {expected_size} bytes from {offset}', flush=True)
    with part.open('ab') as stream:
        while offset < expected_size:
            end = min(offset + chunk, expected_size) - 1
            request = urllib.request.Request(row['source'], headers={'Range': f'bytes={offset}-{end}'})
            last_error = None
            for attempt in range(1, 9):
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        content_range = response.headers.get('Content-Range', '')
                        body = response.read()
                    expected_range = f'bytes {offset}-{end}/{expected_size}'
                    if response.status != 206 or content_range != expected_range or len(body) != end - offset + 1:
                        raise RuntimeError(f'bad response status={response.status} range={content_range!r} bytes={len(body)} expected={expected_range!r}')
                    stream.write(body)
                    stream.flush()
                    offset = end + 1
                    print(f'  {offset}/{expected_size} ({offset / expected_size:.1%})', flush=True)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    print(f'  retry {attempt}/8 at {offset}: {exc}', flush=True)
                    time.sleep(min(20, attempt * 2))
            if last_error is not None:
                raise last_error
    if part.stat().st_size != expected_size:
        raise RuntimeError(f'size mismatch for {name}')
    actual = digest(part)
    if actual != expected_sha:
        raise RuntimeError(f'sha mismatch for {name}: {actual} != {expected_sha}')
    os.replace(part, target)
    print(f'COMMITTED {name} {actual}', flush=True)
print('COMPLETE', sum(p.stat().st_size for p in out.glob('*.hdf5')))
