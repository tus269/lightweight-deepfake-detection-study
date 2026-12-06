"""Copy the first 20 subfolders (20,000 images) of the official FFHQ images1024x1024 folder into the user's Drive.

Source: the NVlabs FFHQ folder images1024x1024, added by the user as a shortcut under MyDrive/newResearch.
Output: MyDrive/newResearch/FFHQ_20k/ffhq_<subfolder>.zip (one stored ZIP per subfolder of 1000 PNGs) and
        MyDrive/newResearch/FFHQ_20k/manifest.json (per image: name, bytes, SHA-256, size; per zip: SHA-256).
Every PNG is opened and checked to be 1024x1024 RGB before it is written. Finished zips are skipped, so the script
resumes after a lost session. License: CC BY-NC-SA 4.0 (NVIDIA); non-commercial research use only.
"""
import hashlib, json, os, shutil, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

ROOT = Path('/content/drive/MyDrive/newResearch')
SRC = ROOT/'images1024x1024'
OUT = ROOT/'FFHQ_20k'          # rgb/ is a read-only shared folder
LOCAL = Path('/content/ffhq_tmp')
N_FOLDERS = 20
EXPECTED = 1000

assert SRC.is_dir(), f'shortcut not found: {SRC}'
subs = sorted(p for p in SRC.iterdir() if p.is_dir() and p.name.isdigit())
print('subfolders in source:', len(subs), [p.name for p in subs[:3]], '...')
assert len(subs) >= N_FOLDERS, 'fewer subfolders than expected'
subs = subs[:N_FOLDERS]
OUT.mkdir(parents=True, exist_ok=True); LOCAL.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage('/content').free / 1e9
print(f'local disk free {free:.0f} GB')
man_path = OUT/'manifest.json'
manifest = json.loads(man_path.read_text()) if man_path.is_file() else dict(
    source='NVlabs FFHQ images1024x1024 (Google Drive folder 1tZUcXDBeOibC6jcMCtgRRz67pzrAHeHL)',
    license='CC BY-NC-SA 4.0 (dataset); per-image Flickr licenses in ffhq-dataset-v2.json', subfolders=[], zips={}, images={})


def read(p):
    for attempt in range(5):
        try:
            b = p.read_bytes()
            with Image.open(__import__('io').BytesIO(b)) as im:
                im.load()
                ok = im.size == (1024, 1024) and im.mode == 'RGB'
            return p.name, b, ok
        except OSError as e:
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'{p}: {err}')


t0 = time.time()
for sub in subs:
    zname = f'ffhq_{sub.name}.zip'
    if zname in manifest['zips'] and (OUT/zname).is_file() and (OUT/zname).stat().st_size == manifest['zips'][zname]['bytes']:
        print('SKIP (done)', zname); continue
    files = sorted(f for f in sub.iterdir() if f.suffix == '.png')
    assert len(files) == EXPECTED, f'{sub.name}: {len(files)} PNGs, expected {EXPECTED}'
    tmp = LOCAL/zname
    with ThreadPoolExecutor(16) as ex, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for name, b, ok in ex.map(read, files):
            assert ok, f'{sub.name}/{name}: not a 1024x1024 RGB PNG'
            z.writestr(f'{sub.name}/{name}', b)
            manifest['images'][f'{sub.name}/{name}'] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist()) == EXPECTED
    zsha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    shutil.copyfile(tmp, OUT/(zname + '.part')); os.replace(OUT/(zname + '.part'), OUT/zname)
    assert (OUT/zname).stat().st_size == tmp.stat().st_size
    manifest['zips'][zname] = dict(bytes=tmp.stat().st_size, sha256=zsha, n=EXPECTED)
    if sub.name not in manifest['subfolders']:
        manifest['subfolders'].append(sub.name)
    tmp.unlink()
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f'{zname}: {EXPECTED} images, {manifest["zips"][zname]["bytes"] / 1e9:.2f} GB, '
          f'{len(manifest["zips"])}/{N_FOLDERS} done, {(time.time() - t0) / 60:.0f} min', flush=True)

n = sum(v['n'] for v in manifest['zips'].values())
print(f'FFHQ COPY COMPLETE: {n} images in {len(manifest["zips"])} zips, '
      f'{sum(v["bytes"] for v in manifest["zips"].values()) / 1e9:.1f} GB -> {OUT}')
