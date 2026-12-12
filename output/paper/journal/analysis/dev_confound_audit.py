"""Pipeline-confound audit of the three development sets (post hoc).
Same rule as the registered held-out audit (work/BAKD_eval/notebook_cells.py, pipeline_audit):
video-level AUROC from mean frame file size alone and from image area alone (header of first + last
frame per video); separability = max(AUC, 1 - AUC); flagged if either >= 0.75.
Frames = exactly the scored test frames (manifests built from the frozen frame-score CSVs)."""
import collections, io, json, zipfile
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path('/content/drive/MyDrive/newResearch')
if not ROOT.is_dir():
    ROOT = next(Path('/content/drive/MyDrive').glob('*/newResearch'))
ARCH = {'CelebDFv2': 'rgb/Celeb-DF-v2.zip', 'DFDC': 'rgb/DFDC.zip', 'DFDCP': 'rgb/DFDCP.zip'}
SEP = 0.75
out = {'rule': 'max(AUC,1-AUC) of video-mean frame bytes or image area (first+last frame header); flag if >= 0.75',
       'sets': {}}
for ds, rel in ARCH.items():
    m = pd.read_csv(f'/content/{ds}_manifest.csv.gz')
    with zipfile.ZipFile(ROOT / rel) as z:
        info = {i.filename: i.file_size for i in z.infolist()}
        missing = [x for x in m.member if x not in info]
        assert not missing, f'{ds}: {len(missing)} members missing, e.g. {missing[:3]}'
        m['bytes'] = m.member.map(info)
        first_last = set()
        for _, g in m.groupby('video'):
            s = sorted(g.member); first_last |= {s[0], s[-1]}
        wh = {}
        for mem in sorted(first_last):
            with z.open(mem) as f:
                try:
                    wh[mem] = Image.open(io.BytesIO(f.read(65536))).size
                except Exception:
                    wh[mem] = None
    m['area'] = m.member.map(lambda x: wh[x][0] * wh[x][1] if wh.get(x) else None)
    v = m.groupby(['video', 'label'], as_index=False).agg(bytes=('bytes', 'mean'), area=('area', 'mean'))
    res = {'n_videos': int(len(v)), 'n_frames': int(len(m))}
    for c in ('bytes', 'area'):
        w = v.dropna(subset=[c])
        a = float(roc_auc_score(w.label, w[c])) if w[c].nunique() > 1 else 0.5
        res[f'{c}_auc'] = a; res[f'{c}_sep'] = max(a, 1 - a)
    res['sizes_top5'] = {str(k): collections.Counter(f'{wh[x][0]}x{wh[x][1]}' for x in m[m.label == k].member
                                                     if x in wh and wh[x]).most_common(5) for k in (0, 1)}
    res['bytes_mean_real_fake'] = [float(v[v.label == 0].bytes.mean()), float(v[v.label == 1].bytes.mean())]
    res['confound_flag'] = bool(res['bytes_sep'] >= SEP or res['area_sep'] >= SEP)
    out['sets'][ds] = res
    print(ds, {k: res[k] for k in ('n_videos', 'bytes_sep', 'area_sep', 'confound_flag')}, flush=True)
Path('/content/devaudit_results.json').write_text(json.dumps(out, indent=1))
print('DONE')
