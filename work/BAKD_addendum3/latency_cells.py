# %% code setup
%pip -q install onnx onnxscript onnxruntime timm==1.0.31
import os, sys, io, json, time, platform, random, statistics, hashlib, tempfile, warnings
from pathlib import Path
import numpy as np
import torch, timm
import onnxruntime as ort
warnings.filterwarnings('ignore', category=DeprecationWarning)

QUICK = os.environ.get('LATENCY_QUICK') == '1'          # tests only: 2 rounds instead of 10
ROUNDS, ITERS, WARMUP = (2, 15, 5) if QUICK else (10, 100, 20)
CONFIGS = {                                              # name -> (timm model, input size); weights do not change latency
    'MobileNetV4-Conv-Small @224': ('mobilenetv4_conv_small.e2400_r224_in1k', 224),
    'MobileNetV4-Conv-Small @320': ('mobilenetv4_conv_small.e2400_r224_in1k', 320),
    'EfficientNet-b0 @224': ('efficientnet_b0', 224),
}
try:                                                     # results go to Drive when available, else next to the notebook
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = Path('/content/drive/MyDrive/newResearch/work/BAKD_latency')
except Exception:
    OUT = Path('./BAKD_latency')
OUT.mkdir(parents=True, exist_ok=True)


def cpu_model():
    try:
        for line in open('/proc/cpuinfo', encoding='utf-8'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


PROV = dict(date=time.strftime('%Y-%m-%dT%H:%M:%S%z'), cpu=cpu_model(), logical_cpus=os.cpu_count(), python=sys.version.split()[0],
            torch=torch.__version__, timm=timm.__version__, onnxruntime=ort.__version__, platform=platform.platform(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, rounds=ROUNDS, iters=ITERS, warmup=WARMUP)
print(json.dumps(PROV, indent=1))

# %% md build
### 2. Build the models and export them to ONNX
Each architecture is built with a one-logit head, exactly like the detector (random weights: they do not affect latency). The ONNX export uses a fixed 1×3×S×S input; the exported graph must agree with PyTorch to 1e-3 before anything is timed.

# %% code build
torch.manual_seed(0)
MODELS, ONNX_PATHS = {}, {}
for name, (arch, size) in CONFIGS.items():
    m = timm.create_model(arch, pretrained=False, num_classes=1).eval()
    MODELS[name] = m
    x = torch.randn(1, 3, size, size)
    path = OUT/(name.replace(' ', '_').replace('@', 'at') + '.onnx')
    last = None
    for kw in (dict(dynamo=False), dict(dynamo=True), {}):          # legacy exporter first, then the torch.export one
        try:
            torch.onnx.export(m, x, str(path), opset_version=17, input_names=['x'], output_names=['y'], **kw)
            last = None; break
        except Exception as e:
            last = e
    assert last is None, f'ONNX export failed for {name}: {last}'
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    with torch.inference_mode():
        ref = m(x).numpy().ravel()
    got = sess.run(None, {'x': x.numpy()})[0].ravel()
    diff = float(np.abs(ref - got).max())
    assert diff < 1e-3, f'{name}: ONNX output differs from PyTorch by {diff}'
    ONNX_PATHS[name] = path
    print(f'{name:30s} params {sum(p.numel() for p in m.parameters()) / 1e6:.3f} M | onnx {path.stat().st_size / 1e6:.1f} MB | max |torch - onnx| = {diff:.2e}')

# %% md measure
### 3. Measure (batch 1, one CPU thread)
One session, interleaved: in every round each (model, runtime) pair is timed in a random order after its own warm-up, so slow drift of the shared Colab CPU hits all pairs alike. Latency is wall-clock time of one forward pass, input already in memory. Eager PyTorch and ONNX Runtime (CPU provider, 1 intra-op thread, all graph optimisations) are timed separately; a T4 fp16 eager measurement is added when a GPU is present.

# %% code measure
torch.set_num_threads(1)
so = ort.SessionOptions()
so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
SESS = {n: ort.InferenceSession(str(p), so, providers=['CPUExecutionProvider']) for n, p in ONNX_PATHS.items()}
INPUT = {n: np.random.default_rng(0).standard_normal((1, 3, s, s)).astype(np.float32) for n, (_, s) in CONFIGS.items()}
TORCH_IN = {n: torch.from_numpy(a) for n, a in INPUT.items()}


def time_pair(name, runtime):
    if runtime == 'torch-cpu':
        run = lambda: MODELS[name](TORCH_IN[name])
        ctx = torch.inference_mode
    elif runtime == 'onnxruntime-cpu':
        s, a = SESS[name], INPUT[name]
        run = lambda: s.run(None, {'x': a})
        ctx = torch.inference_mode                      # harmless; keeps the loop identical
    else:                                               # torch-gpu-fp16
        m = MODELS[name].to('cuda').half().to(memory_format=torch.channels_last)
        xg = TORCH_IN[name].to('cuda').half().contiguous(memory_format=torch.channels_last)
        def run():
            m(xg); torch.cuda.synchronize()
        ctx = torch.inference_mode
    ts = []
    with ctx():
        for _ in range(WARMUP):
            run()
        for _ in range(ITERS):
            t = time.perf_counter_ns(); run(); ts.append((time.perf_counter_ns() - t) / 1e6)
    if runtime == 'torch-gpu-fp16':
        MODELS[name].to('cpu').float().to(memory_format=torch.contiguous_format)
    return ts


RUNTIMES = ['torch-cpu', 'onnxruntime-cpu'] + (['torch-gpu-fp16'] if torch.cuda.is_available() else [])
PAIRS = [(n, r) for n in CONFIGS for r in RUNTIMES]
RAW = {pair: [] for pair in PAIRS}                      # per round: list of per-iteration ms
rng = random.Random(0)
for rd in range(ROUNDS):
    order = PAIRS[:]; rng.shuffle(order)
    for n, r in order:
        RAW[(n, r)].append(time_pair(n, r))
    print(f'round {rd + 1}/{ROUNDS} done')

# %% md report
### 4. Report
Median over all timed passes with the 10th–90th percentile, and the per-round medians; the ratio EfficientNet-b0 / MobileNetV4-Conv-Small @224 is taken within each round (so both were timed seconds apart) and reported as median, minimum and maximum over rounds.

# %% code report
def summarise(rounds):
    flat = [t for r in rounds for t in r]
    q = np.percentile(flat, [10, 50, 90])
    return dict(median_ms=float(q[1]), p10_ms=float(q[0]), p90_ms=float(q[2]), round_medians_ms=[float(np.median(r)) for r in rounds])

RES = {f'{n} | {r}': summarise(RAW[(n, r)]) for (n, r) in PAIRS}
RATIOS = {}
base, other = 'MobileNetV4-Conv-Small @224', 'EfficientNet-b0 @224'
for r in RUNTIMES:
    per_round = [np.median(RAW[(other, r)][i]) / np.median(RAW[(base, r)][i]) for i in range(ROUNDS)]
    RATIOS[r] = dict(median=float(np.median(per_round)), min=float(np.min(per_round)), max=float(np.max(per_round)), per_round=[float(x) for x in per_round])
RATIOS320 = {}
for r in RUNTIMES:
    per_round = [np.median(RAW[('MobileNetV4-Conv-Small @320', r)][i]) / np.median(RAW[(base, r)][i]) for i in range(ROUNDS)]
    RATIOS320[r] = dict(median=float(np.median(per_round)), min=float(np.min(per_round)), max=float(np.max(per_round)))
params = {n: sum(p.numel() for p in MODELS[n].parameters()) / 1e6 for n in CONFIGS}
out = dict(provenance=PROV, params_M=params, results=RES, ratio_effb0_over_mnv4_224=RATIOS, ratio_mnv4_320_over_224=RATIOS320,
           note='batch 1; CPU = one thread; one session; pairs interleaved per round')
tag = time.strftime('%Y%m%d-%H%M%S')
(OUT/f'latency_results_{tag}.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
lines = [f'# Latency, batch 1, one session ({PROV["cpu"]}, {PROV["logical_cpus"]} logical CPUs)', '',
         f'torch {PROV["torch"]}, onnxruntime {PROV["onnxruntime"]}; {ROUNDS} rounds × {ITERS} passes after {WARMUP} warm-up passes', '',
         '| model | runtime | median ms | p10–p90 ms |', '|---|---|---|---|']
for k, v in RES.items():
    n, r = k.split(' | ')
    lines.append(f'| {n} | {r} | {v["median_ms"]:.2f} | {v["p10_ms"]:.2f}–{v["p90_ms"]:.2f} |')
lines += ['', '| runtime | EfficientNet-b0 / MobileNetV4 @224: median (min–max over rounds) | MobileNetV4 @320 / @224 |', '|---|---|---|']
for r in RUNTIMES:
    a, b = RATIOS[r], RATIOS320[r]
    lines.append(f'| {r} | {a["median"]:.2f} ({a["min"]:.2f}–{a["max"]:.2f}) | {b["median"]:.2f} ({b["min"]:.2f}–{b["max"]:.2f}) |')
(OUT/f'latency_tables_{tag}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
print(f'\nLATENCY COMPLETE -> {OUT}')
