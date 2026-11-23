#!/usr/bin/env python
"""
test_seed_stats.py -- synthetic-data validation of seed_stats.py (Task 6).

Generates prediction files in the Colab output format with KNOWN planted effects, runs
seed_stats.run() and asserts that the verdicts match the plants.  SYNTHETIC ONLY: never
write these outputs into output/data-analysis/results/.

    python test_seed_stats.py [--work <scratch dir>]

Generative model (per test set, per (arm, seed) column):
    video latent u_v = d * label_v + sqrt(rho) * z_v + sqrt(1-rho) * e_v(arm, seed)
        z_v: shared across all arms/seeds (deterministic normal quantiles, shuffled within
             class -> realised AUROC close to target); e_v: N(0,1) per column
    frame logit = u_v + sigma * eps;  P(fake) = sigmoid(logit)
    d chosen so that video-level (mean of ~n frames) AUROC = target A:
        d = sqrt(2 * (1 + sigma^2 / n_eff)) * Phi^-1(A)
    target A(arm, seed, ds) = base[ds] + effect[arm][ds] + tau * N(0,1)   (in %)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seed_stats as ss  # noqa: E402

GEN_SEED = 7
SIZES = {"FFpp_test": (140, 560), "CelebDFv2": (178, 340), "DFDC": (800, 800), "DFDCP": (276, 501)}
SIGMA, RHO, N_EFF = 0.3, 0.97, 26.0
ALL_SEEDS = {"E0": [42, 123, 456, 789, 2026], "KD": [42, 123, 456, 789, 2026], "BAKD": [42, 123, 456, 789, 2026],
             "SBI": [42, 123, 456, 789], "DEG": [42, 123, 456, 789], "RES320": [42, 123, 456, 789],
             "SBI+KD": [42], "RES256": [42]}


def colname(arm, seed, ck="best"):
    return f"{arm}@{ck}" if seed == 42 else f"{arm}#s{seed}@{ck}"


def make_dataset(ds, targets, rng, n_real, n_fake):
    """targets: {column: AUROC%}. Returns frame-level DataFrame (rows shuffled)."""
    labels = np.r_[np.zeros(n_real, int), np.ones(n_fake, int)]
    nv = len(labels)
    z = np.empty(nv)
    for c, n in ((0, n_real), (1, n_fake)):
        q = stats.norm.ppf((np.arange(n) + 0.5) / n)
        z[labels == c] = rng.permutation(q)
    nfr = np.where(rng.random(nv) < 0.7, 32, rng.integers(3, 32, nv))       # some videos with <=8 frames
    vids = [f"{ds}_v{i:05d}" for i in range(nv)]
    rows_v, rows_f = [], []
    for i in range(nv):
        fis = np.sort(rng.choice(300, nfr[i], replace=False))               # sparse, non-contiguous indices
        rows_v.append(np.full(nfr[i], i)); rows_f.append(fis)
    vi = np.concatenate(rows_v); fi = np.concatenate(rows_f)
    df = pd.DataFrame({"member": [f"/content/{ds}/frames/{vids[v]}/{f:03d}.png" for v, f in zip(vi, fi)],
                       "video": [vids[v] for v in vi], "label": labels[vi]})
    for col, A in targets.items():
        d = np.sqrt(2 * (1 + SIGMA ** 2 / N_EFF)) * stats.norm.ppf(A / 100)
        u = d * labels + np.sqrt(RHO) * z + np.sqrt(1 - RHO) * rng.standard_normal(nv)
        logit = u[vi] + SIGMA * rng.standard_normal(len(vi))
        df[col] = 1 / (1 + np.exp(-logit))
    return df.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def generate(out_dir: Path, base, effects, tau=0.3, seeds=ALL_SEEDS, drop_cols=(), drop_ds=(), nan_cols=(),
             gen_seed=GEN_SEED, sidecar=None):
    """effects: {arm: {ds: pp}}; returns planted targets {(arm, seed, ds): A}."""
    rng = np.random.default_rng(gen_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    planted = {}
    for ds in ss.DATASETS:
        targets = {}
        for arm, sl in seeds.items():
            for s in sl:
                for ck in (("best", "final") if s == 42 else ("best",)):
                    A = base[ds] + effects.get(arm, {}).get(ds, 0.0) + tau * rng.standard_normal()
                    targets[colname(arm, s, ck)] = min(A, 99.5)
                    if ck == "best":
                        planted[(arm, s, ds)] = targets[colname(arm, s, ck)]
        if ds in drop_ds:
            continue
        df = make_dataset(ds, targets, rng, *SIZES[ds])
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        for c in nan_cols:
            if c in df.columns:
                df.loc[df.index[:5], c] = np.nan
        df.to_csv(out_dir / f"{ds}.csv.gz", index=False)
        if sidecar is not None:
            (out_dir / f"{ds}.meta.json").write_text(json.dumps(sidecar(ds, [c for c in df.columns
                                                                             if "@" in c])), encoding="utf-8")
    return planted


BASE = {"FFpp_test": 96.0, "CelebDFv2": 84.0, "DFDC": 76.0, "DFDCP": 80.0}
OODd = ("CelebDFv2", "DFDC", "DFDCP")


def ood(pp):
    return {ds: pp for ds in OODd}


def check(name, cond, msg=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {msg}")
    if not cond:
        raise AssertionError(name + " " + msg)


def unit_tests():
    print("Unit tests")
    check("even_positions(32)", ss.even_positions(32) == [0, 4, 9, 13, 18, 22, 27, 31], str(ss.even_positions(32)))
    check("even_positions(8) = all", ss.even_positions(8) == list(range(8)))
    check("even_positions(5) = all", ss.even_positions(5) == list(range(5)))
    check("even_positions(9) distinct", len(ss.even_positions(9)) == 8)
    check("frame_index", ss.frame_index(".../frames/012/017.png") == 17)
    check("parse E0@best", ss.parse_col("E0@best") == ("E0", 42, "best"))
    check("parse SBI+KD@final", ss.parse_col("SBI+KD@final") == ("SBI+KD", 42, "final"))
    check("parse RES320#s456@best", ss.parse_col("RES320#s456@best") == ("RES320", 456, "best"))
    check("parse junk", ss.parse_col("E0#best") is None and ss.parse_col("foo") is None)
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(50, int), np.ones(70, int)]; S = rng.random((120, 3)); S[:, 2] = np.round(S[:, 2], 1)
    fa = ss.fast_auc_matrix(y, S)
    check("fast AUROC == sklearn (incl. ties)", np.allclose(fa, [100 * roc_auc_score(y, S[:, j]) for j in range(3)]))
    rej, adj = ss.holm({"a": 0.01, "b": 0.04})
    check("Holm step-down", rej == {"a": True, "b": True} and np.isclose(adj["a"], 0.02))
    rej, _ = ss.holm({"a": 0.03, "b": 0.04})
    check("Holm rejects none when p(1) > alpha/2", rej == {"a": False, "b": False})


def scenario(work, name, gen_kwargs, n_boot=300, allow_mixed=False):
    d = work / name
    if d.exists():
        shutil.rmtree(d)
    planted = generate(d / "pred", **gen_kwargs)
    R = ss.run(d / "pred", d / "results", n_boot=n_boot, allow_mixed=allow_mixed)
    return R, planted


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=None)
    a = ap.parse_args(argv)
    work = a.work or Path(tempfile.mkdtemp(prefix="seed_stats_synth_"))
    work.mkdir(parents=True, exist_ok=True)
    print("work dir:", work)
    unit_tests()

    # ---- S1: planted effects matching the pre-registered expectations --------------------------
    print("\nS1 planted: E0 CDF 84 / DFDC 76; SBI +0.3, KD 0, BAKD +3.0, DEG -3, RES320 -3 OOD & +1.5 FF++")
    eff = {"SBI": ood(0.3), "KD": ood(0.0), "BAKD": ood(3.0), "DEG": ood(-3.0),
           "RES320": {**ood(-3.0), "FFpp_test": 1.5}}
    R, planted = scenario(work, "S1", dict(base=BASE, effects=eff), n_boot=ss.N_BOOT)
    v = R["verdicts_primary"]; print("  verdicts:", json.dumps(v))
    h1p = R["H1"]["video32"]["per_dataset"]
    print("  H1 video32:", {k: (round(p["mean"], 2), round(p["lb95_one_sided"], 2)) for k, p in h1p.items()})
    for L, r in R["H2"]["video32"]["levers"].items():
        print(f"  H2 {L}: mean {r['mean']:.2f}, 90% CI [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}], TOST p {r['tost_p']:.4f}"
              f" -> {r['verdict']}")
    for A, r in R["H3"]["video32"]["ood"].items():
        print(f"  H3 {A}: mean {r['mean']:.2f}, p {r['p_one_sided']:.2e}, Holm {r['p_holm']:.2e}")
    f = R["H3"]["video32"]["ffpp_RES320"]; print(f"  H3 RES320 FF++: mean {f['mean']:.2f}, p {f['p_one_sided']:.4f}")
    for n, c in R["bootstrap"]["comparisons"].items():
        print(f"  boot {n}: point {c['point_estimate']:.2f}, 90% CI [{c['ci90'][0]:.2f}, {c['ci90'][1]:.2f}]")
    # planted (target-level) paired deltas for reference
    for L in ["SBI", "KD", "BAKD", "DEG", "RES320"]:
        sd = sorted(set(ss.CONFIRMATORY[L]) & set(ss.CONFIRMATORY["E0"]))
        pl = np.mean([np.mean([planted[(L, s, ds)] - planted[("E0", s, ds)] for ds in OODd]) for s in sd])
        print(f"  planted target Delta {L} 3-OOD = {pl:.2f}")
    check("H1 confirmed", v["H1"] == "confirmed")
    check("H2 SBI equivalent", v["H2_per_lever"]["SBI"] == "equivalent")
    check("H2 KD equivalent", v["H2_per_lever"]["KD"] == "equivalent")
    check("H2 BAKD beneficial", v["H2_per_lever"]["BAKD"] == "beneficial")
    check("H2 overall refuted (for BAKD)", v["H2"] == "refuted (for BAKD)")
    check("H3 confirmed", v["H3"] == "confirmed")
    check("boot CI90 covers planted SBI +0.3",
          R["bootstrap"]["comparisons"]["SBI-E0"]["ci90"][0] < 0.3 < R["bootstrap"]["comparisons"]["SBI-E0"]["ci90"][1])
    check("seed 42 only exploratory", all(k.endswith(("@best", "@final")) for k in R["exploratory_seed42"]["video32"]["runs"])
          and "SBI+KD@best" in R["exploratory_seed42"]["video32"]["runs"] and "RES256@final" in R["exploratory_seed42"]["video32"]["runs"])
    check("E0 summary uses 4 confirmatory seeds", R["summary_confirmatory"]["video32"]["E0"]["CelebDFv2"]["seeds_present"]
          == [123, 456, 789, 2026] and R["H1"]["video32"]["per_dataset"]["CelebDFv2"]["df"] == 3)
    check("provenance unknown (no sidecar)", {v["provenance"][h] for h in ("H1", "H2", "H3")} == {"unknown"})
    check("video32 vs video8 differ (8-frame computed)",
          R["per_run"]["video8"]["E0|123|best"]["CelebDFv2"] != R["per_run"]["video32"]["E0|123|best"]["CelebDFv2"])

    # ---- S2: refutations ---------------------------------------------------------------------
    print("\nS2 planted: E0 CDF 82.0 (< 82.77); KD -3 (harmful); SBI 0, BAKD 0; DEG 0; RES320 -3")
    base2 = {**BASE, "CelebDFv2": 82.0}
    eff2 = {"SBI": ood(0.0), "KD": ood(-3.0), "BAKD": ood(0.0), "DEG": ood(0.0),
            "RES320": {**ood(-3.0), "FFpp_test": 1.5}}
    R2, _ = scenario(work, "S2", dict(base=base2, effects=eff2, tau=0.3, gen_seed=11))
    # inflate SBI seed noise separately: regenerate S2b with tau large to get inconclusive
    v2 = R2["verdicts_primary"]; print("  verdicts:", json.dumps(v2))
    check("H1 refuted", v2["H1"] == "refuted")
    check("H2 KD harmful-not-equivalent", v2["H2_per_lever"]["KD"] == "harmful-not-equivalent")
    check("H2 BAKD equivalent", v2["H2_per_lever"]["BAKD"] == "equivalent")
    check("H3 refuted (DEG not < 0)", v2["H3"] == "refuted")

    print("\nS2b planted: large seed noise (tau = 2 pp) -> wide CIs; E0 CDF 83.2 (mean > 82.77, LB not); H3 RES320 FF++ 0")
    base2b = {**BASE, "CelebDFv2": 83.2}
    eff2b = {"SBI": ood(0.5), "KD": ood(0.0), "BAKD": ood(0.0), "DEG": ood(-6.0),
             "RES320": {**ood(-6.0), "FFpp_test": 0.0}}
    R2b, _ = scenario(work, "S2b", dict(base=base2b, effects=eff2b, tau=2.0, gen_seed=5))
    v2b = R2b["verdicts_primary"]; print("  verdicts:", json.dumps(v2b))
    for L, r in R2b["H2"]["video32"]["levers"].items():
        print(f"  H2 {L}: 90% CI [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] -> {r['verdict']}")
    print("  H1:", {k: (round(p["mean"], 2), round(p["lb95_one_sided"], 2)) for k, p in R2b["H1"]["video32"]["per_dataset"].items()})
    print("  H3:", R2b["H3"]["video32"]["reason"])
    check("H2 SBI inconclusive (wide CI)", v2b["H2_per_lever"]["SBI"] == "inconclusive")
    check("H1 inconclusive or refuted, never confirmed", v2b["H1"] in ("inconclusive", "refuted"))

    # ---- S3: missing data --------------------------------------------------------------------
    print("\nS3 missing: no DFDCP file; RES320 columns absent; E0#s2026 absent; NaN in KD#s123@best")
    drop = [colname("RES320", s) for s in ALL_SEEDS["RES320"]] + ["RES320@final", colname("E0", 2026)]
    R3, _ = scenario(work, "S3", dict(base=BASE, effects=eff, drop_cols=drop, drop_ds=("DFDCP",),
                                      nan_cols=[colname("KD", 123)]))
    v3 = R3["verdicts_primary"]; print("  verdicts:", json.dumps(v3))
    check("DFDCP not yet available", R3["data_inventory"]["DFDCP"]["status"] == ss.NA)
    check("3-OOD not available -> H2/H3 not yet available", v3["H2"] == ss.NA and v3["H3"] == ss.NA)
    check("H1 not yet available (E0 seed 2026 missing), provisional kept",
          v3["H1"] == ss.NA and "provisional_verdict" in R3["H1"]["video32"])
    check("NaN column flagged, not imputed", any("NaN" in w for w in R3["data_inventory"]["CelebDFv2"]["warnings"])
          and "KD|123|best" not in R3["per_run"]["video32"])
    tm = (work / "S3" / "results" / "tables.md").read_text(encoding="utf-8")
    check("tables.md says 'not yet available'", ss.NA in tm)

    # ---- S4: provenance sidecar ----------------------------------------------------------------
    print("\nS4 provenance: consistent sidecar -> ok; one used column with other code_sha -> fail / exploratory")
    good = lambda ds, cols: {c: {"decode": "PIL-bilinear", "size": 320 if c.startswith("RES320") else 224,
                                 "code_sha": "abc1234def", "amp": "fp16", "gpu": "T4"} for c in cols}
    R4, _ = scenario(work, "S4ok", dict(base=BASE, effects=eff, sidecar=good), n_boot=50)
    check("provenance ok", set(R4["verdicts_primary"]["provenance"].values()) == {"ok"})
    check("analysis confirmatory", set(R4["verdicts_primary"]["analysis_status"].values()) == {"confirmatory"})
    tm = (work / "S4ok" / "results" / "tables.md").read_text(encoding="utf-8")
    check("tables.md reports amp/gpu per seed", "amp=fp16, gpu=T4" in tm and "| KD, 2026, best | confirmatory |" in tm)

    def bad(ds, cols):
        m = good(ds, cols)
        if ds == "DFDC":
            m["DEG#s456@best"]["code_sha"] = "fff0000999"
        return m
    try:
        scenario(work, "S4bad", dict(base=BASE, effects=eff, sidecar=bad), n_boot=50)
        check("mismatch raises", False)
    except ss.ProvenanceError as e:
        check("mismatch raises ProvenanceError", "code_sha" in str(e) and "DEG#s456@best" in str(e),
              "| " + str(e).splitlines()[1])
    R5, _ = scenario(work, "S4mixed", dict(base=BASE, effects=eff, sidecar=bad), n_boot=50, allow_mixed=True)
    st = R5["verdicts_primary"]["analysis_status"]
    check("--allow-mixed: H3 exploratory, H1/H2 confirmatory",
          st["H3"].startswith("exploratory") and st["H1"] == "confirmatory" and st["H2"] == "confirmatory")

    # ---- S5: legacy_unverified ---------------------------------------------------------------
    print("\nS5 legacy: seed-42 columns legacy_unverified -> allowed, flagged; confirmatory column legacy -> fail")

    def legacy42(ds, cols):
        m = good(ds, cols)
        for c in cols:
            if "#s" not in c:
                m[c].update(legacy_unverified=True, code_sha="legacy-colab-v1")
        return m
    R6, _ = scenario(work, "S5ok", dict(base=BASE, effects=eff, sidecar=legacy42), n_boot=50)
    check("seed-42 legacy does not affect confirmatory status",
          set(R6["verdicts_primary"]["analysis_status"].values()) == {"confirmatory"}
          and R6["verdicts_primary"]["H1"] == R4["verdicts_primary"]["H1"])
    tm = (work / "S5ok" / "results" / "tables.md").read_text(encoding="utf-8")
    check("exploratory table flags legacy", "| E0@best (legacy_unverified) |" in tm and "LEGACY_UNVERIFIED" in tm)

    def legacy_conf(ds, cols):
        m = legacy42(ds, cols)
        if ds == "FFpp_test":                     # FFpp E0 col is not used by H1/H2 but by H3; KD FFpp used by none
            m["KD#s789@best"]["legacy_unverified"] = True
        if ds == "DFDC":                          # used by H2 (KD - E0 on 3-OOD)
            m["KD#s456@best"]["code_sha"] = "legacy-colab-v1"
        return m
    try:
        scenario(work, "S5bad", dict(base=BASE, effects=eff, sidecar=legacy_conf), n_boot=50)
        check("legacy confirmatory column raises", False)
    except ss.ProvenanceError as e:
        check("legacy confirmatory column raises ProvenanceError", "KD#s789@best" in str(e) and "legacy" in str(e))
    R7, _ = scenario(work, "S5mixed", dict(base=BASE, effects=eff, sidecar=legacy_conf), n_boot=50, allow_mixed=True)
    st7 = R7["verdicts_primary"]["analysis_status"]
    check("--allow-mixed: legacy recorded; H2 exploratory; H1 not",
          R7["provenance"]["check"]["confirmatory_seed_columns"]["status"] == "mixed"
          and st7["H2"].startswith("exploratory") and not st7["H1"].startswith("exploratory"), json.dumps(st7)[:200])
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
