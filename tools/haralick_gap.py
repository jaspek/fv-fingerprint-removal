# -*- coding: utf-8 -*-
"""Why is the Haralick APCER 0.0 on PLUS under synthetic training? A feature-level diagnostic, no PAD run.

For every dataset the 13 Haralick statistics of the course package (pad-train, extractor "haralick") are computed for
  bona fide (the balanced set of the package), real attacks, synthetic attacks (a sample per source).
The features are standardised on bona fide + synthetic, as the synthetic protocol trains. Reported per dataset and source:
  - the distance between the class centres in standardised units: bona fide to real attack, synthetic to real attack
  - where a real attack lies between the two training classes: its distance to the k-th nearest bona fide sample and to the
    k-th nearest synthetic sample (median over the real attacks), k being the k of the PAD for that dataset (pad-train:
    6 on PLUS, 1 on IDIAP and SCUT)
  - the share of real attacks whose k nearest training samples are in the majority bona fide (a fold-free stand-in for APCER)
  - the three features with the largest gap bona fide to real attack, with the class means in raw units

Run with the Python that has pad-train 2.1.0:
  python tools/haralick_gap.py --data-root <data root> [--n 400]
Writes results/haralick_gap.json and prints a table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import pad_train
from pad_train import settings
from pad_train.features.registry import available_extractors, get_extractor

NAMES = ["ASM", "Contrast", "Correlation", "Variance", "IDM", "SumAvg", "SumVar", "SumEntropy", "Entropy", "DiffVar",
         "DiffEntropy", "IMC1", "IMC2"]


def features(images, extractor, workers):
    return np.asarray(pad_train.data.parallel_map(extractor, images, workers), dtype=np.float64)


def kth_distance(train, test, k=6):
    return NearestNeighbors(n_neighbors=k).fit(train).kneighbors(test)[0][:, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["PLUS", "IDIAP", "SCUT"])
    ap.add_argument("--sources", nargs="+", default=["AE_Res", "DRIT"])
    ap.add_argument("--n", type=int, default=400, help="synthetic samples per source")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "haralick_gap.json"))
    a = ap.parse_args()
    settings.data_root = Path(a.data_root)
    # the 13 mahotas statistics: "haralick" in the released pad-train 2.x, "haralick_mahotas" in its development version
    extractor = get_extractor("haralick_mahotas" if "haralick_mahotas" in available_extractors() else "haralick")
    rng = np.random.default_rng(0)
    out = {}
    for ds in a.datasets:
        sources = [s for s in a.sources if s in settings.synthetic_sources and settings.synthetic_sources[s].covers(ds)]
        try:
            data = pad_train.load_data(ds, sources, False, settings, a.workers)
        except FileNotFoundError as e:
            print(ds, "skipped:", e); continue
        bf, pai = features(data.real, extractor, a.workers), features(data.spoof, extractor, a.workers)
        k = settings.datasets[ds].n_neighbors
        out[ds] = {"n_bona_fide": len(bf), "n_real_attack": len(pai), "k": k, "sources": {}}
        print(f"\n=== {ds}: bona fide {len(bf)}, real attacks {len(pai)}, k = {k}")
        for src in sources:
            imgs = data.synthetic[src]
            pick = rng.choice(len(imgs), size=min(a.n, len(imgs)), replace=False)
            syn = features([imgs[i] for i in pick], extractor, a.workers)
            sc = StandardScaler().fit(np.vstack([bf, syn]))
            zb, zs, zp = sc.transform(bf), sc.transform(syn), sc.transform(pai)
            c_bp = float(np.linalg.norm(zb.mean(0) - zp.mean(0)))
            c_sp = float(np.linalg.norm(zs.mean(0) - zp.mean(0)))
            d_b, d_s = kth_distance(zb, zp, k), kth_distance(zs, zp, k)
            train = np.vstack([zb, zs]); lab = np.r_[np.zeros(len(zb)), np.ones(len(zs))]
            idx = NearestNeighbors(n_neighbors=k).fit(train).kneighbors(zp)[1]
            as_bf = float(np.mean(lab[idx].mean(1) < 0.5))
            gap = np.abs(zb.mean(0) - zp.mean(0)); top = np.argsort(gap)[::-1][:3]
            rec = {"n_synthetic": len(syn), "centre_bona_fide_to_real_attack": c_bp, "centre_synthetic_to_real_attack": c_sp,
                   "median_dist_to_kth_bona_fide": float(np.median(d_b)), "median_dist_to_kth_synthetic": float(np.median(d_s)),
                   "share_real_attacks_nearer_bona_fide": as_bf,
                   "top_features": [{"name": NAMES[i], "gap_z": float(gap[i]), "bona_fide": float(bf[:, i].mean()),
                                     "real_attack": float(pai[:, i].mean()), "synthetic": float(syn[:, i].mean())} for i in top]}
            out[ds]["sources"][src] = rec
            print(f"  {src:8s} centres: bona fide-real attack {c_bp:5.2f}, synthetic-real attack {c_sp:5.2f} | k-th neighbour of a real attack: "
                  f"bona fide {rec['median_dist_to_kth_bona_fide']:5.2f}, synthetic {rec['median_dist_to_kth_synthetic']:5.2f} | "
                  f"real attacks voted bona fide {100 * as_bf:5.1f} %")
            for f in rec["top_features"]:
                print(f"           {f['name']:11s} gap {f['gap_z']:4.2f} z | bona fide {f['bona_fide']:10.4f}  real attack {f['real_attack']:10.4f}  synthetic {f['synthetic']:10.4f}")
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
