import glob, json, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy import sparse

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
except ImportError:
    whls = sorted(glob.glob("/kaggle/input/**/rdkit-*.whl", recursive=True))
    if not whls:
        raise RuntimeError("Offline rdkit wheel not found under /kaggle/input")
    whl_dir = os.path.dirname(whls[0])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", f"--find-links={whl_dir}", "rdkit", "-q"])
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276
ADDUCT_NEUTRALIZE = {
    "[M+H]+":       (1.0, -1.007276),
    "[M-H]-":       (1.0, +1.007276),
    "[M+CH2O2-H]-": (1.0, -44.998203),
    "[M+FA-H]-":    (1.0, -44.998203),
    "[M+Na]+":      (1.0, -22.989221),
    "[M+NH4]+":     (1.0, -18.033826),
    "[M+K]+":       (1.0, -38.963158),
    "[M+Cl]-":      (1.0, -34.969401),
    "[M-H2O+H]+":   (1.0, +17.003288),
    "[M-2H2O+H]+":  (1.0, +35.013853),
    "[M-H2O-H]-":   (1.0, +19.017841),
    "[2M+H]+":      (0.5, -1.007276),
    "[2M-H]-":      (0.5, +1.007276),
    "[2M+Na]+":     (0.5, -22.989221),
    "[2M+NH4]+":    (0.5, -18.033826),
}

def find_file(root_dirs, filename):
    for root in root_dirs:
        p = Path(root)
        if not p.exists():
            continue
        direct = p / filename
        if direct.exists():
            return direct
        matches = list(p.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {filename} in {root_dirs}")

def encode_query_csr(specs, nl_weight=0.65):
    indptr = [0]
    indices = []
    data = []
    for mzs, ints, pmz in specs:
        mzs = np.asarray(mzs, dtype=np.float32)
        ints = np.asarray(ints, dtype=np.float32)
        pos = ints > 0
        if not np.any(pos):
            indptr.append(len(indices))
            continue
        mzs = mzs[pos]
        w = np.sqrt(ints[pos])
        fb = np.clip((mzs * 20.0).astype(np.int32), 0, 16383)
        nl = float(pmz) - mzs
        nl_mask = (nl >= 0.5) & (nl < 409.5)
        if nl_weight > 0 and np.any(nl_mask):
            nb = 16384 + np.clip((nl[nl_mask] * 20.0).astype(np.int32), 0, 8191)
            nw = nl_weight * w[nl_mask]
            bins = np.concatenate([fb, nb])
            vals = np.concatenate([w, nw])
        else:
            bins, vals = fb, w
        order = np.argsort(bins)
        bins, vals = bins[order], vals[order]
        uniq, idx = np.unique(bins, return_index=True)
        agg = np.add.reduceat(vals, idx)
        norm = float(np.linalg.norm(agg))
        if norm > 0:
            agg /= norm
        indices.extend(uniq.tolist())
        data.extend(agg.tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(specs), 24576),
    )

def cleave_fragment_masses(mol, cache_key, frag_cache):
    if cache_key in frag_cache:
        return frag_cache[cache_key]
    masses = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondTypeAsDouble() != 1.0:
            continue
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
            continue
        try:
            frags = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
            for fmol in Chem.GetMolFrags(frags, asMols=True, sanitizeFrags=False):
                m = float(Descriptors.ExactMolWt(fmol))
                if 40.0 <= m <= 950.0:
                    masses.add(round(m, 3))
        except Exception:
            continue
    arr = np.array(sorted(masses), dtype=np.float32) if masses else np.empty(0, dtype=np.float32)
    frag_cache[cache_key] = arr
    return arr

def frag_match_score(qmzs, cmasses):
    if len(qmzs) == 0 or len(cmasses) == 0:
        return 0.0
    d0 = np.abs(qmzs[:, None] - cmasses[None, :]).min(axis=1)
    dp = np.abs((qmzs[:, None] - PROTON) - cmasses[None, :]).min(axis=1)
    dn = np.abs((qmzs[:, None] + PROTON) - cmasses[None, :]).min(axis=1)
    return float((np.minimum(np.minimum(d0, dp), dn) <= 0.06).mean())

def run_pipeline(search_roots=None, out_csv="submission.csv"):
    t0 = time.perf_counter()
    if search_roots is None:
        search_roots = ["/kaggle/input", "./data"]

    test_pq_path = find_file(search_roots, "test.parquet")
    sample_sub_path = find_file(search_roots, "sample_submission.csv")
    cat_path = find_file(search_roots, "v3_catalog.parquet")
    analog_path = find_file(search_roots, "v3_analog_index.npz")
    direct_path = find_file(search_roots, "v3_direct_lib.npz")
    print(f"Loaded paths:\n  test={test_pq_path}\n  cat={cat_path}", flush=True)

    # 1. Load catalog & direct library
    cat_df = pd.read_parquet(cat_path)
    cat_iks = cat_df["inchikey14"].tolist()
    cat_smis = cat_df["smiles"].tolist()
    cat_mass = cat_df["exact_mass"].values.astype(np.float32)
    cat_da = cat_df["da"].values.astype(np.int32)

    da_buckets = defaultdict(list)
    for idx in range(len(cat_df)):
        da_buckets[int(cat_da[idx])].append(idx)

    dlib = np.load(direct_path)
    d_cat_idx = dlib["cat_idx"]
    d_mode = dlib["mode"]
    d_bins = dlib["bins"]
    d_wts = dlib["wts"].astype(np.float32) / 255.0
    direct_map = defaultdict(list)
    for r_i in range(len(d_cat_idx)):
        direct_map[int(d_cat_idx[r_i])].append((int(d_mode[r_i]), d_bins[r_i], d_wts[r_i]))

    # 2. Load analog index
    alib = np.load(analog_path)
    tr_csr = sparse.csr_matrix((alib["csr_data"], alib["csr_indices"], alib["csr_indptr"]), shape=tuple(alib["csr_shape"]))
    tr_fps = alib["fps"].astype(np.float32)
    print(f"Catalog={len(cat_df)} mols, DirectLib={len(d_cat_idx)} specs, AnalogIdx={tr_csr.shape[0]} mols ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Parse test.parquet & align to sample_submission.csv
    sub_order = pd.read_csv(sample_sub_path)["molecule_id"].astype(str).tolist()
    pq_df = pd.read_parquet(test_pq_path)
    groups = defaultdict(list)
    raw_pms = defaultdict(list)
    for r in pq_df.itertuples(index=False):
        mid = str(r.molecule_id)
        pmz = float(r.precursor_mz)
        add = str(getattr(r, "adduct", "[M+H]+")).strip()
        mult, sh = ADDUCT_NEUTRALIZE.get(add, (1.0, -PROTON if str(getattr(r, "ionization_mode", "pos")).lower().startswith("p") else +PROTON))
        pm = (pmz + sh) * mult
        raw_pms[mid].append(pm)
        mode_bit = 1 if str(getattr(r, "ionization_mode", "positive")).lower().startswith("pos") else 0
        groups[mid].append((np.asarray(r.ms2_mzs, dtype=np.float32), np.asarray(r.ms2_normalized_intensities, dtype=np.float32), pmz, mode_bit))

    # Batch compute analog similarities across all test spectra
    all_specs_flat = []
    mol_slices = []
    for mid in sub_order:
        sp_list = groups[mid]
        s0 = len(all_specs_flat)
        for mzs, ints, pmz, _ in sp_list:
            all_specs_flat.append((mzs, ints, pmz))
        mol_slices.append((mid, sp_list, s0, len(all_specs_flat), float(np.median(raw_pms[mid]))))

    q_csr = encode_query_csr(all_specs_flat, nl_weight=0.65)
    sim_mat = (q_csr @ tr_csr.T).toarray()

    fp4_g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp6_g = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    fp_cache = {}
    frag_cache = {}

    def get_fp_only(cidx):
        if cidx in fp_cache:
            return fp_cache[cidx]
        mol = Chem.MolFromSmiles(cat_smis[cidx])
        if mol is None:
            fp_cache[cidx] = None
            return None
        a4 = fp4_g.GetFingerprintAsNumPy(mol).astype(np.float32)
        a6 = fp6_g.GetFingerprintAsNumPy(mol).astype(np.float32)
        v = np.concatenate([a4, 0.70 * a6])
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        v16 = v.astype(np.float16)
        fp_cache[cidx] = v16
        return v16

    q_dense_pos = np.zeros(65536, dtype=np.float32)
    q_dense_neg = np.zeros(65536, dtype=np.float32)
    out_rows = []
    direct_hit_count = 0

    for mid, sp_list, s0, s1, med_pm in mol_slices:
        # Build dense mode-specific vectors for fast direct MS2 cosine
        pos_bins_touched, neg_bins_touched = [], []
        has_pos, has_neg = False, False
        pos_vecs, neg_vecs = [], []
        top_qmzs_all = []
        for mzs, ints, pmz, mbit in sp_list:
            mask = ints > 0
            if not np.any(mask):
                continue
            mz_p, w_p = mzs[mask], np.sqrt(ints[mask])
            if len(w_p) > 0:
                top_idx = np.argsort(w_p)[::-1][:20]
                top_qmzs_all.append(mz_p[top_idx])
            b = np.clip(np.round(mz_p * 20.0).astype(np.int32), 1, 65534)
            nrm = float(np.linalg.norm(w_p))
            if nrm > 0:
                w_p = w_p / nrm
            if mbit == 1:
                pos_vecs.append((b, w_p))
            else:
                neg_vecs.append((b, w_p))

        if pos_vecs:
            has_pos = True
            scale = 1.0 / len(pos_vecs)
            for b, w_p in pos_vecs:
                for bi, wi in zip(b, w_p):
                    q_dense_pos[bi] += wi * scale
                    q_dense_pos[bi - 1] += 0.35 * wi * scale
                    q_dense_pos[bi + 1] += 0.35 * wi * scale
                    pos_bins_touched.extend((bi - 1, bi, bi + 1))
        if neg_vecs:
            has_neg = True
            scale = 1.0 / len(neg_vecs)
            for b, w_p in neg_vecs:
                for bi, wi in zip(b, w_p):
                    q_dense_neg[bi] += wi * scale
                    q_dense_neg[bi - 1] += 0.35 * wi * scale
                    q_dense_neg[bi + 1] += 0.35 * wi * scale
                    neg_bins_touched.extend((bi - 1, bi, bi + 1))

        # Analog query fingerprint
        q_fp = np.zeros(3072, dtype=np.float32)
        for row_s in sim_mat[s0:s1]:
            topk = np.argpartition(row_s, -50)[-50:]
            w = np.maximum(row_s[topk], 0.0) ** 4
            ws = float(w.sum())
            if ws > 0:
                q_fp += (w[:, None] * tr_fps[topk]).sum(axis=0) / ws
        qn = float(np.linalg.norm(q_fp))
        if qn > 0:
            q_fp /= qn

        # Gather candidates within +-0.5 Da (widening automatically if < 25)
        cands = []
        base_da = int(round(med_pm))
        for tol, da_span in ((0.5, 1), (2.5, 3), (15.0, 16), (100.0, 101)):
            cands.clear()
            for d in range(-da_span, da_span + 1):
                for cidx in da_buckets.get(base_da + d, ()):
                    dm = abs(float(cat_mass[cidx]) - med_pm)
                    if dm <= tol:
                        cands.append((cidx, dm))
            if len(cands) >= 25:
                break

        scored = []
        best_direct = 0.0
        for cidx, dm in cands:
            cfp = get_fp_only(cidx)
            if cfp is None:
                continue
            s_analog = float(np.dot(q_fp, cfp))
            s_mass = 0.08 * float(np.exp(-0.5 * (dm / 0.010) ** 2)) + (0.16 if dm <= 0.0045 else 0.0)
            s_direct = 0.0
            if dm <= 0.020 and cidx in direct_map:
                d_scores = []
                for r_mode, r_bins, r_wts in direct_map[cidx]:
                    nz = r_bins > 0
                    rb, rw = r_bins[nz], r_wts[nz]
                    if r_mode == 1 and has_pos:
                        d_scores.append(float(np.dot(q_dense_pos[rb], rw)))
                    elif r_mode == 0 and has_neg:
                        d_scores.append(float(np.dot(q_dense_neg[rb], rw)))
                if d_scores:
                    raw_cos = max(d_scores)
                    if raw_cos > best_direct:
                        best_direct = raw_cos
                    if raw_cos > 0.18:
                        s_direct = 1.25 * (raw_cos - 0.18) * float(np.exp(-0.5 * (dm / 0.010) ** 2))
            scored.append((s_analog + s_mass + s_direct, cidx))

        if best_direct >= 0.45:
            direct_hit_count += 1

        scored.sort(key=lambda x: x[0], reverse=True)

        # Tail fragment reranker on ranks 6..45 -> 6..25 (preserves Top-5)
        if len(scored) > 6 and top_qmzs_all:
            qmz_merged = np.unique(np.round(np.concatenate(top_qmzs_all), 2))
            head5 = scored[:5]
            tail_pool = scored[5:45]
            reranked_tail = []
            for sc, cidx in tail_pool:
                cmol = Chem.MolFromSmiles(cat_smis[cidx])
                if cmol is None: continue
                fmasses = cleave_fragment_masses(cmol, cidx, frag_cache)
                fsc = frag_match_score(qmz_merged, fmasses)
                reranked_tail.append((sc + 0.08 * fsc, cidx))
            reranked_tail.sort(key=lambda x: x[0], reverse=True)
            final_list = head5 + reranked_tail[:20]
        else:
            final_list = scored[:25]

        chosen_smis = []
        seen_ik = set()
        for _, cidx in final_list:
            ik = cat_iks[cidx]
            if ik not in seen_ik:
                seen_ik.add(ik)
                chosen_smis.append(cat_smis[cidx])
            if len(chosen_smis) == 25:
                break
        # Pad with valid ethanol fallback only if universe < 25
        while len(chosen_smis) < 25:
            chosen_smis.append("CCO")

        out_rows.append((mid, ";".join(chosen_smis)))

        for bi in pos_bins_touched:
            q_dense_pos[bi] = 0.0
        for bi in neg_bins_touched:
            q_dense_neg[bi] = 0.0

    out_df = pd.DataFrame(out_rows, columns=["molecule_id", "smiles"])
    out_df.to_csv(out_csv, index=False)
    elapsed = time.perf_counter() - t0
    print(f"Wrote {len(out_df)} rows to {out_csv} in {elapsed:.2f}s (direct library high-cos hits >=0.45: {direct_hit_count}/{len(out_df)})", flush=True)
    return out_df

if __name__ == "__main__":
    run_pipeline()
