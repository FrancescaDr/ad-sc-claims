"""Helpers shared by the loaders added on 2026-12-12 (li2025, dharshini2026 and the mouse models): GEO series-matrix
sample tables, 10x readers (h5 files, matrix triplets inside tar archives) and a per-animal sex check from Xist /
chrY genes. Not a dataset (the leading underscore keeps it out of the pipeline's dataset list).

Every reader works on paths or on file objects of tar members read in place (no archive is extracted)."""
import gzip
import io

import numpy as np
import pandas as pd

MOUSE_FEMALE = ["Xist", "Tsix"]
MOUSE_MALE = ["Ddx3y", "Eif2s3y", "Kdm5d", "Uty"]


def series_table(path):
    """One row per GEO sample of a series matrix (gzipped text): title, accession, source, description and every
    `key: value` characteristic as its own column (key lower-cased)."""
    rows = {}
    with gzip.open(path, "rt", errors="replace") as h:
        for line in h:
            if not line.startswith("!Sample_"):
                continue
            k, *v = line.rstrip("\n").split("\t")
            v = [x.strip('"') for x in v]
            if k == "!Sample_characteristics_ch1":
                for i, x in enumerate(v):
                    if ":" in x:
                        kk, vv = x.split(":", 1)
                        rows.setdefault(kk.strip().lower(), [""] * len(v))[i] = vv.strip()
            elif k in ("!Sample_title", "!Sample_geo_accession", "!Sample_source_name_ch1", "!Sample_description"):
                rows.setdefault(k[8:].replace("_ch1", ""), v)
    return pd.DataFrame(rows)


def read_10x_h5(f):
    """10x (v3) h5 from a path or file object -> (cells x genes CSR of the Gene Expression features only, barcodes,
    gene symbols, gene ids). Multiome files also hold ATAC peaks: those are dropped."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(f, "r") as h:
        g = h["matrix"]
        shape = tuple(int(x) for x in g["shape"][:])
        m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        bc = g["barcodes"][:].astype(str)
        name = g["features/name"][:].astype(str)
        gid = g["features/id"][:].astype(str)
        ftype = g["features/feature_type"][:].astype(str)
    ge = np.where(ftype == "Gene Expression")[0]
    return m[ge, :].T.tocsr(), bc, name[ge], gid[ge]


def _gunzip(b):
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


def read_mtx(matrix, barcodes, features):
    """A 10x matrix triplet from bytes (gzipped or not) -> (cells x genes CSR, barcodes, symbols, gene ids).
    `features` may be a CellRanger v3 features.tsv (id, symbol, type: Gene Expression rows kept) or a v2 genes.tsv."""
    import scipy.io
    m = scipy.io.mmread(io.BytesIO(_gunzip(matrix))).T.tocsr()
    b = pd.read_csv(io.BytesIO(_gunzip(barcodes)), sep="\t", header=None)[0].astype(str).values
    f = pd.read_csv(io.BytesIO(_gunzip(features)), sep="\t", header=None)
    assert m.shape == (len(b), len(f)), (m.shape, len(b), len(f))
    if f.shape[1] > 2:
        ge = np.where(f[2].astype(str).values == "Gene Expression")[0]
        m, f = m[:, ge], f.iloc[ge]
    sym = f[1] if f.shape[1] > 1 else f[0]
    return m, b, sym.astype(str).values, f[0].astype(str).values


def stack(parts, genes_list):
    """Stack per-sample matrices onto the union of their genes (in first-seen order); duplicated symbols within a
    sample are summed. Returns (CSR, gene index)."""
    import scipy.sparse as sp
    order = list(dict.fromkeys(g for gl in genes_list for g in gl))
    allg = pd.Index(order)
    fixed = []
    for m, g in zip(parts, genes_list):
        idx = allg.get_indexer(pd.Index(g))
        coo = m.tocoo()
        x = sp.csr_matrix((coo.data, (coo.row, idx[coo.col])), shape=(m.shape[0], len(allg)))
        x.sum_duplicates()
        fixed.append(x)
    X = sp.vstack(fixed, format="csr")
    X.data = X.data.astype(np.float32)
    return X, allg


def sex_check(a, by="donor", female=MOUSE_FEMALE, male=MOUSE_MALE):
    """Per animal / donor: share of UMIs from female (Xist) and male (chrY) genes and the sex they imply
    ('F' / 'M' / '?' when neither signal dominates)."""
    def frac(genes):
        g = [x for x in genes if x in a.var_names]
        v = np.asarray(a[:, g].X.sum(axis=1)).ravel() if g else np.zeros(a.n_obs)
        return pd.Series(v, index=a.obs_names)
    tot = pd.Series(np.asarray(a.X.sum(axis=1)).ravel(), index=a.obs_names)
    key = a.obs[by].astype(str).values
    t = pd.DataFrame({"female": frac(female).groupby(key).sum(), "male": frac(male).groupby(key).sum(),
                      "umi": tot.groupby(key).sum()})
    t["female_per_10k"] = 1e4 * t.female / t.umi
    t["male_per_10k"] = 1e4 * t.male / t.umi
    t["inferred"] = np.where(t.female_per_10k > 5 * t.male_per_10k.clip(lower=1e-3), "F",
                             np.where(t.male_per_10k > 5 * t.female_per_10k.clip(lower=1e-3), "M", "?"))
    return t


# Striatal projection neurons (SPNs) in mouse cortex dissections: a cluster is striatal when its nuclei detect the
# SPN genes Gpr88 and Rgs9 (mean detection >= SPN_MIN) and rarely Slc17a7 (< 0.3). Rule 2026-12-12 (zhou2020's
# "brain" nuclei held dSPN and iSPN clusters that the marker labelling had put among inhibitory neurons and OPCs).
SPN_GENES, SPN_MIN = ["Gpr88", "Rgs9"], 0.5


def cluster_flag_striatal(a, target, striatal=True):
    """Marker clustering as the engine does it (oktopy.harmonise.annotate_by_markers: same genes, seed and rules), then
    (1) clusters of striatal projection neurons are renamed 'SPN_<cluster>' and mapped to Unknown, so they stay out of
    the cortical neuron classes; (2) every other cluster's class is checked against detection of its lineage genes
    (check_clusters below). Sets a.obs author_cell_type and fills `target` (the loader's AUTHOR_TO_CLASS) in place.
    striatal=False skips step (1) (human cortex: only the class check)."""
    from oktopy.harmonise import annotate_by_markers
    clusters, labels = annotate_by_markers(a)
    cl = pd.Series(np.asarray(clusters), index=a.obs_names)
    genes = [g for g in SPN_GENES + ["Slc17a7"] if g in a.var_names]
    det = pd.DataFrame((a[:, genes].X > 0).toarray(), columns=genes, index=a.obs_names).groupby(cl.values).mean()
    spn = list(det.index[(det[SPN_GENES].mean(axis=1) >= SPN_MIN) & (det["Slc17a7"] < 0.3)]) \
        if striatal and all(g in det for g in SPN_GENES + ["Slc17a7"]) else []
    lab = pd.Series(np.asarray(labels), index=a.obs_names).groupby(cl.values).first()
    n = int(cl.isin(spn).sum())
    if striatal:
        print(f"striatal clusters (SPN genes {SPN_GENES} detected >= {SPN_MIN}): {spn}, {n} nuclei -> Unknown; "
              f"they had been labelled {dict(lab[spn])}", flush=True)
    print("class checks (cluster: engine class -> checked class):", flush=True)
    checked = check_clusters(a, clusters, labels)
    target.clear()
    for c in lab.index:
        target["SPN_" + c if c in spn else c] = "Unknown" if c in spn else checked[c]
    a.obs["author_cell_type"] = np.where(cl.isin(spn), "SPN_" + cl, cl)
    a.obs["engine_class"] = np.asarray(labels)
    return target


# Consistency check of marker-cluster classes in mouse snRNA-seq with much ambient RNA (rule 2026-12-12, to review).
# The engine calls a cluster's class from z-scored markers; in zhou2020, park2026 and adbxd2023 it gave low-quality
# clusters glial classes (adbxd2023: 19k nuclei with no astrocyte genes called Astrocytes), neuronal clusters glial
# classes (park2026: a Gad1/Gad2 cluster called OPCs) and kept neuron-glia doublet clusters. Detection fractions per
# cluster (share of its nuclei with >= 1 UMI) decide:
#   neuronal cluster: Rbfox3 >= 0.5, or Snap25 >= 0.9 without any glial lineage detected >= 0.5 (ambient Snap25
#     reaches 0.9 in park2026's OPCs);
#     any glial lineage (below) detected >= GLIA_IN_NEURON -> Unknown (neuron-glia doublets)
#     Slc17a7 and mean(Gad1, Gad2) both >= 0.5 -> Unknown (excitatory-inhibitory doublets)
#     Slc17a7 >= 0.5 -> Excitatory; mean(Gad1, Gad2) >= 0.5 -> Inhibitory, unless the cluster is a non-cortical
#     GABAergic type (Meis2 >= 0.8 with Lhx6 < 0.1, Vip < 0.2, Lamp5 < 0.2: olfactory bulb granule and periglomerular
#     cells, which adbxd2023's 'frontal cortex' carries by the tens of thousands, or striatum-like neurons) -> Unknown;
#     else the engine's neuron class (or Neurons (other))
#   other clusters: a neuron class -> Unknown (no neuronal genes: low quality); a non-neuronal class is kept when its
#     own lineage genes are detected >= OWN_MIN, else Unknown; Unknown when another glial lineage is detected >= 0.5
LINEAGE = {"Astrocytes": ["Aqp4", "Gja1"], "Microglia": ["P2ry12", "Cx3cr1"], "Oligodendrocytes": ["Mog", "Mobp"],
           "OPCs": ["Pdgfra", "Vcan"], "Endothelial": ["Cldn5", "Flt1"], "Pericytes": ["Pdgfrb", "Rgs5", "Kcnj8"],
           "Fibroblasts": ["Dcn", "Col1a2"], "Immune (other)": ["Mrc1", "F13a1", "Lyve1"], "T cells": ["Cd3e", "Cd3d"]}
GLIA = ["Astrocytes", "Microglia", "Oligodendrocytes", "OPCs", "Endothelial"]
NEURON_CLASSES = {"Excitatory neurons", "Inhibitory neurons", "Neurons (other)"}
GLIA_IN_NEURON, OWN_MIN = 0.4, 0.25
CHECK_GENES = sorted({"Rbfox3", "Snap25", "Slc17a7", "Gad1", "Gad2", "Lhx6", "Vip", "Lamp5", "Meis2"}
                     | {g for v in LINEAGE.values() for g in v})


def _noncortical_gaba(d):
    """GABAergic cluster that is not a cortical interneuron: no MGE (Lhx6) or CGE (Vip, Lamp5) genes and Meis2 in most
    nuclei (olfactory bulb granule / periglomerular cells, striatum-like neurons in cortex dissections)."""
    return (d.get("Lhx6", 0.0) < 0.1 and d.get("Vip", 0.0) < 0.2 and d.get("Lamp5", 0.0) < 0.2
            and d.get("Meis2", 0.0) >= 0.8)


def checked_class(d, engine):
    """(class, reason) for one cluster from its detection fractions `d` (Series by gene) and the engine's class."""
    sc = {c: float(np.mean([d.get(g, 0.0) for g in gs])) for c, gs in LINEAGE.items()}
    exc, inh = d.get("Slc17a7", 0.0), (d.get("Gad1", 0.0) + d.get("Gad2", 0.0)) / 2
    glia_max = max(sc[c] for c in GLIA)
    if d.get("Rbfox3", 0.0) >= 0.5 or (d.get("Snap25", 0.0) >= 0.9 and glia_max < 0.5):
        glia = {c: round(sc[c], 2) for c in GLIA if sc[c] >= GLIA_IN_NEURON}
        if glia:
            return "Unknown", f"neuron-glia doublet {glia}"
        if exc >= 0.5 and inh >= 0.5:
            return "Unknown", "excitatory-inhibitory doublet"
        if exc >= 0.5:
            return "Excitatory neurons", "Slc17a7"
        if inh >= 0.5:
            if _noncortical_gaba(d):
                return "Unknown", "non-cortical GABAergic (Meis2+, no Lhx6 / Vip / Lamp5)"
            return "Inhibitory neurons", "Gad1/Gad2"
        return (engine if engine in NEURON_CLASSES else "Neurons (other)"), "neuronal, no subtype genes"
    if engine in NEURON_CLASSES:
        return "Unknown", "neuron class without neuronal genes (low quality)"
    if engine not in sc:
        return engine, "kept"
    if sc[engine] < OWN_MIN:
        return "Unknown", f"own lineage genes detected {sc[engine]:.2f}"
    other = {c: round(sc[c], 2) for c in GLIA if c != engine and sc[c] >= 0.5}
    if other:
        return "Unknown", f"glia doublet {other}"
    return engine, "kept"


def gene_names(a, genes):
    """{mouse-style symbol: var name in `a`} for the genes present, matched case-insensitively when the exact symbol is
    absent (human symbols: Rbfox3 -> RBFOX3)."""
    upper = {g.upper(): g for g in a.var_names}
    return {g: g if g in a.var_names else upper[g.upper()] for g in genes if g in a.var_names or g.upper() in upper}


def check_clusters(a, clusters, labels):
    """Apply `checked_class` to every cluster; returns {cluster: class} and prints every change."""
    names = gene_names(a, CHECK_GENES)
    cl = pd.Series(np.asarray(clusters), index=a.obs_names)
    det = pd.DataFrame((a[:, list(names.values())].X > 0).toarray(), columns=list(names), index=a.obs_names)
    det = det.groupby(cl.values).mean()
    eng = pd.Series(np.asarray(labels), index=a.obs_names).groupby(cl.values).first()
    out, n = {}, cl.value_counts()
    for c in det.index:
        new, why = checked_class(det.loc[c], eng[c])
        out[c] = new
        if new != eng[c]:
            print(f"  {c} ({n[c]} nuclei): {eng[c]} -> {new} ({why})", flush=True)
    return out
