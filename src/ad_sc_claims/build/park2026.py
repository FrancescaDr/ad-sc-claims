"""park2026: Park et al. 2026 (Alzheimers Dement), anterior cortex snRNA-seq of 9-month-old 5XFAD, PS19 (MAPT P301S),
5XFAD;PS19 and wild-type littermates (2 male + 2 female per genotype, one 10x 3' v3.1 library per mouse), NCBI GEO
GSE304499. Added 2026-12-12 (the user: test the claims in mouse models).

Files (raw/park2026_5xfad): GSM..._<library>_filtered_feature_bc_matrix.tar.gz per mouse (CellRanger 7.2.0
filtered matrices, mm10 2020-A; read from the tar in place, Gene Expression features only: the paper mentions a
hashtag count matrix, any Antibody Capture rows are dropped); GSE304499_series_matrix.txt.gz (GEO sample
characteristics, fetched 2026-12-12, text only: genotype and sex per GSM).

Animals: all 16. disease: WT -> "control", 5XFAD -> "5xFAD", PS19 -> "PS19", 5XFAD;PS19 -> "5xFAD+PS19"; the three
models are tested separately against the same 4 WT mice (fxfad_vs_control, ps19_vs_control, fxfad_ps19_vs_control).
Region "cortex" (anterior cortex; the dissection also holds striatal projection neurons, 15% of nuclei, and Meis2+
non-cortical GABAergic neurons, 9%, set to Unknown below; the matrices carry much ambient RNA: the authors used
SoupX, not applied here). donor = "park_" + library name, sample = GSM. Age 9 months = 0.75 years; sex from GEO.
The four genotypes are littermates of one 5XFAD x PS19 cross, but no per-litter or per-batch pairing is released:
pair not set. After the checks below 32% of nuclei are Unknown (SPN, non-cortical GABAergic, doublets, low
quality); microglia are 4-5% of nuclei in WT and PS19 mice and 5-25% in 5XFAD and 5XFAD;PS19 mice. The vascular
cells form one mixed cluster (Col1a2, Dcn, Flt1, Cldn5, Pdgfrb) that the engine called Fibroblasts; kept as such.
Cell classes: no author labels in GEO. The loader runs the engine's marker clustering itself
(oktopy.harmonise.annotate_by_markers, same rules and seed; author_cell_type = the cluster, engine_class = the class the
engine gave it) and then (_common.cluster_flag_striatal, rules of 2026-12-12 for review): clusters of striatal
projection neurons (Gpr88 and Rgs9 detected in >= half of the nuclei, Slc17a7 rare) -> Unknown (author label
'SPN_<cluster>'); every other cluster's class is checked against detection of its own genes (_common.checked_class):
neuron-glia and excitatory-inhibitory doublet clusters, low-quality clusters without the genes of their class and
non-cortical GABAergic clusters (Meis2+, no Lhx6 / Vip / Lamp5: olfactory bulb or striatum-like) -> Unknown; neuronal
clusters the engine left as 'Neurons (other)' or gave a glial class -> Excitatory / Inhibitory by Slc17a7 / Gad1-Gad2.
The log lists every change. pmi and braak_nft NaN.
"""
import io
import re
import tarfile

import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "park2026_5xfad"
SERIES = DIR / "GSE304499_series_matrix.txt.gz"
AUTHOR_TO_CLASS = {}  # filled by load(): marker clusters (striatal ones -> Unknown)
DISEASE = {"WT": "control", "5XFAD": "5xFAD", "PS19": "PS19", "5XFAD;PS19": "5xFAD+PS19"}


def _member(t, kind):
    name = next(n for n in t.getnames() if n.rsplit("/", 1)[-1] == kind)
    return t.extractfile(name).read()


def load():
    import anndata as ad

    s = C.series_table(SERIES).set_index("geo_accession")
    parts, genes, obs = [], [], []
    files = sorted(DIR.glob("GSM*_filtered_feature_bc_matrix.tar.gz"))
    assert len(files) == 16, len(files)
    for f in files:
        gsm, lib = re.match(r"^(GSM\d+)_(\d+)_filtered", f.name).groups()
        with tarfile.open(f) as t:
            m, bc, sym, _ = C.read_mtx(_member(t, "matrix.mtx.gz"), _member(t, "barcodes.tsv.gz"),
                                       _member(t, "features.tsv.gz"))
        r = s.loc[gsm]
        assert r.description == f"Library name: {lib}", (gsm, r.description)
        parts.append(m)
        genes.append(sym)
        obs.append(pd.DataFrame({
            "donor": "park_" + lib, "sample": gsm, "region": "cortex", "disease": DISEASE[r.genotype],
            "disease_raw": r.genotype, "sex": r.sex, "age": 9 / 12, "pmi": np.nan, "braak_nft": np.nan,
            "author_cell_type": np.nan}, index=gsm + "_" + bc))
        print(f"{gsm} {lib} {r.genotype} {r.sex}: {m.shape[0]} nuclei", flush=True)
    X, allg = C.stack(parts, genes)
    a = ad.AnnData(X, obs=pd.concat(obs), var=pd.DataFrame(index=allg))
    d = a.obs.groupby("donor").first()
    print(pd.crosstab(d.disease, d.sex).to_string(), flush=True)
    chk = C.sex_check(a).join(d.sex)
    print("sex check:\n" + chk.to_string(), flush=True)
    C.cluster_flag_striatal(a, AUTHOR_TO_CLASS)
    return a
