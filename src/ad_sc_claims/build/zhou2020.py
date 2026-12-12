"""zhou2020: Zhou et al. 2020 (Nat Med), mouse brain snRNA-seq at 7 months: wild type, Trem2-/-, 5XFAD and
Trem2-/- 5XFAD (3 mice each, one 10x 5' library per mouse), NCBI GEO GSE140510 (SubSeries of GSE140511). Added
2026-12-12 (the user: test the claims in mouse models).

Files (raw/zhou2020_5xfad): GSE140510_RAW.tar (per mouse GSM..._<title>_{barcodes,features,matrix}; CellRanger 3.0.2
filtered matrices, read from the tar in place); GSE140510_series_matrix.txt.gz (GEO sample characteristics, fetched
2026-12-12, text only: genotype and age per GSM).

Animals: all 12. disease: wt -> "control", 5XFAD -> "5xFAD", Trem2-/- -> "Trem2_KO", Trem2-/- 5XFAD ->
"Trem2_KO+5xFAD" (the Trem2 arms are in no contrast; kept for Trem2-dependence checks). donor = "zhou_" + GEO title
(WT1, WT_5XFAD1, ...), sample = GSM. Age 7 months = 7/12 years (fxfad_vs_control). Sex: male (paper Methods: "3 male
mice
per genotype"; GEO does not say), checked per animal with Xist / chrY genes in the log.
Region: GEO says only "nuclei of brain" (left hemisphere); the paper describes the 7-month data as cortex ("the
5XFAD cortex", Fig. 1e,f; the cortex/hippocampus split belongs to the pooled 15-month arm, not used) and the
inventory lists cortex: region "cortex". The data agree only in part: no dentate granule cells (C1ql2 absent; the log
reports Prox1 / Satb2 / Rorb per mouse), but about 10% of nuclei are striatal projection neurons, so the tissue is
cortex with some striatum (those nuclei are Unknown, below). Cell classes: no author labels in GEO. The loader runs the
engine's marker clustering itself
(oktopy.harmonise.annotate_by_markers, same rules and seed; author_cell_type = the cluster, engine_class = the class the
engine gave it) and then (_common.cluster_flag_striatal, rules of 2026-12-12 for review): clusters of striatal
projection neurons (Gpr88 and Rgs9 detected in >= half of the nuclei, Slc17a7 rare) -> Unknown (author label
'SPN_<cluster>'); every other cluster's class is checked against detection of its own genes (_common.checked_class):
neuron-glia and excitatory-inhibitory doublet clusters, low-quality clusters without the genes of their class and
non-cortical GABAergic clusters (Meis2+, no Lhx6 / Vip / Lamp5: olfactory bulb or striatum-like) -> Unknown; neuronal
clusters the engine left as 'Neurons (other)' or gave a glial class -> Excitatory / Inhibitory by Slc17a7 / Gad1-Gad2.
The log lists every change. No pair (WT mice bought from
Jackson, not littermates). pmi and braak_nft NaN.
"""
import re
import tarfile

import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "zhou2020_5xfad"
TAR = DIR / "GSE140510_RAW.tar"
SERIES = DIR / "GSE140510_series_matrix.txt.gz"
AUTHOR_TO_CLASS = {}  # filled by load(): marker clusters (striatal ones -> Unknown)
DISEASE = {"wt": "control", "5XFAD": "5xFAD", "Trem2-/-": "Trem2_KO", "Trem2-/- 5XFAD": "Trem2_KO+5xFAD"}


def load():
    import anndata as ad

    s = C.series_table(SERIES).set_index("geo_accession")
    parts, genes, obs = [], [], []
    with tarfile.open(TAR) as t:
        names = t.getnames()
        pres = sorted({n[: -len("_matrix.mtx.gz")] for n in names if n.endswith("_matrix.mtx.gz")})
        for pre in pres:
            gsm = pre.split("_")[0]
            read = lambda kind: t.extractfile(f"{pre}_{kind}").read()  # noqa: E731
            m, bc, sym, _ = C.read_mtx(read("matrix.mtx.gz"), read("barcodes.tsv.gz"), read("features.tsv.gz"))
            r = s.loc[gsm]
            geno = r["mouse genotype"]
            assert r.age == "7 months", (gsm, r.age)
            assert pre.endswith(re.sub(r"(\d+)$", r"_\1", r.title)), (pre, r.title)
            parts.append(m)
            genes.append(sym)
            obs.append(pd.DataFrame({
                "donor": "zhou_" + r.title, "sample": gsm, "region": "cortex", "disease": DISEASE[geno],
                "disease_raw": geno, "sex": "M", "age": 7 / 12, "pmi": np.nan, "braak_nft": np.nan,
                "author_cell_type": np.nan}, index=gsm + "_" + bc))
            print(f"{gsm} {r.title} ({geno}): {m.shape[0]} nuclei", flush=True)
    X, allg = C.stack(parts, genes)
    a = ad.AnnData(X, obs=pd.concat(obs), var=pd.DataFrame(index=allg))
    print(a.obs.groupby("disease").donor.nunique().to_string(), flush=True)
    print("sex check:\n" + C.sex_check(a).to_string(), flush=True)
    # region check: share of nuclei with Prox1 (dentate granule cells) or Satb2 / Rorb (neocortex) detected
    for g in ["Prox1", "Satb2", "Rorb"]:
        if g in a.var_names:
            det = pd.Series(np.asarray((a[:, g].X > 0).sum(axis=1)).ravel() > 0, index=a.obs_names)
            print(g, "detected share per mouse:", det.groupby(a.obs.donor.values).mean().round(3).to_dict(), flush=True)
    C.cluster_flag_striatal(a, AUTHOR_TO_CLASS)
    return a
