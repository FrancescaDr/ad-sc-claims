"""gse288295: 5xFAD and wild-type mouse dorsal hippocampus at 3, 9 and 18 months, 10x multiome (snRNA + snATAC), NCBI
GEO GSE288295 (no paper linked yet). Added 2026-12-12 (the user: test the claims in mouse models).

Files (raw/gse288295_5xfad_hip): one GSE288295_<library>_filtered_feature_bc_matrix.h5 per animal (58: the 3-month
cohort and the sedentary 9- and 18-month animals; the exercise and H-151 arms were not downloaded); only the 'Gene
Expression' features are read (the ATAC peaks in the same matrices are dropped). GSE288295_mouseAD_metadata.tsv.gz:
the authors' per-nucleus table (library_id, mouse_id, genotype, sex, age, intervention, celltype, cluster) of the
nuclei that passed their QC. GSE288295_series_matrix.txt.gz (GEO sample characteristics, fetched 2026-12-12, text
only) is used to check the library -> animal assignment.

Animals: every animal with an h5 (58): 3 months 4 M + 4 F per genotype; 9 months sedentary 5xFAD 5 M + 8 F, WT 5 M + 2
F;
18 months sedentary 5xFAD 6 M + 4 F, WT 6 M + 6 F. disease: 5XFAD -> "5xFAD", WT -> "control". One library per
animal: donor = "g288_" + the authors' mouse_id, sample = library id. Age in years (months / 12: 0.25, 0.75, 1.5):
the 3-month animals enter fxfad_early_vs_control, the 9- and 18-month ones fxfad_vs_control. No natural
one-case-one-control block (pair not set).
Nuclei: only those in the authors' metadata (their QC), with their labels: author_cell_type = celltype (24 types),
cluster_author = their finer cluster (DAM, DAO, HMG, IFN, ...). Region "hippocampus". pmi and braak_nft NaN.
"""
import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "gse288295_5xfad_hip"
META = DIR / "GSE288295_mouseAD_metadata.tsv.gz"
SERIES = DIR / "GSE288295_series_matrix.txt.gz"

EXC, INH, NEU = "Excitatory neurons", "Inhibitory neurons", "Neurons (other)"
AUTHOR_TO_CLASS = {
    "DG": EXC, "CA1": EXC, "CA2-3": EXC, "SUB": EXC,
    "Sst": INH, "Pvalb": INH, "Vip": INH, "Lamp5": INH, "Sncg": INH, "Chandelier": INH, "Meis2": INH,
    "NBL": NEU, "Cajal-Retzius": NEU,
    "Astro": "Astrocytes", "Micro": "Microglia", "PVM": "Immune (other)", "Oligo": "Oligodendrocytes",
    "IOL": "Oligodendrocytes", "OPC": "OPCs", "Endo": "Endothelial", "SMC-Peri": "Pericytes", "VLMC": "Fibroblasts",
    "RGL": "Unknown", "Choroid-plexus": "Unknown",
}
DISEASE = {"5XFAD": "5xFAD", "WT": "control"}
AGE_YEARS = {"3M": 3 / 12, "9M": 9 / 12, "18M": 18 / 12}


def load():
    import anndata as ad

    meta = pd.read_csv(META, sep="\t", index_col=0)
    # GEO check: the RNA sample of each library has the same genotype / age / sex as the per-nucleus table
    s = C.series_table(SERIES)
    s = s[s.title.str.endswith("_RNA")].copy()
    s["library"] = s.title.str.split(", ").str[1].str.replace("_RNA$", "", regex=True)
    s = s.set_index("library")
    parts, genes, obs = [], [], []
    for f in sorted(DIR.glob("GSE288295_*_filtered_feature_bc_matrix.h5")):
        lib = f.name[len("GSE288295_"):-len("_filtered_feature_bc_matrix.h5")]
        m, bc, sym, _ = C.read_10x_h5(f)
        idx = pd.Index(lib + "_" + bc)
        keep = idx.isin(meta.index)
        mm = meta.loc[idx[keep]]
        assert mm.library_id.eq(lib).all() and mm.mouse_id.nunique() == 1, lib
        r = mm.iloc[0]
        g = s.loc[lib]
        assert r.intervention in ("Sed", "na"), (lib, r.intervention)
        geo, ours = (g.genotype.upper(), g.age, g.sex[0].upper()), (r.genotype.upper(), r.age, r.sex)
        assert geo == ours, (lib, dict(g), dict(r))
        parts.append(m[np.where(keep)[0]])
        genes.append(sym)
        obs.append(pd.DataFrame({
            "donor": "g288_" + str(r.mouse_id), "sample": lib, "region": "hippocampus",
            "disease": DISEASE[r.genotype], "disease_raw": r.genotype, "sex": r.sex, "age": AGE_YEARS[r.age],
            "pmi": np.nan, "braak_nft": np.nan,
            "author_cell_type": mm.celltype.astype(str).values, "cluster_author": mm.cluster.astype(str).values,
            "intervention": r.intervention}, index=idx[keep]))
        print(f"{lib}: {r.mouse_id} {r.genotype} {r.age} {r.sex}: {keep.sum()} of {len(bc)} nuclei in the authors' "
              "table", flush=True)
    X, allg = C.stack(parts, genes)
    obs = pd.concat(obs)
    a = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=allg))
    d = obs.groupby("donor").first()
    print(f"{d.shape[0]} animals, {a.n_obs} nuclei", flush=True)
    print(pd.crosstab([d.age, d.sex], d.disease).to_string(), flush=True)
    print(C.sex_check(a).groupby("inferred").size().to_string(), flush=True)
    chk = C.sex_check(a).join(d.sex)
    bad = chk[(chk.inferred != chk.sex)]
    if len(bad):
        print("WARNING sex check disagrees:\n" + bad.to_string(), flush=True)
    return a
