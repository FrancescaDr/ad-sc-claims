"""dharshini2026: Dharshini et al. 2026 (Nat Commun), snRNA-seq of three neocortical areas (BA9 prefrontal, BA7
precuneus, BA17 primary visual) of 46 donors staged by AD pathology, CELLxGENE release (collection
0d35c0fd-ef0b-4b70-bce6-645a4660e5fa; GEO GSE263468). Added 2026-12-12 (the user: extend the atlas to more datasets).

Source: raw/dharshini2026_l4/7bfa165b-b3af-4f84-9a89-ca22d3e093f3.h5ad (424,528 nuclei). Raw UMI counts are raw/X
(X is normalised); var_names are Ensembl ids, symbols from var feature_name. Rows of kept nuclei are streamed
(oktopy.h5io.read_csr).

Libraries: each tissue sample gave two suspensions, all nuclei and NeuN+ sorted neuronal nuclei (obs SORT). Only
the "All Nuclei" libraries are kept: the engine's sorted-unit handling (obs `enrichment`, config sorted_classes) is
for microglia-sorted nuclei, and NeuN-sorted libraries would distort composition and mix neuron-enriched with
unsorted units of one donor x region. The NeuN libraries (259,454 nuclei) are left out.
disease, from the authors' pathology group (Disease.Group; paper: low = no tau/amyloid, low ADNC or PART with Braak
I-III; intermediate = Braak III-IV with diffuse or sparse (C1) neuritic plaques; high = Braak V-VI with C2/C3
plaques): high and intermediate -> "AD" (the authors' neuropathological diagnosis, NP.Diagonis, is AD for every
donor of both groups; intermediate donors then form ADearly_vs_control, high donors ADlate_vs_control); low ->
"control" (includes PART donors and the few low-group donors whose NP diagnosis is AD on diffuse plaques only).
disease_raw = "<group> (<NP diagnosis>)". braak_nft: Braak.stage roman -> 0-6. cerad: the Amyloid column (No / DP
(C0) / C1-C3). apoe4: Y if APOE_class carries E4 (nan -> unknown). age: Age ('95 or above' -> 95, flagged in
age_censored). pmi: PMI.hr. (unknown -> NaN). sex from CELLxGENE.
region: BA9 -> "DLPFC", BA7 -> "parietal", BA17 -> "occipital". donor = "dh" + donor_id; sample = the release's
sample id; assay (10x 3' v3 / v2 / Drop-seq) kept as an obs column. Nuclei flagged is_primary_data False (released
also in another CELLxGENE dataset) are kept: they are not duplicated within this file.
Cell classes: author_cell_type = Author_Annotation (e.g. 'Ex2:[CUX2-RORB-GLIS3-LRRC2]'), mapped through the
authors' major type (Major_celltypes: Excitatory, Inhibitory, Oligodendrocytes, Astrocytes, OPC, Microglia,
Vascular), except that the three Vascular subtypes are split: Endothelial -> Endothelial, Pericytes -> Pericytes,
VLMC -> Fibroblasts (as in PsychAD and SEA-AD; CELLxGENE calls all three 'blood vessel endothelial cell');
major_author keeps the major type. Only 'All Nuclei' libraries are kept, so 41 of the 46 donors remain (5 donors have
NeuN-sorted libraries only).
"""
import re

import numpy as np
import pandas as pd

from oktopy.config import RAW

PATH = RAW / "dharshini2026_l4" / "7bfa165b-b3af-4f84-9a89-ca22d3e093f3.h5ad"
MAJOR_TO_CLASS = {"Excitatory": "Excitatory neurons", "Inhibitory": "Inhibitory neurons",
                  "Oligodendrocytes": "Oligodendrocytes", "Astrocytes": "Astrocytes", "OPC": "OPCs",
                  "Microglia": "Microglia", "Vascular": "Endothelial"}
VASCULAR = {"Pericytes": "Pericytes", "VLMC": "Fibroblasts", "Endothelial": "Endothelial"}  # split the Vascular type
AUTHOR_TO_CLASS = {}  # filled by load(): each Author_Annotation -> the class of its major type
REGION = {"Frontal Cx (BA9)": "DLPFC", "Precuneous (BA7)": "parietal", "Primary Visual Cx (BA17)": "occipital"}
DISEASE = {"high": "AD", "int": "AD", "low": "control"}
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def load():
    import anndata as ad
    from oktopy.h5io import read_csr, read_df

    o = read_df(PATH, "obs")
    keep = o["SORT"].astype(str).eq("All Nuclei").values
    print(f"keeping {keep.sum()} / {len(keep)} nuclei (All Nuclei libraries); donors "
          f"{o.donor_id[keep].nunique()} of {o.donor_id.nunique()}", flush=True)
    o = o[keep]
    var = read_df(PATH, "var")
    rv = read_df(PATH, "raw/var")
    assert rv.index.equals(var.index), "raw/var differs from var"
    X = read_csr(PATH, "raw/X", rows=keep, chunk=100_000)

    pairs = o[["Author_Annotation", "Major_celltypes"]].astype(str).drop_duplicates()
    assert not pairs.Author_Annotation.duplicated().any(), "an author label spans two major types"
    AUTHOR_TO_CLASS.clear()
    AUTHOR_TO_CLASS.update({r.Author_Annotation: VASCULAR.get(r.Author_Annotation, MAJOR_TO_CLASS[r.Major_celltypes])
                            for r in pairs.itertuples()})
    print("AUTHOR_TO_CLASS:", AUTHOR_TO_CLASS, flush=True)

    age_raw = o["Age"].astype(str)
    group = o["Disease.Group"].astype(str)
    apoe = o["APOE_class"].astype(str)
    obs = pd.DataFrame({
        "donor": ("dh" + o["donor_id"].astype(str)).values, "sample": o["sample"].astype(str).values,
        "region": o["Brain.Region"].astype(str).map(REGION).values,
        "disease": group.map(DISEASE).values,
        "disease_raw": (group + " (" + o["NP.Diagonis"].astype(str) + ")").values,
        "sex": o["sex"].astype(str).map({"male": "M", "female": "F"}).values,
        "age": age_raw.map(lambda s: 95.0 if s.startswith("95") else _num(s)).values,
        "age_censored": age_raw.str.startswith("95").values,
        "pmi": o["PMI.hr."].astype(str).map(_num).values,
        "braak_nft": o["Braak.stage"].astype(str).map(ROMAN).astype(float).values,
        "author_cell_type": o["Author_Annotation"].astype(str).values,
        "major_author": o["Major_celltypes"].astype(str).values,
        "cerad": o["Amyloid"].astype(str).values,
        "apoe4": np.where(apoe.eq("nan"), "unknown", np.where(apoe.str.contains("E4"), "Y", "N")),
        "apoe": apoe.values, "assay": o["assay"].astype(str).values, "rin": o["RIN"].astype(str).values,
        "is_primary_data": o["is_primary_data"].astype(bool).values,
    }, index=o.index.astype(str))
    del o
    for c in ("region", "disease", "sex"):
        assert obs[c].notna().all(), f"unmapped {c}"
    d = obs.groupby(["donor", "region"]).first()
    print(pd.crosstab(d.index.get_level_values("region"), d.disease).to_string(), flush=True)
    print(pd.crosstab(obs.groupby("donor").first().braak_nft, obs.groupby("donor").first().disease_raw).to_string(),
          flush=True)
    genes = pd.DataFrame({"gene_ids": var.index.astype(str)}, index=pd.Index(var["feature_name"].astype(str).values))
    a = ad.AnnData(X, obs=obs, var=genes)
    a.var_names_make_unique()
    return a
