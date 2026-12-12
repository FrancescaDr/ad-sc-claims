"""chia2025: Chia et al. 2025 (Genome Med), prefrontal cortex (middle frontal gyrus) snRNA-seq of 4 controls (NCI),
4 AD, 6 DLB and 6 PDD donors, NCBI GEO GSE303823. Added 2026-12-12 (the user: extend the atlas to more datasets).

File: raw/chia2025/converted, a link to the PD project's conversion of GSE303823_rna_annotated.rds (raw integer UMI
counts, genes, barcodes and the authors' cell metadata). AD = the 4 AD donors, control = the 4 NCI donors; DLB and
PDD donors are disease "other" (in no AD contrast). Braak NFT stage from Table S1, matched to the GEO sample IDs in
order within each group (checked in the PD project by identical per-cell-type counts). Age is given only as a
group mean: not used.
"""
import numpy as np
import pandas as pd

from oktopy.config import RAW

D = RAW / "chia2025" / "converted"
AUTHOR_TO_CLASS = {"Oligodendrocyte": "Oligodendrocytes", "Inhibitory neuron": "Inhibitory neurons",
                   "Excitatory neuron": "Excitatory neurons", "Astrocyte": "Astrocytes", "OPC": "OPCs",
                   "Microglia": "Microglia", "Endothelial cell": "Endothelial", "Ependymal cell": "Unknown"}
DISEASE = {"CTRL": "control", "ADD": "AD", "DLB": "other", "PDD": "other"}
SUPPL_ID = {"CTRL_4": "NCI_1", "CTRL_5": "NCI_2", "CTRL_6": "NCI_3", "CTRL_7": "NCI_4",
            "ADD_4": "AD_1", "ADD_5": "AD_2", "ADD_6": "AD_3", "ADD_7": "AD_4",
            "DLB_2": "DLB_1", "DLB_4": "DLB_2", "DLB_5": "DLB_3", "DLB_6": "DLB_4", "DLB_7": "DLB_5", "DLB_8": "DLB_7",
            "PDD_1": "PDD_1", "PDD_2": "PDD_2", "PDD_4": "PDD_3", "PDD_5": "PDD_4", "PDD_7": "PDD_5", "PDD_9": "PDD_6"}
BRAAK_NFT = {"NCI_1": 3, "NCI_2": 2, "NCI_3": 3, "NCI_4": 1, "AD_1": 6, "AD_2": 6, "AD_3": 6, "AD_4": 6,
             "DLB_4": 3, "DLB_7": 5, "PDD_6": 2}  # Table S1 "B&B stage"; others not given


def load():
    import anndata as ad
    import scipy.io

    X = scipy.io.mmread(D / "counts.mtx.gz").T.tocsr()
    genes = pd.read_csv(D / "genes.tsv", header=None)[0].astype(str).values
    cells = pd.read_csv(D / "barcodes.tsv", header=None)[0].astype(str).values
    m = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0).loc[cells]
    sid = m["sample"].map(SUPPL_ID)
    assert sid.notna().all()
    obs = pd.DataFrame({
        "donor": "chia" + m["sample"].astype(str).values, "sample": m["sample"].values, "region": "PFC",
        "disease": m.group.map(DISEASE).values, "disease_raw": m.group.values, "sex": m.sex.values,
        "age": np.nan, "pmi": np.nan, "braak_nft": sid.map(BRAAK_NFT).values,
        "author_cell_type": m["cell.type"].values}, index=cells)
    assert obs.disease.notna().all()
    return ad.AnnData(X.astype(np.float32), obs=obs, var=pd.DataFrame(index=genes))
