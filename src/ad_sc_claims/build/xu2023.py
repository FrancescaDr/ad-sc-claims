"""xu2023: Xu et al. 2023 (Nat Aging), putamen snRNA-seq of 4 controls, 4 AD and 4 PD donors, NCBI GEO GSE161045
(one 10x matrix per donor). Added 2026-12-12 (the user: extend the atlas to more datasets; a region no AD paper
studied, so every AD claim tested here is evidence on whether it extends beyond its region).

Files: links to the PD project's copies (raw/xu2023/GSE161045: the extracted GSE161045_RAW.tar;
raw/xu2023/GSE161045_family.soft.gz; raw/supplements/xu2023: Supplementary Table 1, donor data, with its sheet saved as
Table_S1_Patient_information.tsv). Donors: AD = the
4 AD donors, control = the 4 controls; the 4 PD donors are disease "other" (in no AD contrast). Braak NFT stage
from Table 1 (roman numerals -> 0-6). No author cell labels are deposited: classes from marker clustering.
"""
import gzip

import numpy as np
import pandas as pd

from oktopy.config import RAW

DIR = RAW / "xu2023"
SUPP = RAW / "supplements" / "xu2023" / "43587_2023_363_MOESM3_ESM.xlsx"
AUTHOR_TO_CLASS = {}  # no author labels: labelled by marker clustering
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def soft():
    rows, cur = [], None
    for line in gzip.open(DIR / "GSE161045_family.soft.gz", "rt"):
        if line.startswith("^SAMPLE"):
            cur = {"gsm": line.split("=")[1].strip()}
            rows.append(cur)
        elif cur is not None and line.startswith("!Sample_title"):
            cur["title"] = line.split("=", 1)[1].strip()
        elif cur is not None and line.startswith("!Sample_characteristics_ch1"):
            kv = line.split("=", 1)[1].strip().split(":", 1)
            if len(kv) == 2:
                cur[kv[0].strip()] = kv[1].strip()
    return pd.DataFrame(rows)


def donors():
    tsv = SUPP.with_name("Table_S1_Patient_information.tsv")  # the sheet as text (read without openpyxl)
    t = pd.read_csv(tsv, sep="\t") if tsv.exists() else pd.read_excel(SUPP, sheet_name="Table_S1_Patient_information",
                                                                       header=2)
    t.columns = [str(c).strip() for c in t.columns]
    t = t[t["Case"].notna() & t["Case"].astype(str).str.contains("-")].copy()
    t["Case"] = t["Case"].astype(str).str.strip()
    return t.set_index("Case")


def load():
    import anndata as ad
    import scipy.io
    import scipy.sparse as sp

    meta = donors()
    parts = []
    for _, r in soft().iterrows():
        prefix = next((DIR / "GSE161045").glob(r.gsm + "_*_matrix.mtx.gz")).name.replace("_matrix.mtx.gz", "")
        f = DIR / "GSE161045"
        m = scipy.io.mmread(f / f"{prefix}_matrix.mtx.gz").T.tocsr()
        bc = pd.read_csv(f / f"{prefix}_barcodes.tsv.gz", header=None)[0].astype(str).values
        feat = pd.read_csv(f / f"{prefix}_features.tsv.gz", header=None, sep="\t")
        a = ad.AnnData(sp.csr_matrix(m, dtype=np.float32), obs=pd.DataFrame(index=bc),
                       var=pd.DataFrame(index=feat[1].astype(str).values))
        a.var_names_make_unique()
        short = r.title.replace("Putamen_", "")  # CTRL1 / AD1 / PD1
        stem = short.rstrip("0123456789")
        donor = stem + "-" + short[len(stem):]  # CTRL-1 (Table S1)
        d = meta.loc[donor]
        disease = {"control": "control", "Alzheimer disease (AD)": "AD"}.get(r.diagnosis, "other")
        a.obs = pd.DataFrame({
            "donor": "xu" + donor, "sample": r.title, "region": "putamen", "disease": disease,
            "disease_raw": r.diagnosis, "sex": str(d["Sex"]).strip(), "age": float(d["Age at death (years)"]),
            "pmi": float(d["PMI:  (hours)"]), "braak_nft": ROMAN.get(str(d["Braak NFT stage"]).strip(), np.nan),
            "author_cell_type": np.nan}, index=r.gsm + "_" + a.obs_names)
        parts.append(a)
    out = ad.concat(parts, merge="same")
    assert out.obs.donor.nunique() == 12
    return out
