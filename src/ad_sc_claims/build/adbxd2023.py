"""adbxd2023: AD-BXD frontal cortex snRNA-seq (Kaczorowski lab; GEO 'Conserved cell-type specific signature of
resilience to AD nominates role for excitatory intratelencephalic cortical neurons'), female 5XFAD mice on 13 BXD F1
backgrounds (B6 x BXD strain, plus B6 itself) and their non-transgenic littermates at 6 and 14 months, one 10x
library per mouse, NCBI GEO GSE221702. Added 2026-12-12 (the user: test the claims in mouse models).

Files (raw/adbxd2023_fc): GSE221702_RAW.tar (per mouse GSM..._<library>_{barcodes,features,matrix}; CellRanger 3.1.0
filtered matrices, mm10 3.0.0 with introns; read from the tar in place: the library, and so the mouse, is known for
every nucleus); GSE221702_series_matrix.txt.gz (GEO sample characteristics, fetched 2026-12-12, text only:
strain, genotype, age, sex and the contextual fear memory score CFM.Total per GSM).

Animals: all 56. disease: 5XFAD -> "5xFAD", Ntg -> "control". Age in years: 6 months 0.5 (fxfad_vs_control: its
lower bound is 0.5), 14 months 1.167. Sex female (GEO). donor = "bxd_" + library id (CK19007 ...), sample = GSM;
strain (B6xBXD<n>, B6xD2Gpnmb, or B6 for the B6.Cg-Tg(...)6799Vas/Mm cross) and cfm_total (percent freezing) kept as
obs columns.
pair = strain_age (e.g. B6xBXD39_14mo): 27 of the 28 strain x age blocks hold exactly one 5XFAD and one
non-transgenic littermate, so the DE step compares within strain (genetic background) and age. The 14-month
B6xBXD66 block has two non-transgenic mice and no 5XFAD: its pair is left empty (those two mice are not in the paired
fit). Region "cortex" (frontal cortex; the dissection also holds striatal projection neurons, 13% of nuclei, and
olfactory bulb-like Meis2+/Tshz1+ GABAergic neurons, 13%, both set to Unknown below). After the checks 40% of nuclei are
Unknown (also a 19k-nucleus low-quality cluster), with similar shares in 5XFAD and non-transgenic mice (per age group
33-44% on average). Cell classes: no author labels in GEO. The loader runs the engine's marker clustering itself
(oktopy.harmonise.annotate_by_markers, same rules and seed; author_cell_type = the cluster, engine_class = the class the
engine gave it) and then (_common.cluster_flag_striatal, rules of 2026-12-12 for review): clusters of striatal
projection neurons (Gpr88 and Rgs9 detected in >= half of the nuclei, Slc17a7 rare) -> Unknown (author label
'SPN_<cluster>'); every other cluster's class is checked against detection of its own genes (_common.checked_class):
neuron-glia and excitatory-inhibitory doublet clusters, low-quality clusters without the genes of their class and
non-cortical GABAergic clusters (Meis2+, no Lhx6 / Vip / Lamp5: olfactory bulb or striatum-like) -> Unknown; neuronal
clusters the engine left as 'Neurons (other)' or gave a glial class -> Excitatory / Inhibitory by Slc17a7 / Gad1-Gad2.
The log lists every change.
pmi and braak_nft NaN.
"""
import re
import tarfile

import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "adbxd2023_fc"
TAR = DIR / "GSE221702_RAW.tar"
SERIES = DIR / "GSE221702_series_matrix.txt.gz"
AUTHOR_TO_CLASS = {}  # filled by load(): marker clusters (striatal ones -> Unknown)
DISEASE = {"5XFAD": "5xFAD", "Ntg": "control"}
AGE = {"6 months": 0.5, "14 months": 14 / 12}


def samples():
    s = C.series_table(SERIES)
    s["strain_short"] = s.strain.str.replace(r"^B6\.Cg-Tg\(.*$", "B6", regex=True)
    s["block"] = s.strain_short + "_" + s.age.str.replace(" months", "mo")
    n = pd.crosstab(s.block, s.genotype)
    complete = set(n.index[(n["5XFAD"] == 1) & (n["Ntg"] == 1)])
    s["pair"] = np.where(s.block.isin(complete), s.block, "")
    return s.set_index("geo_accession")


def load():
    import anndata as ad

    s = samples()
    parts, genes, obs = [], [], []
    with tarfile.open(TAR) as t:
        names = t.getnames()
        pres = sorted({n[: -len("_matrix.mtx.gz")] for n in names if n.endswith("_matrix.mtx.gz")})
        assert len(pres) == len(s), (len(pres), len(s))
        for pre in pres:
            gsm, lib = re.match(r"^(GSM\d+)_(.+)$", pre).groups()
            read = lambda kind: t.extractfile(f"{pre}_{kind}").read()  # noqa: E731
            m, bc, sym, _ = C.read_mtx(read("matrix.mtx.gz"), read("barcodes.tsv.gz"), read("features.tsv.gz"))
            r = s.loc[gsm]
            parts.append(m)
            genes.append(sym)
            obs.append(pd.DataFrame({
                "donor": "bxd_" + lib, "sample": gsm, "region": "cortex", "disease": DISEASE[r.genotype],
                "disease_raw": r.genotype, "sex": {"female": "F", "male": "M"}[r.sex], "age": AGE[r.age],
                "pmi": np.nan, "braak_nft": np.nan, "author_cell_type": np.nan, "pair": r.pair,
                "strain": r.strain_short, "cfm_total": float(r["cfm.total"])}, index=gsm + "_" + bc))
            print(f"{gsm} {lib} {r.strain_short} {r.age} {r.genotype}: {m.shape[0]} nuclei", flush=True)
    X, allg = C.stack(parts, genes)
    a = ad.AnnData(X, obs=pd.concat(obs), var=pd.DataFrame(index=allg))
    d = a.obs.groupby("donor").first()
    print(pd.crosstab(d.age.round(3), d.disease).to_string(), flush=True)
    print(f"complete pairs: {d.pair[d.pair.ne('')].nunique()}; unpaired animals: {(d.pair == '').sum()}", flush=True)
    chk = C.sex_check(a)
    print("sex check:", chk.inferred.value_counts().to_dict(), flush=True)
    C.cluster_flag_striatal(a, AUTHOR_TO_CLASS)
    return a
