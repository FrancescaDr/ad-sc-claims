"""li2025: Li et al. 2025 (Neuron), temporal cortex snRNA-seq of 29 AD and 27 control donors balanced for APOE genotype
(APOE2 carriers, APOE3/3, APOE4 carriers; Mayo Clinic brain bank), one 10x library per donor, NCBI GEO GSE237718.
Added 2026-12-12 (the user: extend the atlas to more datasets).

Files (raw/li2025_tc): GSE237718_RAW.tar (56 per-donor GSM..._GEX_<n>R.tar.gz, each holding GEX_<n>R/{features,
barcodes,matrix}: CellRanger 3.1.0 matrices against GRCh38 pre-mRNA; read from the nested archives in place);
GSE237718_series_matrix.txt.gz (GEO sample characteristics, fetched 2026-12-12 from the GEO series 'matrix' folder,
6.5 kB of text; the family soft file was not downloaded).

Donors: all 56. disease: 'pathological diagnosis: AD' -> "AD" (neuropathologically confirmed AD), 'Control' ->
"control" (not affected by AD neuropathology; donors with Lewy body disease, TDP-43 proteinopathy or primary
tauopathy were excluded by the authors). apoe4: Y if the APOE genotype carries E4; the genotype is kept as `apoe`.
sex from GEO. Age at death, PMI and Braak stage are only in the paper's Table S1 (not on disk): NaN, so stage
contrasts (ADlate / ADearly, Braak trend) cannot use this dataset. The authors processed donors in 10 same-sex
batches; the batch of each donor is not in GEO.
donor = "li_" + GEO title (GEX_1R ...), sample = GSM. Region "temporal". All nuclei of CellRanger's filtered
matrices are kept (no further QC here).

Cell classes: the authors' cell annotation (their Table S2) is not on disk. The loader runs the engine's marker
clustering itself (oktopy.harmonise.annotate_by_markers; author_cell_type = the cluster, engine_class = the class the
engine gave it) and checks each cluster's class against detection of its lineage genes (_common.cluster_flag_striatal
with striatal=False: the class check of 2026-12-12, for review, with human symbols). On the first build the engine's
classes alone held a 10.5k-nucleus Gad1/Gad2/Lhx6 interneuron cluster called Pericytes, neuron-oligodendrocyte and
glia-glia doublet clusters called Excitatory neurons, Astrocytes, Microglia and OPCs, and a 16k-nucleus cluster with
low Rbfox3/Snap25 and no subtype genes called Neurons (other); the check makes the interneurons Inhibitory and the
doublet and low-quality clusters (about 74k nuclei, 16%) Unknown. No cluster is left as Pericytes: pericytes sit in
the vascular cluster labelled Endothelial (Pdgfrb / Rgs5 detected in ~45% of its nuclei). Note that `oktopy relabel`
(all author labels leiden_*) would replace the checked classes by the engine's own.
"""
import re
import tarfile

import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "li2025_tc"
TAR = DIR / "GSE237718_RAW.tar"
SERIES = DIR / "GSE237718_series_matrix.txt.gz"
AUTHOR_TO_CLASS = {}  # filled by load(): marker clusters -> checked classes
DISEASE = {"AD": "AD", "Control": "control"}


def load():
    import anndata as ad

    s = C.series_table(SERIES).set_index("geo_accession")
    parts, genes, obs = [], [], []
    with tarfile.open(TAR) as outer:
        for name in sorted(outer.getnames()):
            gsm, title = re.match(r"^(GSM\d+)_(GEX_\d+R)\.tar\.gz$", name).groups()
            with tarfile.open(fileobj=outer.extractfile(name), mode="r:gz") as inner:
                rd = {n.rsplit("/", 1)[-1]: n for n in inner.getnames()}
                read = lambda kind: inner.extractfile(rd[kind]).read()  # noqa: E731
                m, bc, sym, _ = C.read_mtx(read("matrix.mtx.gz"), read("barcodes.tsv.gz"), read("features.tsv.gz"))
            r = s.loc[gsm]
            assert r.title == title, (gsm, r.title, title)
            dx, geno = r["pathological diagnosis"], r.genotype
            parts.append(m)
            genes.append(sym)
            obs.append(pd.DataFrame({
                "donor": "li_" + title, "sample": gsm, "region": "temporal", "disease": DISEASE[dx],
                "disease_raw": dx, "sex": {"male": "M", "female": "F"}[r.sex.lower()], "age": np.nan,
                "pmi": np.nan, "braak_nft": np.nan, "author_cell_type": np.nan,
                "apoe4": "Y" if "E4" in geno else "N", "apoe": geno}, index=gsm + "_" + bc))
            print(f"{gsm} {title} {dx} {geno} {r.sex}: {m.shape[0]} nuclei", flush=True)
    X, allg = C.stack(parts, genes)
    a = ad.AnnData(X, obs=pd.concat(obs), var=pd.DataFrame(index=allg))
    d = a.obs.groupby("donor").first()
    print(pd.crosstab([d.apoe, d.sex], d.disease).to_string(), flush=True)
    chk = C.sex_check(a, female=["XIST", "TSIX"], male=["DDX3Y", "EIF1AY", "KDM5D", "UTY", "RPS4Y1"]).join(d.sex)
    bad = chk[chk.inferred != chk.sex]
    print("sex check disagreements:\n" + (bad.to_string() if len(bad) else "none"), flush=True)
    C.cluster_flag_striatal(a, AUTHOR_TO_CLASS, striatal=False)
    return a
