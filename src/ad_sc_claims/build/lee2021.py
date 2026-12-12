"""lee2021: Lee et al. 2021 (Cell Rep), scRNA-seq of FACS-enriched live hippocampal cells of PS2APP and
non-transgenic mice at 7, 15 and 20-22 months (one 10x library per mouse), NCBI GEO GSE160512 (7 and 15 months) and
GSE181786 (20-22 months, also TauPS2APP). Added 2026-12-12 (the user: test the claims in mouse models).

Files (raw/lee2021_ps2app): GSE160512_RAW.tar and GSE181786_RAW.tar (per mouse GSM..._SAM<id>.txt.gz: a dense
gene x cell UMI table, Ensembl gene ids, from the authors' GSNAP pipeline; read from the tars in place);
GSE160512_PS2APPTsneCoordinatesAndClusterAssignments.txt.gz and GSE181786_TsneCoordinatesAndClusterAssignments.txt.gz
(the authors' per-cell table: sample, genotype, age, cluster interpretation; GSE160512 also microglia / astrocyte /
oligodendrocyte subclusters); the two series matrices (GEO characteristics, fetched 2026-12-12, text only).
Gene symbols: the tables carry Ensembl ids only; symbols come from the CellRanger mm10 feature lists of two other
mouse datasets on disk (raw/gse288295_5xfad_hip, mm10 2020-A / Ensembl 98, first; then raw/zhou2020_5xfad,
Ensembl 93); ids found in neither are dropped (count in the log); symbols shared by several ids are summed.

Animals: all 23. disease: NonTg / Non-Tg -> "control", PS2APP -> "PS2APP", TauPS2APP (3 mice, 20-22 months) ->
"other" (amyloid plus P301L tau: in no contrast). Cells: only those in the authors' tables (their QC), with their
labels (author_cell_type = cluster interpretation; 'Double-positive' and the mixed-label clusters of GSE160512 ->
Unknown). GSE181786 'Neuron' -> Excitatory neurons (the counterpart of GSE160512 'excitatoryNeuron'; the marker
check's majority call is excitatory); Reelin / Neuron-Reelin (Cajal-Retzius-like) -> Neurons (other); COP (committed
oligodendrocyte precursors) -> Oligodendrocytes (the marker check's majority call).
donor = "lee_" + SAM id, sample = GSM. Age in years: 7 months 0.583, 15 months 1.25, 20-22 months 1.75 (the midpoint;
GEO gives the range only).
Sex: GEO is contradictory (GSE160512 characteristics say female at both ages, its design text says male at 15
months; GSE181786 says male), so sex is inferred per mouse from Xist vs chrY genes (Ddx3y, Eif2s3y, Kdm5d, Uty) and
the GEO value kept as sex_geo (and used where neither signal is present: SAM24359431, a 7-month PS2APP mouse with
neither Xist nor chrY reads, stays F as GEO says); the log lists both. Result: the 15-month mice are male (GEO
characteristics say female), the 7-month mice female, the 20-22-month mice male.
pair: not set. Sample ids come in consecutive case / control runs (e.g. SAM24356161 Non-Tg / SAM24356162 PS2APP),
which suggests processing pairs, but GEO does not document them.
Cells are FACS-enriched live cells (not nuclei; dissociation biases composition towards glia: few neurons).
Region "hippocampus". pmi and braak_nft NaN.
"""
import gzip
import io
import tarfile

import numpy as np
import pandas as pd

from oktopy.config import RAW
from ad_sc_claims.build import _common as C

DIR = RAW / "lee2021_ps2app"
SERIES = {"GSE160512": DIR / "GSE160512_series_matrix.txt.gz", "GSE181786": DIR / "GSE181786_series_matrix.txt.gz"}
CELLS = {"GSE160512": DIR / "GSE160512_PS2APPTsneCoordinatesAndClusterAssignments.txt.gz",
         "GSE181786": DIR / "GSE181786_TsneCoordinatesAndClusterAssignments.txt.gz"}
TARS = {"GSE160512": DIR / "GSE160512_RAW.tar", "GSE181786": DIR / "GSE181786_RAW.tar"}

EXC, NEU, U = "Excitatory neurons", "Neurons (other)", "Unknown"
AUTHOR_TO_CLASS = {
    # GSE181786
    "Microglia": "Microglia", "Oligodendrocyte": "Oligodendrocytes", "OPC": "OPCs", "COP": "Oligodendrocytes",
    "Neuron": EXC,
    "Neuron-Reelin": NEU, "Astrocyte": "Astrocytes", "BMEC": "Endothelial", "Pericyte": "Pericytes",
    "VSMC": "Pericytes", "VLMC": "Fibroblasts", "T cell": "T cells", "PVM": "Immune (other)",
    "Dendritic cell": "Immune (other)", "Ependymal cell": U, "Choroid plexus": U, "Double-positive": U,
    # GSE160512
    "oligodendrocyte": "Oligodendrocytes", "microglia": "Microglia", "astrocyte": "Astrocytes",
    "excitatoryNeuron": EXC, "Reelin": NEU, "pericyte": "Pericytes", "TCell": "T cells",
    "miscellaneousImmune": "Immune (other)", "NPC": U, "ependymal": U, "choroid": U, "pericyteBMEC": U,
    "microOPC": U, "microAstro": U, "ReelinOPC": U,
}
DISEASE = {"NonTg": "control", "Non-Tg": "control", "PS2APP": "PS2APP", "TauPS2APP": "other"}
AGE = {"7 months": 7 / 12, "15 months": 15 / 12, "20-22 months": 21 / 12}


def symbol_map():
    """Ensembl id -> symbol from CellRanger mm10 feature lists on disk (gse288295 first, then zhou2020)."""
    m = {}
    h5 = sorted((RAW / "gse288295_5xfad_hip").glob("*_filtered_feature_bc_matrix.h5"))[0]
    import h5py
    with h5py.File(h5, "r") as h:
        ids = h["matrix/features/id"][:].astype(str)
        names = h["matrix/features/name"][:].astype(str)
        types = h["matrix/features/feature_type"][:].astype(str)
    m.update({i: n for i, n, t in zip(ids, names, types) if t == "Gene Expression"})
    with tarfile.open(RAW / "zhou2020_5xfad" / "GSE140510_RAW.tar") as t:
        f = next(n for n in t.getnames() if n.endswith("_features.tsv.gz"))
        z = pd.read_csv(io.BytesIO(gzip.decompress(t.extractfile(f).read())), sep="\t", header=None)
    for i, n in zip(z[0].astype(str), z[1].astype(str)):
        m.setdefault(i, n)
    return m


def read_table(fh, chunk=2000):
    """Dense gene x cell table (first column gene id) -> (cells x genes CSR, cell ids, gene ids), in gene chunks."""
    import scipy.sparse as sp
    blocks, genes, cells = [], [], None
    for df in pd.read_csv(fh, sep="\t", index_col=0, chunksize=chunk, compression="gzip"):
        if cells is None:
            cells = df.columns.astype(str).values
        blocks.append(sp.csr_matrix(df.values.astype(np.float32)))
        genes.extend(df.index.astype(str))
    return sp.vstack(blocks).T.tocsr(), cells, np.array(genes)


def load():
    import anndata as ad

    sym = symbol_map()
    parts, genes, obs = [], [], []
    for gse in ("GSE160512", "GSE181786"):
        s = C.series_table(SERIES[gse])
        s["sam"] = s.title.str.extract(r"\[(SAM\d+)\]")[0]
        s = s.set_index("sam")
        cells = pd.read_csv(CELLS[gse], sep="\t")
        if gse == "GSE181786":
            cells = cells.rename(columns={"samID": "sampleID", "Genotype": "genotype", "interpretation": "label"})
            cells["age"] = "20-22 months"
            cells["subcluster"] = ""
            cells["cid"] = cells.cellID.str.replace(r"-1$", ".1", regex=True)
        else:
            cells = cells.rename(columns={"allCells.cluster.interpretation": "label"})
            sub = cells[["microglia.subCluster", "astrocyte.subCluster", "oligodendrocyte.subCluster"]].astype(str)
            cells["subcluster"] = sub.apply(lambda r: ";".join(x for x in r if x not in ("NA", "nan")), axis=1)
            cells["cid"] = cells.cellID.astype(str)
        cells = cells.set_index("cid")
        with tarfile.open(TARS[gse]) as t:
            for name in sorted(t.getnames()):
                gsm, sam = name.replace(".txt.gz", "").split("_")
                m, cid, gid = read_table(t.extractfile(name))
                cc = cells[cells.sampleID.eq(sam)]
                keep = pd.Index(cid).isin(cc.index)
                cc = cc.loc[cid[keep]]
                r = s.loc[sam]
                assert r.geo_accession == gsm and cc.genotype.nunique() == 1, (gsm, sam)
                geno = cc.genotype.iloc[0]
                assert DISEASE[geno] == DISEASE[r.get("genotype/variation", "") or r.group.split()[-1]], (sam, geno)
                age = cc.age.iloc[0]
                ok = np.array([g in sym for g in gid])
                umi = np.asarray(m[np.where(keep)[0]].sum(axis=0)).ravel()
                lost = umi[~ok].sum() / max(umi.sum(), 1)
                parts.append(m[np.where(keep)[0]][:, np.where(ok)[0]])
                genes.append([sym[g] for g in gid[ok]])
                obs.append(pd.DataFrame({
                    "donor": "lee_" + sam, "sample": gsm, "region": "hippocampus", "disease": DISEASE[geno],
                    "disease_raw": geno, "sex_geo": {"male": "M", "female": "F"}.get(r.get("sex", ""), "M"),
                    "age": AGE[age], "pmi": np.nan, "braak_nft": np.nan,
                    "author_cell_type": cc.label.astype(str).values, "subcluster_author": cc.subcluster.values,
                    "series": gse}, index=gsm + "_" + cid[keep]))
                print(f"{gse} {gsm} {sam} {geno} {age}: {keep.sum()} of {len(cid)} cells in the authors' table; "
                      f"{(~ok).sum()} of {len(gid)} gene ids without a symbol ({100 * lost:.2f}% of UMIs)", flush=True)
    X, allg = C.stack(parts, genes)
    a = ad.AnnData(X, obs=pd.concat(obs), var=pd.DataFrame(index=allg))
    chk = C.sex_check(a)
    inferred = a.obs.donor.map(chk.inferred)
    a.obs["sex"] = np.where(inferred.eq("?"), a.obs.sex_geo, inferred)
    d = a.obs.groupby("donor").first()
    print("sex check:\n" + chk.join(d[["sex_geo", "age", "disease"]]).to_string(), flush=True)
    print(pd.crosstab([d.age.round(3), d.sex], d.disease).to_string(), flush=True)
    return a
