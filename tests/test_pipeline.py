"""Fast smoke tests for the cross-species spatial pipeline.

Run: pytest -q   (needs the CellPhoneDB reference db in data/cpdb; the demo
downloads it once, or see the README).
"""
import os

import pytest

CPDB_DIR = "data/cpdb"
pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(CPDB_DIR, "interaction_input.csv")),
    reason="reference CellPhoneDB db not present in data/cpdb",
)


def test_build_and_annotate(tmp_path):
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.spatial import build_microenvironments, cross_species_niches
    from species_cpdb.run import run_analysis

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"))
    assert db["cross_species_interactions"] > 0

    adata = make_synthetic(seed=0, grid=24)  # smaller grid for speed
    me = build_microenvironments(adata, radius=2.0, n_niches=5)
    assert cross_species_niches(me), "expected at least one mixed-species niche"

    res = run_analysis(
        adata, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
        microenvs=me, iterations=100, threads=2, seed=1,
    )
    hits = res.cross_species_hits(pvalue=0.05)
    assert len(hits) > 0
    # the planted rat-fibroblast TGFB -> human receptor signal should surface
    assert hits["interacting_pair"].str.contains("Tgfb").any()
    assert set(hits["direction"]).issubset({"rat->human", "human->rat"})


def test_visium_v1_deconvolution(tmp_path):
    """v1 path: deconvolve spots -> pseudo-cells -> cross-species hits, + region scope."""
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic_visium_v1
    from species_cpdb.preprocess import deconvolve_to_pseudocells
    from species_cpdb.run import analyze_spatial

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"))
    spot, ab, sig, cts = make_synthetic_visium_v1(seed=0, grid=24)
    units = deconvolve_to_pseudocells(spot, ab, sig, cts, min_abundance=0.1, carry_obs=["region"])
    # pseudo-cells partition the spot: many more units than spots, genes prefixed
    assert units.n_obs > spot.n_obs
    assert all(":" in v for v in units.var_names)

    res = analyze_spatial(units, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
                          radius=1.5, n_niches=5, iterations=100, threads=2, seed=1)
    hits = res.cross_species_hits(pvalue=0.05)
    assert hits["interacting_pair"].str.contains("Tgfb").any()

    # region scope restricts without error and still finds cross-species signal
    res_b = analyze_spatial(units, db_zip=db["db_zip"], out_dir=str(tmp_path / "run_b"),
                            scope="region", region="graft_border", region_key="region",
                            radius=1.5, n_niches=5, iterations=100, threads=2, seed=1)
    assert len(res_b.cross_species_hits(pvalue=0.05)) > 0


def test_neighborhood_engine(tmp_path):
    """Native per-spot adjacency engine finds the planted signal + directions."""
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic_visium_v1
    from species_cpdb.preprocess import deconvolve_to_pseudocells
    from species_cpdb.run import analyze_spatial

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"))
    spot, ab, sig, cts = make_synthetic_visium_v1(seed=0, grid=22)
    units = deconvolve_to_pseudocells(spot, ab, sig, cts, min_abundance=0.1)

    res = analyze_spatial(units, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
                          engine="neighborhood", radius=1.5, iterations=100, seed=1)
    hits = res.cross_species_hits(pvalue=0.05)
    assert len(hits) > 0
    assert hits["interacting_pair"].str.contains("Tgfb").any()
    assert set(hits["direction"]).issubset({"rat->human", "human->rat"})
    assert (hits["n_edges"] > 0).all()


def test_confidence_models_and_fallback():
    """orthology vs interface scoring; interface falls back per-gene."""
    import collections
    from species_cpdb.confidence import get_confidence

    Rec = collections.namedtuple("Rec", "pct_identity orthology_type")
    obs = {"rat": {"TGFBR1": Rec(80, "ortholog_one2one"), "TGFBR2": Rec(78, "ortholog_one2one")}}

    o = get_confidence("orthology")
    i = get_confidence("interface")
    assert o.partner_score(["TGFBR1"], "human", obs) == (1.0, "native")   # reference is native
    so, no = o.partner_score(["TGFBR1", "TGFBR2"], "rat", obs)
    si, ni = i.partner_score(["TGFBR1", "TGFBR2"], "rat", obs)
    assert 0 <= so <= 1 and 0 <= si <= 1
    assert "interface" in ni and "0 fallback" in ni      # both genes in interface seed
    # a gene absent from the interface table falls back to orthology
    sf, nf = i.partner_score(["COL1A1"], "rat", {"rat": {"COL1A1": Rec(90, "ortholog_one2one")}})
    assert "fallback" in nf and abs(sf - 0.90) < 1e-9


def test_interface_conservation_and_per_species_confidence():
    """Interface residues score conservation at the binding site, not whole protein."""
    from species_cpdb.interface import interface_conservation, build_interface_table
    from species_cpdb.confidence import InterfaceConfidence
    import collections, pandas as pd

    human = "MAAAKKKAAA"          # interface residues at positions 5,6,7 = K,K,K
    good = "MAAAKKKAAA"           # identical interface
    bad = "MAAAEEEAAA"           # interface KKK -> EEE (0% conserved) but rest identical
    pct_good, n = interface_conservation(human, good, [5, 6, 7])
    pct_bad, _ = interface_conservation(human, bad, [5, 6, 7])
    assert n == 3 and pct_good == 100.0 and pct_bad == 0.0

    # per-species interface table feeds InterfaceConfidence keyed by (species, gene)
    tbl = pd.DataFrame({"species": ["pig", "mouse"], "human_symbol": ["KDR", "KDR"],
                        "interface_pct_identity": [95.0, 60.0]})
    m = InterfaceConfidence(tbl)
    Rec = collections.namedtuple("Rec", "pct_identity orthology_type")
    obs = {"pig": {"KDR": Rec(80, "ortholog_one2one")}, "mouse": {"KDR": Rec(80, "ortholog_one2one")}}
    sp_pig, _ = m.partner_score(["KDR"], "pig", obs)
    sp_mouse, _ = m.partner_score(["KDR"], "mouse", obs)
    assert abs(sp_pig - 0.95) < 1e-9 and abs(sp_mouse - 0.60) < 1e-9   # per-species differs


def test_ligand_class_proximity_discriminates():
    """Contact-range excludes near-but-untouching pairs; diffusion includes them."""
    import numpy as np, pandas as pd, anndata as ad
    from species_cpdb.spatial import celltype_proximity

    u = ad.AnnData(X=np.zeros((3, 1)))
    u.obs["label"] = pd.Categorical(["human_A", "rat_C", "rat_B"])
    u.obsm["spatial"] = np.array([[0, 0], [0, 0], [1.5, 0]], float)  # C touches A; B is 1.5 away

    contact = celltype_proximity(u, "label", radius=1.0)
    diffuse = celltype_proximity(u, "label", radius=2.0)
    AB = frozenset(("human_A", "rat_B"))
    assert AB not in contact and AB in diffuse


def test_structure_filter_stub():
    import numpy as np, pandas as pd
    import pytest as _pt
    from species_cpdb.structure import (filter_hits_structurally, example_scores_template,
                                         write_fold_inputs)

    hits = pd.DataFrame({"interacting_pair": ["hsa:A_ssc:B", "hsa:C_ssc:D", "hsa:E_ssc:F"],
                         "cross_species": [True, True, True], "mean": [1, 2, 3]})
    scores = example_scores_template(hits)
    scores["iptm"] = [0.9, 0.3, 0.7]                            # other metrics stay NaN
    # NaN metrics (pae/pdockq) are ignored; only iptm judged -> b dropped
    kept = filter_hits_structurally(hits, scores=scores, min_iptm=0.5)
    assert set(kept["interacting_pair"]) == {"hsa:A_ssc:B", "hsa:E_ssc:F"}
    # affinity cutoff on delta_g (more negative = tighter): keep <= -6
    scores["delta_g"] = [-8.0, -2.0, -7.0]
    kept2 = filter_hits_structurally(hits, scores=scores, min_iptm=None, max_delta_g=-6.0)
    assert set(kept2["interacting_pair"]) == {"hsa:A_ssc:B", "hsa:E_ssc:F"}
    with _pt.raises(NotImplementedError):
        filter_hits_structurally(hits)                          # no scores -> stub raises
    with _pt.raises(NotImplementedError):
        filter_hits_structurally(hits, predictor=lambda r: {})  # on-the-fly not wired


def test_run_structural_filter_mock(tmp_path):
    """The tool-runs-folding path: mock backend -> scores -> cutoff filter."""
    import pandas as pd
    from species_cpdb.structure import run_structural_filter, MockFoldingBackend

    hits = pd.DataFrame({
        "interacting_pair": ["ssc:TGFB1_hsa:TGFBR1+hsa:TGFBR2", "ssc:IL6_hsa:IL6R"],
        "cross_species": [True, True],
    })
    seqs = {"ssc:TGFB1": "MAAA", "hsa:TGFBR1": "MBBB", "hsa:TGFBR2": "MCCC",
            "ssc:IL6": "MDDD", "hsa:IL6R": "MEEE"}
    backend = MockFoldingBackend(scores_by_pair={
        "ssc:TGFB1_hsa:TGFBR1+hsa:TGFBR2": {"iptm": 0.85},   # confident -> kept
        "ssc:IL6_hsa:IL6R": {"iptm": 0.30},                  # low -> dropped
    })
    filtered, scores = run_structural_filter(
        hits, seqs, str(tmp_path / "sf"), backend=backend, device="cpu",
        run_prodigy=False, min_iptm=0.5, min_pdockq=None, max_interface_pae=None)
    assert set(scores["interacting_pair"]) == set(hits["interacting_pair"])
    assert set(filtered["interacting_pair"]) == {"ssc:TGFB1_hsa:TGFBR1+hsa:TGFBR2"}


def test_write_fold_inputs(tmp_path):
    import pandas as pd
    from species_cpdb.structure import write_fold_inputs

    hits = pd.DataFrame({"interacting_pair": ["ssc:TGFB1_hsa:TGFBR1+hsa:TGFBR2"],
                         "cross_species": [True]})
    seqs = {"ssc:TGFB1": "MABC", "hsa:TGFBR1": "MDEF", "hsa:TGFBR2": "MGHI"}
    man = write_fold_inputs(hits, seqs, str(tmp_path))
    assert man.loc[0, "n_chains"] == 3 and man.loc[0, "missing_sequences"] == ""
    text = open(man.loc[0, "fasta"]).read()
    assert text.count(">") == 3 and "MABC" in text  # 3-chain multimer FASTA written


@pytest.mark.skipif(
    not os.path.exists(os.path.join(CPDB_DIR, "interaction_input.csv")),
    reason="reference CellPhoneDB db not present",
)
def test_multi_species_db(tmp_path):
    """Any species (mouse/pig/...) and >2 species at once produce cross pairs."""
    import pandas as pd
    from species_cpdb.database import build_cross_species_db

    sm = build_cross_species_db(CPDB_DIR, str(tmp_path / "mouse"), species=["human", "mouse"])
    assert sm["cross_species_interactions"] > 0 and sm["species"] == ["human", "mouse"]
    meta = pd.read_csv(os.path.join(str(tmp_path / "mouse"), "interaction_meta.csv"))
    assert meta["partner_a_id"].str.startswith("mmu").any()   # mouse-prefixed partners exist

    # three species -> all 9 direction combos incl. a non-human/non-human cross
    s3 = build_cross_species_db(CPDB_DIR, str(tmp_path / "three"), species=["human", "pig", "rhesus"])
    m3 = pd.read_csv(os.path.join(str(tmp_path / "three"), "interaction_meta.csv"))
    dirs = set(m3["species_a"] + "->" + m3["species_b"])
    assert "pig->rhesus" in dirs and "rhesus->pig" in dirs


def test_db_without_human(tmp_path):
    """A db for two model organisms: mouse ligand -> rat receptor, no human rows."""
    import pandas as pd
    from species_cpdb.database import build_cross_species_db

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "mr"), species=["mouse", "rat"])
    assert db["species"] == ["mouse", "rat"] and db["cross_species_interactions"] > 0
    meta = pd.read_csv(os.path.join(str(tmp_path / "mr"), "interaction_meta.csv"))

    # both directions are present, and human appears nowhere
    dirs = set(meta["species_a"] + "->" + meta["species_b"])
    assert dirs == {"mouse->rat", "rat->mouse", "mouse->mouse", "rat->rat"}
    assert not meta["partner_a_id"].str.contains("hsa").any()
    assert not meta["partner_b_id"].str.contains("hsa").any()
    genes = pd.read_csv(os.path.join(str(tmp_path / "mr"), "gene_input.csv"))
    assert not genes["gene_name"].str.startswith("hsa:").any()

    # include_human puts it back
    both = build_cross_species_db(CPDB_DIR, str(tmp_path / "mrh"), species=["mouse", "rat"],
                                  include_human=True)
    assert both["species"] == ["human", "mouse", "rat"]


def test_cross_species_confidence_is_transitive():
    """Neither partner native -> the two divergences compound, rather than min()."""
    from species_cpdb.confidence import get_confidence

    model = get_confidence("orthology")
    # same species: the weaker partner sets it (they coevolved)
    assert model.combine(0.9, 0.8, "mouse", "mouse") == pytest.approx(0.8)
    # one side human (score 1.0): unchanged from the old min() behaviour
    assert model.combine(1.0, 0.8, "human", "rat") == pytest.approx(0.8)
    assert model.combine(0.8, 1.0, "rat", "human") == pytest.approx(0.8)
    # neither native: strictly less confident than either alone
    combined = model.combine(0.9, 0.8, "mouse", "rat")
    assert combined == pytest.approx(0.72)
    assert combined < min(0.9, 0.8)


def test_mouse_in_rat_end_to_end(tmp_path):
    """A mouse graft in a rat host runs the whole pipeline with no human anywhere."""
    import pandas as pd
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.run import analyze_spatial

    adata = make_synthetic(seed=0, grid=22, host="rat", graft="mouse")
    assert set(adata.obs["species"]) == {"mouse", "rat"}
    assert not any(str(g).startswith("hsa:") for g in adata.var_names)

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "mr"), species=["mouse", "rat"])
    res = analyze_spatial(adata, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
                          engine="neighborhood", radius=1.5, iterations=80, seed=1)
    hits = res.cross_species_hits(pvalue=0.05)
    assert len(hits) > 0
    assert set(hits["direction"]) <= {"mouse->rat", "rat->mouse"}
    assert (hits["confidence"] <= 1.0).all() and (hits["confidence"] > 0).all()


def test_keep_human_only_needs_human(tmp_path):
    from species_cpdb.database import build_cross_species_db

    with pytest.raises(ValueError, match="keep_human_only"):
        build_cross_species_db(CPDB_DIR, str(tmp_path / "x"), species=["mouse", "rat"],
                               keep_human_only=True)
def test_microenvironments_survive_many_labels():
    """Many labels -> every mean fraction under presence_threshold, but no crash."""
    import warnings
    import numpy as np
    import anndata as ad
    from species_cpdb.spatial import build_microenvironments

    n = 40                                   # e.g. 20 cell types x 2 species
    adata = ad.AnnData(X=np.zeros((n, 2)))
    adata.obs["label"] = [f"human_ct{i}" for i in range(n)]
    adata.obsm["spatial"] = np.random.default_rng(0).random((n, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        me = build_microenvironments(adata, radius=5.0, n_niches=3)   # radius covers all
    assert any("presence_threshold" in str(w.message) for w in caught)
    # no label is dropped: CellPhoneDB ignores any cell type with no microenvironment
    assert set(me["cell_type"]) == set(adata.obs["label"])
    assert list(me.columns) == ["cell_type", "microenvironment"]


def test_empty_neighborhood_result_is_empty_not_an_error():
    """Scoring nothing is a real answer, not a KeyError."""
    import pandas as pd
    from species_cpdb.neighborhood import NeighborhoodResult, HIT_COLUMNS, empty_hits

    res = NeighborhoodResult(hits_long=pd.DataFrame([]))
    hits = res.cross_species_hits()
    assert hits.empty and list(hits.columns) == HIT_COLUMNS

    # the same table flows into the plotting path without blowing up on a column
    from species_cpdb.plotting import _long_table, dotplot

    assert _long_table(res, 0.05, True).empty
    with pytest.raises(ValueError, match="No interactions to plot"):
        dotplot(res)
    assert empty_hits().dtypes["pvalue"] == float


def test_neighborhood_min_edges_filters_to_empty(tmp_path):
    """An end-to-end run where min_edges excludes everything returns empty hits."""
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.neighborhood import neighborhood_ligrec, HIT_COLUMNS
    import pandas as pd

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"), species=["human", "rat"])
    units = make_synthetic(seed=0, grid=14)
    meta = pd.read_csv(os.path.join(str(tmp_path / "xdb"), "interaction_meta.csv"))

    res = neighborhood_ligrec(units, meta, radius=1.5, iterations=20, min_edges=10**9)
    assert res.hits_long.empty and list(res.hits_long.columns) == HIT_COLUMNS
    assert res.cross_species_hits().empty


def test_unjoinable_confidence_is_nan_not_one():
    """A failed confidence join must not look like maximum confidence."""
    import warnings
    import numpy as np
    import pandas as pd
    from species_cpdb.run import CpdbResult

    pvalues = pd.DataFrame({
        "interacting_pair": ["a", "b"],
        "partner_a": ["simple:rno_P01137", "simple:hsa_P01137"],
        "partner_b": ["simple:hsa_P37173", "simple:hsa_P37173"],
        "human_fib|rat_fib": [0.01, 0.02],
    })
    # a sidecar from a different build: none of the partner ids match
    meta = pd.DataFrame({"partner_a_id": ["xxx"], "partner_b_id": ["yyy"],
                         "confidence": [0.9], "interactors": ["x->y"]})
    res = CpdbResult(means=pvalues, pvalues=pvalues, significant_means=None,
                     deconvoluted=None, meta=meta, raw={})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pv = res.annotate()
    assert any("no confidence for" in str(w.message) for w in caught)
    # cross-species row: unknown, not 1.0.  within-human row: native, so 1.0
    assert np.isnan(pv.loc[0, "confidence"])
    assert pv.loc[1, "confidence"] == 1.0


def test_alignment_matches_reference_implementation():
    """The vectorised DP gives exactly the cell-by-cell recurrence's answer."""
    import random
    import numpy as np
    from species_cpdb.interface import _needleman_wunsch

    def reference(a, b, match=1, mismatch=-1, gap=-2):
        n, m = len(a), len(b)
        s = np.zeros((n + 1, m + 1))
        s[:, 0] = np.arange(n + 1) * gap
        s[0, :] = np.arange(m + 1) * gap
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                s[i, j] = max(s[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch),
                              s[i - 1, j] + gap, s[i, j - 1] + gap)
        return s[n, m]

    rng = random.Random(0)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(25):
        a = "".join(rng.choice(aa) for _ in range(rng.randint(1, 40)))
        b = list(a)                                   # ortholog-like: a few substitutions
        for _ in range(rng.randint(0, 5)):
            b[rng.randrange(len(b))] = rng.choice(aa)
        b = "".join(b)
        ali_a, ali_b = _needleman_wunsch(a, b)
        assert len(ali_a) == len(ali_b)
        assert ali_a.replace("-", "") == a and ali_b.replace("-", "") == b
        scored = sum(1 if x == y else -1 for x, y in zip(ali_a, ali_b) if "-" not in (x, y))
        gaps = sum(1 for x, y in zip(ali_a, ali_b) if "-" in (x, y))
        assert scored + gaps * -2 == reference(a, b)


def test_pseudocells_are_sparse():
    """The deconvolved matrix stays sparse: each row is one species' genes only."""
    import scipy.sparse as sp_sparse
    from species_cpdb.synthetic import make_synthetic_visium_v1
    from species_cpdb.preprocess import deconvolve_to_pseudocells

    spot, ab, sig, cts = make_synthetic_visium_v1(seed=0, grid=12)
    units = deconvolve_to_pseudocells(spot, ab, sig, cts, min_abundance=0.1)
    assert sp_sparse.issparse(units.X)
    # a unit never carries the other species' genes, so well under half is filled
    assert units.X.nnz < 0.5 * units.n_obs * units.n_vars
    assert units.n_obs > 0 and (units.X.sum() > 0)


def test_biomart_error_body_is_reported(monkeypatch):
    """BioMart answers its own errors with HTTP 200; say so, don't fail in pandas."""
    import requests
    from species_cpdb import orthology

    class FakeResp:
        text = "Query ERROR: caught BioMart::Exception::Usage: Filter not found\n"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResp())
    with pytest.raises(RuntimeError, match="BioMart rejected the query"):
        orthology.fetch_ensembl_orthologs(species=["pig"], genes=["ENSG00000105329"])


def test_merge_species_counts_without_human():
    """Merging is a two-species operation, not a human-and-other one."""
    import numpy as np
    import anndata as ad
    from species_cpdb.orthology import merge_species_counts

    m = ad.AnnData(X=np.ones((3, 2)))
    m.var_names = ["Ccl2", "Ccr2"]
    m.obs["label"] = ["mouse_mac"] * 3
    r = ad.AnnData(X=np.ones((2, 2)))
    r.var_names = ["Ccl2", "Ccr2"]
    r.obs["label"] = ["rat_fib"] * 2

    merged = merge_species_counts(m, r, species=("mouse", "rat"))
    assert set(merged.var_names) == {"mmu:Ccl2", "mmu:Ccr2", "rno:Ccl2", "rno:Ccr2"}
    assert merged.n_obs == 5
    with pytest.raises(ValueError, match="two different species"):
        merge_species_counts(m, r, species=("rat", "rat"))


def test_real_ensembl_orthologs_bundled():
    """The bundled real Ensembl ortholog table covers many species and genes."""
    from species_cpdb.database import load_orthologs

    allo = load_orthologs(source="ensembl")
    assert len(allo) > 5000                        # whole-interactome, many species
    assert {"pig", "mouse", "rhesus", "zebrafish"} <= set(allo["species"])
    pig = load_orthologs(source="ensembl", species=["pig"])
    assert (pig["species"] == "pig").all() and "TGFB1" in set(pig["human_symbol"])


@pytest.mark.skipif(
    not os.path.exists(os.path.join(CPDB_DIR, "interaction_input.csv")),
    reason="reference CellPhoneDB db not present",
)
def test_within_species_mode(tmp_path):
    """Single-species analysis (standard CellPhoneDB scope) + structural-filter-ready hits."""
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.run import analyze_spatial

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"), species=["human"])
    assert db["cross_species_interactions"] == 0 and db["interactions"] > 100   # full human interactome

    adata = make_synthetic(seed=0, grid=22)
    human = adata[adata.obs["species"] == "human"].copy()            # single-species units
    res = analyze_spatial(human, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
                          engine="neighborhood", radius=1.5, iterations=80, seed=1)
    within = res.cross_species_hits(pvalue=0.05, cross_only=False)   # within-species hits
    assert len(within) > 0 and (within["direction"] == "within-human").all()


def test_namespace_roundtrip():
    from species_cpdb import add_prefix, strip_prefix, species_of

    assert add_prefix("TGFB1", "human") == "hsa:TGFB1"
    assert strip_prefix("rno:Tgfb1") == "Tgfb1"
    assert species_of("hsa:VEGFA") == "human"
    assert species_of("rno:Vegfa") == "rat"


def _as_bin2cell(adata, microns_per_pixel=2.0):
    """Re-shape a synthetic section into exactly what ``b2c.bin_to_cell`` returns:
    bare gene symbols, summed counts (sparse CSR), obs_names = label ids as strings,
    obs bin_count/object_id/array_row/array_col/labels_joint_source, obsm['spatial']
    in full-res pixels and microns_per_pixel in uns['spatial'][lib]['scalefactors']."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from species_cpdb._namespace import species_of, strip_prefix

    counts = adata.layers["counts"]
    symbols = sorted({strip_prefix(v) for v in adata.var_names})
    pos = {s: i for i, s in enumerate(symbols)}
    X = np.zeros((adata.n_obs, len(symbols)))
    cell_sp = adata.obs["species"].astype(str).values
    for j, v in enumerate(adata.var_names):
        own = cell_sp == species_of(v)
        X[own, pos[strip_prefix(v)]] += counts[own, j]
    n = adata.n_obs
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({
        "object_id": np.arange(1, n + 1),
        "bin_count": rng.integers(5, 40, n),
        "array_row": adata.obsm["spatial"][:, 1] * 5.0,
        "array_col": adata.obsm["spatial"][:, 0] * 5.0,
        "labels_joint_source": np.where(np.arange(n) % 10 == 0, "secondary", "primary"),
        "species": cell_sp,
        "cell_type": adata.obs["cell_type"].astype(str).values,
        "region": adata.obs["region"].astype(str).values,
    }, index=[str(i) for i in range(1, n + 1)])
    cdata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=symbols))
    # synthetic grid step = 10 um -> pixels
    cdata.obsm["spatial"] = adata.obsm["spatial"] * 10.0 / microns_per_pixel
    cdata.uns["spatial"] = {"lib": {"scalefactors": {
        "microns_per_pixel": microns_per_pixel, "spot_diameter_fullres": 7.0}}}
    return cdata


def test_from_bin2cell_format():
    """bin2cell cell-level output -> units: um coords, prefixed genes, filters."""
    import numpy as np
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.preprocess import from_bin2cell

    cdata = _as_bin2cell(make_synthetic(seed=0, grid=12))
    units = from_bin2cell(cdata, celltype_key="cell_type", species="species", carry_obs=["region"])
    assert units.uns["spatial_units"] == "um"
    # pixels * microns_per_pixel: neighbouring grid cells are 10 um apart
    d = np.linalg.norm(units.obsm["spatial"][1] - units.obsm["spatial"][0])
    assert np.isclose(d, 10.0)
    assert all(":" in v for v in units.var_names)
    rat = units.obs["species"] == "rat"
    hsa = [i for i, v in enumerate(units.var_names) if v.startswith("hsa:")]
    assert units.X[np.where(rat)[0]][:, hsa].nnz == 0          # rat cells: no human genes
    tot = np.asarray(units.X.sum(1)).ravel()
    assert np.allclose(tot[tot > 0], 1e4)                       # total-count normalised
    assert set(units.obs["label"]) >= {"rat_fibroblast", "human_cardiomyocyte"}
    assert "region" in units.obs

    only_primary = from_bin2cell(cdata, celltype_key="cell_type", species="species",
                                 labels_source=["primary"], min_bins=10)
    assert only_primary.n_obs < units.n_obs
    one_sp = from_bin2cell(cdata, celltype_key="cell_type", species="human",
                           keep_genes={"hsa:TGFB1", "hsa:TGFBR2"})
    assert list(one_sp.var_names) == ["hsa:TGFB1", "hsa:TGFBR2"]


def test_bin2cell_end_to_end(tmp_path):
    """bin2cell cells through the neighborhood engine recover the planted signal."""
    from species_cpdb.database import build_cross_species_db
    from species_cpdb.synthetic import make_synthetic
    from species_cpdb.preprocess import prepare_units
    from species_cpdb.run import analyze_spatial

    db = build_cross_species_db(CPDB_DIR, str(tmp_path / "xdb"))
    cdata = _as_bin2cell(make_synthetic(seed=0, grid=22))
    units = prepare_units("visium_hd", cdata=cdata, celltype_key="cell_type", species="species")
    res = analyze_spatial(units, db_zip=db["db_zip"], out_dir=str(tmp_path / "run"),
                          engine="neighborhood", radius=15.0, iterations=100, seed=1)
    hits = res.cross_species_hits(pvalue=0.05)
    assert hits["interacting_pair"].str.contains("Tgfb").any()


def _seed_sequence_cache(cache_dir):
    import json, os
    os.makedirs(cache_dir, exist_ok=True)
    recs = {
        "ssc:TGFB1": {"accession": "P07200", "sequence": "SSSSMAAA", "signal_end": 4, "reviewed": True, "gene": "TGFB1"},
        "hsa:TGFBR1": {"accession": "P36897", "sequence": "MBBB", "signal_end": 0, "reviewed": True, "gene": "TGFBR1"},
        "hsa:TGFBR2": {"accession": "P37173", "sequence": "MCCC", "signal_end": 0, "reviewed": True, "gene": "TGFBR2"},
    }
    with open(os.path.join(cache_dir, "uniprot_sequences.json"), "w") as fh:
        json.dump(recs, fh)


def test_fetch_sequences_uses_cache(tmp_path, monkeypatch):
    """Cached genes never hit the network; signal peptide stripped; misses warned."""
    import pytest as _pt
    from species_cpdb import sequences

    _seed_sequence_cache(str(tmp_path))
    monkeypatch.setattr(sequences, "lookup_uniprot", lambda *a, **k: None)  # offline
    with _pt.warns(UserWarning, match="no UniProt sequence"):
        seqs = sequences.fetch_sequences(["ssc:TGFB1", "hsa:TGFBR2", "rno:Nope"], cache_dir=str(tmp_path))
    assert seqs == {"ssc:TGFB1": "MAAA", "hsa:TGFBR2": "MCCC"}
    full = sequences.fetch_sequences(["ssc:TGFB1"], cache_dir=str(tmp_path), strip_signal_peptide=False)
    assert full["ssc:TGFB1"] == "SSSSMAAA"
    prov = sequences.sequence_provenance(["ssc:TGFB1"], cache_dir=str(tmp_path))
    assert prov.loc[0, "accession"] == "P07200"


def test_run_structural_filter_autofetch(tmp_path):
    """No sequences= -> fetched (here from cache); complex names resolved via interactors."""
    import pandas as pd
    from species_cpdb.structure import run_structural_filter, MockFoldingBackend

    _seed_sequence_cache(str(tmp_path / "cache"))
    hits = pd.DataFrame({  # celltype-engine style: receptor named as a complex
        "interacting_pair": ["ssc:TGFB1_hsa:TGFbeta_receptor1"],
        "interactors": ["ssc:TGFB1->hsa:TGFBR1+hsa:TGFBR2"],
        "cross_species": [True],
    })
    backend = MockFoldingBackend(default={"iptm": 0.8})
    filtered, scores = run_structural_filter(
        hits, out_dir=str(tmp_path / "sf"), backend=backend, sequence_cache_dir=str(tmp_path / "cache"),
        run_prodigy=False, min_pdockq=None, max_interface_pae=None)
    assert len(scores) == 1 and len(filtered) == 1


def test_gpu_check_refuses_without_gpu(tmp_path, monkeypatch):
    """device='gpu' fails fast (before fetching/folding) when no GPU is visible."""
    import pandas as pd
    import pytest as _pt
    from species_cpdb import structure

    calls = []

    class Recording(structure.FoldingBackend):  # real (non-mock) device semantics
        def fold(self, name, chains, out_dir, device="gpu"):
            calls.append(device)
            return structure.FoldResult(interacting_pair=name, iptm=0.9)

    hits = pd.DataFrame({"interacting_pair": ["ssc:IL6_hsa:IL6R"], "cross_species": [True]})
    seqs = {"ssc:IL6": "MA", "hsa:IL6R": "MB"}
    kw = dict(out_dir=str(tmp_path), backend=Recording(), run_prodigy=False,
              min_pdockq=None, max_interface_pae=None)

    monkeypatch.setattr(structure, "gpu_available", lambda: False)
    with _pt.raises(RuntimeError, match="no NVIDIA GPU"):
        structure.run_structural_filter(hits, seqs, **kw)            # default device='gpu'
    assert calls == []                                               # nothing folded
    with _pt.raises(ValueError):
        structure.run_structural_filter(hits, seqs, device="auto", **kw)
    structure.run_structural_filter(hits, seqs, device="cpu", **kw)  # explicit CPU opt-in
    monkeypatch.setattr(structure, "gpu_available", lambda: True)
    structure.run_structural_filter(hits, seqs, **kw)
    assert calls == ["cpu", "gpu"]


def test_gpu_available_respects_hidden_devices(monkeypatch):
    from species_cpdb import structure

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert structure.gpu_available() is False


_FAKE_COLABFOLD = '''#!{python}
import json, os, sys, time
fasta, out = sys.argv[-2], sys.argv[-1]
if os.environ.get("FAKE_FAIL"):
    print("ERROR: MSA server rate limit", file=sys.stderr)
    sys.exit(3)
os.makedirs(out, exist_ok=True)
json.dump(sys.argv[1:], open(os.path.join(out, "argv.json"), "w"))
print("Query 1/1: test (length 4)", flush=True)
for p in (0, 50, 100):
    sys.stderr.write(f"\\rCOMPLETE: {{p}}%")
    sys.stderr.flush()
print("\\nalphafold2_multimer_v3_model_1 recycle=3 pLDDT=88 pTM=0.8 ipTM=0.77", flush=True)
scores = {{"iptm": 0.77, "ptm": 0.8, "pae": [[1, 9, 9], [9, 1, 9], [9, 9, 1]]}}
if not os.environ.get("FAKE_OLD_COLABFOLD"):   # ColabFold >= 1.6 writes these
    scores.update(ipsae={{"A-B": 0.69, "B-A": 0.61}}, pdockq={{"A-B": 0.41}},
                  pdockq2={{"A-B": 0.55, "B-A": 0.52}})
json.dump(scores, open(os.path.join(out, "x_scores_rank_001_model_1.json"), "w"))
open(os.path.join(out, "x_unrelaxed_rank_001_model_1.pdb"), "w").write("END\\n")
'''


def _fake_colabfold(tmp_path):
    import sys

    exe = tmp_path / "bin" / "colabfold_batch"
    exe.parent.mkdir()
    exe.write_text(_FAKE_COLABFOLD.format(python=sys.executable))
    exe.chmod(0o755)
    return str(exe)


def test_colabfold_streams_progress(tmp_path, capsys):
    """ColabFold's log reaches the notebook/terminal live, plus per-fold progress lines."""
    import pandas as pd
    from species_cpdb import structure

    backend = structure.ColabFoldBackend(executable=_fake_colabfold(tmp_path))
    hits = pd.DataFrame({"interacting_pair": ["ssc:IL6_hsa:IL6R"], "cross_species": [True]})
    _, scores = structure.run_structural_filter(
        hits, {"ssc:IL6": "MA", "hsa:IL6R": "MBC"}, out_dir=str(tmp_path / "s"),
        backend=backend, device="cpu", run_prodigy=False,
        min_pdockq=None, max_interface_pae=None)
    out = capsys.readouterr().out
    assert "[1/1] folding ssc:IL6_hsa:IL6R -- 2 chains, 5 aa" in out
    assert "COMPLETE: 100%" in out and "ipTM=0.77" in out       # ColabFold's own log
    assert "[1/1] done in" in out and "folded 1/1" in out
    assert scores.iptm.iloc[0] == 0.77
    assert scores.ipsae.iloc[0] == 0.69 and scores.pdockq.iloc[0] == 0.41  # read, not recomputed
    assert scores.pdockq2.iloc[0] == 0.55 and "ipSAE=0.69" in out
    logs = list((tmp_path / "s").rglob("colabfold_output.log"))
    assert logs and "Query 1/1" in logs[0].read_text()
    import json
    argv = json.loads(next((tmp_path / "s").rglob("argv.json")).read_text())
    assert argv[argv.index("--num-recycle") + 1] == "3"           # not ColabFold's 20

    # quiet mode: no echo, but the log file is still written
    backend.verbose = False
    structure.run_structural_filter(
        hits, {"ssc:IL6": "MA", "hsa:IL6R": "MBC"}, out_dir=str(tmp_path / "q"),
        backend=backend, device="cpu", run_prodigy=False, progress=False,
        min_pdockq=None, max_interface_pae=None)
    assert capsys.readouterr().out == ""
    assert list((tmp_path / "q").rglob("colabfold_output.log"))


def test_colabfold_failure_shows_tail(tmp_path, monkeypatch):
    import pytest as _pt
    from species_cpdb import structure

    monkeypatch.setenv("FAKE_FAIL", "1")
    backend = structure.ColabFoldBackend(executable=_fake_colabfold(tmp_path), verbose=False)
    with _pt.raises(RuntimeError, match="(?s)exited with code 3.*MSA server rate limit"):
        backend.fold("a_b", [("a", "MA"), ("b", "MB")], str(tmp_path / "f"), device="cpu")


def test_ipsae_ignores_floppy_tail():
    """ipSAE stays high when a disordered tail inflates the mean interface PAE."""
    import numpy as np
    from species_cpdb import structure

    la, lb, tail = 40, 40, 60                   # receptor = 40 bound + 60 floppy residues
    n = la + lb + tail
    pae = np.full((n, n), 0.5)                  # confident, tightly packed interface
    pae[:, la + lb:] = pae[la + lb:, :] = 28.0  # tail placed with no confidence
    tight = structure._ipsae_from_matrix(pae[:la + lb, :la + lb], [la, lb])
    floppy = structure._ipsae_from_matrix(pae, [la, lb + tail])
    assert tight["A-B"] > 0.9 and abs(floppy["A-B"] - tight["A-B"]) < 1e-9
    assert structure._interface_pae_from_matrix(pae, [la, lb + tail]) > 15  # PAE would reject it

    # no confident cross-chain pairs at all -> 0
    assert structure._ipsae_from_matrix(np.full((n, n), 28.0), [la, lb + tail])["A-B"] == 0.0


def test_interface_max_uses_ligand_receptor_pairs_only():
    from species_cpdb import structure

    # chains: A = ligand, B/C = receptor subunits; B-C contact must not count
    pairs = {"A-B": 0.3, "B-A": 0.5, "A-C": 0.2, "C-A": 0.1, "B-C": 0.95, "C-B": 0.9}
    assert structure._interface_max(pairs, n_ligand=1, n_chains=3) == 0.5
    assert structure._interface_max({}, 1, 2) is None


def test_colabfold_ipsae_fallback_and_filter(tmp_path, monkeypatch):
    """Older ColabFold (no ipsae in JSON): computed from PAE; min_ipsae filters on it."""
    import pandas as pd
    from species_cpdb import structure

    monkeypatch.setenv("FAKE_OLD_COLABFOLD", "1")
    backend = structure.ColabFoldBackend(executable=_fake_colabfold(tmp_path), verbose=False)
    r = backend.fold("a_b", [("a", "MA"), ("b", "M")], str(tmp_path / "f"), device="cpu")
    assert set(r.chain_pairs) == {"ipsae"} and r.pdockq is None
    assert r.ipsae == structure._ipsae_from_matrix([[1, 9, 9], [9, 1, 9], [9, 9, 1]], [2, 1])["A-B"]

    hits = pd.DataFrame({"interacting_pair": ["x_y", "u_v"]})
    scores = pd.DataFrame({"interacting_pair": ["x_y", "u_v"], "ipsae": [0.7, 0.2]})
    kept = structure.filter_hits_structurally(hits, scores, min_ipsae=0.5)
    assert kept.interacting_pair.tolist() == ["x_y"]
    assert len(structure.filter_hits_structurally(hits, scores)) == 2   # no default cutoff
