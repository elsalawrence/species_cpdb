"""Human -> species orthology via Ensembl BioMart (the production ortholog source).

The bundled seed (see :func:`species_cpdb.database.load_orthologs`) is only an
illustrative offline table for the demo. For real analyses, fetch the full map
with :func:`fetch_ensembl_orthologs`, which returns the **long format** the
database builder consumes:

    species, human_symbol, target_symbol, orthology_type, pct_identity

``pct_identity`` is the % identity of the *target* protein to its human ortholog
(``<stem>_homolog_perc_id``), read as "how likely is the native partner to still
recognise the foreign one". Any species in :mod:`species_cpdb.species` is
supported (mouse, rat, pig, rhesus, cynomolgus, marmoset, rabbit, dog, ...).

Requires network access and ``requests`` (``pip install .[orthology]``).
"""
from __future__ import annotations

import io

import pandas as pd

from .species import SPECIES, ensembl_homolog

# Ensembl BioMart martservice endpoint (accepts an XML query).
_BIOMART_URL = "https://www.ensembl.org/biomart/martservice"

_QUERY_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE Query>
<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" count="" datasetConfigVersion="0.6">
  <Dataset name="hsapiens_gene_ensembl" interface="default">{filter}
    <Attribute name="external_gene_name"/>
    <Attribute name="{stem}_homolog_associated_gene_name"/>
    <Attribute name="{stem}_homolog_orthology_type"/>
    <Attribute name="{stem}_homolog_perc_id"/>
  </Dataset>
</Query>"""


def cpdb_interactome_genes(cpdb_dir: str) -> list[str]:
    """Ensembl gene ids of the CellPhoneDB interactome (to scope the ortholog fetch)."""
    import os

    gene = pd.read_csv(os.path.join(cpdb_dir, "gene_input.csv"))
    return sorted(set(gene["ensembl"].dropna().astype(str)))


def fetch_ensembl_orthologs(
    species: list[str] | str = ("mouse", "rat", "pig", "rhesus"),
    genes: list[str] | None = None,
    cache_path: str | None = None,
    batch_size: int = 500,
    timeout: int = 300,
) -> pd.DataFrame:
    """Fetch a **long-format** human->species ortholog table from Ensembl BioMart.

    Parameters
    ----------
    species
        Species name(s) from :mod:`species_cpdb.species` (not ``"human"``).
    genes
        Optional Ensembl gene ids to restrict to (e.g. from
        :func:`cpdb_interactome_genes` -- keeps the fetch to the ~1.8k genes the
        interactome uses). If None, fetches the whole genome (large, slow).
    cache_path
        If given, write the result to this CSV (and reuse it if it exists).

    Returns
    -------
    DataFrame: ``species, human_symbol, target_symbol, orthology_type, pct_identity, source``.
    """
    import os

    if cache_path and os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    if isinstance(species, str):
        species = [species]

    try:
        import requests
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "fetch_ensembl_orthologs needs `requests`; install with "
            "`pip install .[orthology]`, or use the bundled seed."
        ) from e

    batches = [None] if genes is None else [genes[i:i + batch_size] for i in range(0, len(genes), batch_size)]
    frames = []
    for sp in species:
        if sp not in SPECIES or sp == "human":
            raise ValueError(f"cannot fetch orthologs for {sp!r}")
        stem = ensembl_homolog(sp)
        for batch in batches:
            filt = "" if batch is None else f'\n    <Filter name="ensembl_gene_id" value="{",".join(batch)}"/>'
            query = _QUERY_TEMPLATE.format(stem=stem, filter=filt)
            resp = requests.post(_BIOMART_URL, data={"query": query}, timeout=timeout)
            resp.raise_for_status()
            # BioMart reports its own errors with HTTP 200 and an error body, so
            # raise_for_status() passes and the message would otherwise surface
            # as an unrelated pandas "Length mismatch" on the columns assignment.
            head = resp.text[:400].strip()
            if head.startswith("Query ERROR") or "Exception" in head.split("\n", 1)[0]:
                raise RuntimeError(
                    f"Ensembl BioMart rejected the query for {sp!r} "
                    f"(homolog stem {stem!r}): {head.splitlines()[0]}")
            raw = pd.read_csv(io.StringIO(resp.text), sep="\t")
            if raw.shape[1] != 4:
                raise RuntimeError(
                    f"expected 4 columns from BioMart for {sp!r}, got {raw.shape[1]} "
                    f"({list(raw.columns)[:4]}). Check the ensembl_homolog stem "
                    f"{stem!r} is still valid in the current Ensembl release.")
            raw.columns = ["human_symbol", "target_symbol", "orthology_type", "pct_identity"]
            raw = raw.dropna(subset=["human_symbol", "target_symbol"])
            raw = raw[raw["target_symbol"].astype(str) != ""].copy()
            raw.insert(0, "species", sp)
            frames.append(raw)

    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    df["pct_identity"] = df["pct_identity"].round(1)
    df["source"] = "ensembl_biomart"
    if cache_path:
        df.to_csv(cache_path, index=False)
    return df


def merge_species_counts(first_adata, second_adata, species=("human", "rat")):
    """Merge two single-species AnnData objects into one two-species object.

    Prefixes each object's genes with its species code and takes the outer union
    of features (a cell of one species has 0 for every gene of the other). Both
    inputs must already share a normalised (unscaled) representation in ``.X``
    and carry a common ``.obs`` schema (at least the label column you intend to
    pass to :func:`species_cpdb.run.run_analysis`).

    Use this for real data where each species' reads were quantified against its
    own reference. ``species`` is the pair, in the order the objects are given,
    and needs no human: ``species=("mouse", "rat")`` is fine.

    ``var_names`` must already be gene **symbols** matching the database (the
    same symbols the ortholog table uses). Convert Ensembl ids first -- this
    function prefixes whatever it is given, and ids would silently match nothing.
    """
    import anndata as ad
    from ._namespace import add_prefix

    sp_a, sp_b = species
    if sp_a == sp_b:
        raise ValueError(f"both objects are {sp_a!r}; merging needs two different species.")
    a = first_adata.copy()
    b = second_adata.copy()
    a.var_names = [add_prefix(str(g), sp_a) for g in a.var_names]
    b.var_names = [add_prefix(str(g), sp_b) for g in b.var_names]
    merged = ad.concat([a, b], join="outer", axis=0, fill_value=0.0)
    merged.obs = pd.concat([a.obs, b.obs], axis=0)
    return merged
