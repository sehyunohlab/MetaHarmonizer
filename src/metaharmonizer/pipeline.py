"""End-to-end harmonization: SchemaMapper → OntologyMapper in one call.

:func:`harmonize` takes a clinical table and a *schema table* (a data
dictionary). The schema table is the single source of what the output should
look like:

- its fields are the SchemaMapper target schema, and
- each field's ``DynamicEnum`` roots and ``AllowedValues`` labels are that
  field's OntologyMapper corpora (see :mod:`metaharmonizer.schema_vocab`).

:func:`harmonize` runs :class:`SchemaMapEngine` over every column, picks the
columns whose top-1 curated field has a vocabulary, and runs
:class:`OntoMapEngine` over those columns' distinct values against that
field's corpora. A field with no vocabulary in the schema table is never sent
to OntologyMapper; its values are passed through as-is.

Columns whose fields share a corpus are pooled into a **single**
OntoMapEngine run, so each corpus/model set is loaded once rather than once
per column.

Two table shapes that defeat per-cell mapping are handled at this layer
(OntoMapEngine itself stays a pure string→concept function): **one-hot
indicator columns** (``DIAGNOSIS_CANCER_LOC_LIVER`` = Yes/No — the concept
is in the header, so the header is mapped and emitted for positively flagged
rows; see ``map_indicator_headers``), and **survey non-answers**
(``QUESTION_LEFT_BLANK``, ``DON'T_KNOW``… — abstained from instead of
force-mapped; see ``drop_non_answer_values``).

The pipeline deliberately does **not** rewrite the input table. OntoMapEngine
always returns a best guess (it never abstains), so blindly substituting its
top-1 would silently replace values with confidently-wrong terms. Instead,
:attr:`HarmonizeResult.combined` gives one reviewable row per
``(source column, distinct value)`` with both the schema and ontology scores.

Example::

    from metaharmonizer import harmonize

    res = harmonize("sampleMetadata.csv", "cMD_data_dictionary.csv")
    res.schema_map        # SchemaMapEngine output (one row per column)
    res.ontology_maps     # {(category, source): OntoMapEngine output}
    res.combined          # long table: column × value × ontology match
    res.harmonized        # long table: sample × curated field (merged)
    res.wide()            # one row per sample: <field> + <field>_ontology_term_id,
                          # unmapped fields passed through; provenance=True adds
                          # <field>_source_column / _schema_score / _map_score …

To start from a bundled SchemaMapper preset instead of your own data
dictionary, draft a schema table, review its ``DynamicEnum`` and
``AllowedValues`` columns, and pass it in::

    from metaharmonizer.schema_vocab import write_schema_table_draft

    write_schema_table_draft("cbio", "cbio_schema.csv")   # then edit it
    res = harmonize("clinical.tsv", "cbio_schema.csv")
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

CategorySpec = Tuple[str, str]  # (corpus_category, ontology_source)
# A field may be served by several corpora (e.g. roots in two ontologies, or
# an ontology plus a local list); each value then keeps its best-scoring match.
FieldSpec = Union[CategorySpec, Sequence[CategorySpec]]

# Positional index of the input row in every per-row output. Named so it
# cannot collide with an input column carried through ``id_columns``.
ROW_ID = "metaharmonizer_row_id"

# Columns of HarmonizeResult.harmonized besides ROW_ID and id_columns.
_HARMONIZED_COLS = ["curated_field", "corpus_category", "ontology_source",
                    "value", "term_id", "original_value", "source_columns",
                    "min_score", "dropped", "conflict"]

_EMPTY_STRINGS = {"", "nan", "none"}

# One-hot indicator columns: the column *name* carries the concept and the
# cells only flag it (DIAGNOSIS_CANCER_LOC_LIVER = Yes/No). Detected when a
# routed column's whole value domain is flags, noise and non-answers.
_POSITIVE_FLAGS = {"yes", "y", "true", "t", "1", "1.0", "checked"}
_NEGATIVE_FLAGS = {"no", "n", "false", "f", "0", "0.0", "unchecked"}

#: Survey non-answers: values that answer the *question process*, not the
#: question. They are never sent to OntologyMapper (which never abstains and
#: would force-map them onto an arbitrary concept), on top of the engine's
#: ``NOISE_VALUES``. Compared after :func:`_norm_answer` normalization.
NON_ANSWER_VALUES = {
    "question left blank", "dont know", "do not know", "no answer",
    "not answered", "not asked", "prefer not to answer", "prefer not answer",
    "declined to answer", "declined", "refused", "refused to answer",
    "unsure", "abstraction pending", "left blank", "skipped", "skipped question",
    "participant did not submit survey", "did not submit survey",
    "survey not submitted", "not found in record", "no record found",
}

_SEP_RE = re.compile(r"[\s_\-./]+")


def _norm_answer(value: str) -> str:
    """Lower-cased, apostrophes dropped, separators collapsed to one space
    (``DON'T_KNOW`` → ``dont know``), for :data:`NON_ANSWER_VALUES` lookups."""
    return _SEP_RE.sub(" ", str(value).replace("'", "").replace("’", "")).strip().lower()


def _header_query(column: str) -> str:
    """The OntologyMapper query derived from an indicator column's name:
    separators become spaces (``METS_SITES_AT_METS_DX_LIVER`` →
    ``METS SITES AT METS DX LIVER``)."""
    return _SEP_RE.sub(" ", str(column)).strip()


def _indicator_queries(columns: Sequence[str]) -> Dict[str, str]:
    """OntologyMapper queries for the indicator columns of one curated field.

    One-hot families share a prefix that names the question, not the answer
    (``DIAGNOSIS_CANCER_LOC_BRAIN`` / ``_LIVER`` / ``_SKIN``), and mapping
    the full header drags the match toward the prefix. For each column, the
    longest token prefix it shares with a sibling is stripped when that
    leaves a payload (shared prefix ≥ 2 tokens, remainder non-empty), so the
    family maps as ``BRAIN`` / ``LIVER`` / ``SKIN``; a lone column (or one
    sharing no real prefix) keeps its whole header.
    """
    tokens = {c: _header_query(c).split() for c in columns}
    out = {}
    for col, toks in tokens.items():
        shared = 0
        for other, otoks in tokens.items():
            if other == col:
                continue
            k = 0
            while (k < min(len(toks), len(otoks))
                   and toks[k].lower() == otoks[k].lower()):
                k += 1
            shared = max(shared, k)
        if 2 <= shared < len(toks):
            out[col] = " ".join(toks[shared:])
        else:
            out[col] = " ".join(toks)
    return out


def _flag_values(series: pd.Series, noise: Iterable[str]) -> Optional[List[str]]:
    """The raw positive-flag values of a one-hot indicator column, or ``None``.

    A column qualifies when every distinct non-empty value is a yes/no-style
    flag, a noise value or a non-answer, with at least one flag present. The
    returned list holds the positive flags as they appear in the data (so
    they can be looked up per row later); it is empty for a column whose
    flags are all negative.
    """
    noise = {str(n).lower() for n in noise}
    vals = series.dropna().astype(str).str.strip()
    vals = vals[~vals.str.lower().isin(_EMPTY_STRINGS)].unique()
    positives, seen_flag = [], False
    for v in vals:
        lowered = v.lower()
        if lowered in _POSITIVE_FLAGS:
            positives.append(v)
            seen_flag = True
        elif lowered in _NEGATIVE_FLAGS:
            seen_flag = True
        elif lowered in noise or _norm_answer(v) in NON_ANSWER_VALUES:
            continue
        else:
            return None
    return positives if seen_flag else None


def _split_indicator_columns(
    routing: pd.DataFrame,
    skipped: pd.DataFrame,
    data: pd.DataFrame,
    noise: Iterable[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    """Move one-hot indicator columns out of ``routing`` (and rescue them
    from a numeric-values skip: 0/1 flags) into their own routing table.

    Returns ``(routing, skipped, indicator_routing, positive_values)`` where
    ``positive_values`` maps each indicator column to its raw positive flags.
    """
    pos_map: Dict[str, List[str]] = {}

    def is_indicator(col: str) -> bool:
        if col in pos_map:
            return True
        if col not in data.columns:
            return False
        flags = _flag_values(data[col], noise)
        if flags is None:
            return False
        pos_map[col] = flags
        return True

    keep_r, keep_s, moved = [], [], []
    for _, r in routing.iterrows():
        (moved if is_indicator(r["source_column"]) else keep_r).append(r[_ROUTE_COLS])
    for _, r in skipped.iterrows():
        if (str(r.get("reason", "")).startswith("numeric")
                and is_indicator(r["source_column"])):
            moved.append(r[_ROUTE_COLS])
        else:
            keep_s.append(r)
    if moved:
        logger.info("[harmonize] %d one-hot indicator column(s): mapping headers, "
                    "flag cells select rows", len({r["source_column"] for r in moved}))
    return (pd.DataFrame(keep_r, columns=_ROUTE_COLS).reset_index(drop=True),
            pd.DataFrame(keep_s, columns=list(skipped.columns)).reset_index(drop=True),
            pd.DataFrame(moved, columns=_ROUTE_COLS).reset_index(drop=True),
            pos_map)


@dataclass
class HarmonizeResult:
    """Outputs of :func:`harmonize`.

    Attributes:
        schema_map: SchemaMapEngine output, one row per input column.
        routing: One row per column sent to OntologyMapper, with its curated
            field, SchemaMapper score, and ``(corpus_category, ontology_source)``.
        ontology_maps: OntoMapEngine output keyed by ``(category, source)``;
            each holds the pooled distinct values of every column routed there.
        combined: Long table, one row per ``(source_column, value)``, joining
            ``routing`` to the matching OntoMapEngine row.
        skipped: Columns whose top-1 was ontology-backed but were not sent to
            OntologyMapper, with the ``reason`` (low schema score, numeric
            values, identifier-like values, or no values left after cleaning).
        passthrough_routing: Columns whose SchemaMapper top-1 is a field with
            no vocabulary in the schema table, scoring at least
            ``min_schema_score``. :meth:`wide` copies their values as-is.
        indicator_routing: One-hot indicator columns (the header names the
            concept, cells only flag it), in the shape of ``routing``. Their
            *header* is ontology-mapped, and rows whose cell is a positive
            flag receive that concept; negative flags and non-answers map to
            nothing. Empty when ``map_indicator_headers=False``.
        errors: ``(category, source)`` → error message for any OntoMapEngine
            run that failed (the rest of the pipeline still completes).
        harmonized: Long table, one row per ``(input row, curated field)`` that
            received at least one ontology term. Several source columns routed
            to the same field are merged here (see :func:`harmonize`,
            ``multi_valued_fields``). Columns:

            - ``metaharmonizer_row_id`` (:data:`ROW_ID`): positional index of
              the input row, then any ``id_columns``
            - ``curated_field``, ``corpus_category``, ``ontology_source``
            - ``value`` / ``term_id``: ``;``-joined labels and CURIEs, paired by
              position. ``term_id`` is the corpus term's CURIE as the schema
              vocabulary gave it (``obo_id``, or ``static.enum`` for an
              allowed value), and empty for allowed-value labels without one
            - ``original_value`` / ``source_columns``: the kept source values
              and the columns they came from, paired by position
            - ``min_score``: lowest OntoMapEngine ``match1_score`` among kept
              values (OntoMapEngine never abstains, so treat low as suspect)
            - ``dropped``: ``col=value→label`` entries a single-valued field
              did not keep
            - ``conflict``: a dropped entry mapped to a term not kept
    """

    schema_map: pd.DataFrame
    routing: pd.DataFrame
    skipped: pd.DataFrame = field(default_factory=pd.DataFrame)
    ontology_maps: Dict[CategorySpec, pd.DataFrame] = field(default_factory=dict)
    combined: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: Dict[CategorySpec, str] = field(default_factory=dict)
    harmonized: pd.DataFrame = field(default_factory=pd.DataFrame)
    passthrough_routing: pd.DataFrame = field(default_factory=pd.DataFrame)
    indicator_routing: pd.DataFrame = field(default_factory=pd.DataFrame)
    samples: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    source_data: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    field_order: List[str] = field(default_factory=list, repr=False)
    multi_valued_fields: List[str] = field(default_factory=list, repr=False)

    def wide(self, include_term_ids: bool = True, passthrough: bool = True,
             provenance: bool = False) -> pd.DataFrame:
        """One row per input row, in the layout of a curated release.

        Columns: ``metaharmonizer_row_id``, any ``id_columns``, then per
        curated field, in ``schema_table`` field order:

        - ``<field>``: ``;``-joined labels for ontology-mapped fields; for a
          field without a vocabulary (``passthrough``), the source value as-is
          from the column SchemaMapper mapped there (see
          :attr:`passthrough_routing`).
        - ``<field>_ontology_term_id`` (``include_term_ids``, mapped fields
          that have any CURIE; ``AllowedValues`` labels have none).

        With ``provenance=True``, also:

        - ``<field>_source_column``: source column(s) the value came from
        - ``<field>_schema_score``: SchemaMapper score of that column (lowest
          when several)
        - mapped fields only: ``<field>_original_value`` (the source values,
          paired by position with the labels), ``<field>_map_score``
          (lowest OntoMapEngine ``match1_score``) and, if any row has one,
          ``<field>_dropped`` (values a single-valued field did not keep).

        Rows with nothing for a field hold NaN there.
        """
        out = self.samples.copy()
        rows = out[ROW_ID]
        blocks: Dict[str, Dict[str, pd.Series]] = {}

        h = self.harmonized
        if not h.empty:
            col_score = {}
            routed = [r for r in (self.routing, self.indicator_routing) if not r.empty]
            if routed:
                rt = pd.concat(routed, ignore_index=True)
                for r in rt.drop_duplicates(["curated_field", "source_column"]).itertuples():
                    col_score[(r.curated_field, r.source_column)] = r.schema_score
            for f in h["curated_field"].drop_duplicates():
                g = h[h["curated_field"] == f].set_index(ROW_ID)
                b = {f: rows.map(g["value"])}
                has_ids = g["term_id"].astype(str).str.replace(";", "", regex=False).str.strip().ne("").any()
                if include_term_ids and has_ids:
                    b[f"{f}_ontology_term_id"] = rows.map(g["term_id"])
                if provenance:
                    score = g["source_columns"].map(lambda s, f=f: min(
                        (col_score.get((f, c), float("nan")) for c in str(s).split(";")),
                        default=float("nan")))
                    b[f"{f}_source_column"] = rows.map(g["source_columns"])
                    b[f"{f}_original_value"] = rows.map(g["original_value"])
                    b[f"{f}_schema_score"] = rows.map(score)
                    b[f"{f}_map_score"] = rows.map(g["min_score"])
                    if g["dropped"].ne("").any():
                        b[f"{f}_dropped"] = rows.map(g["dropped"].where(g["dropped"].ne("")))
                blocks[f] = b

        pr = self.passthrough_routing
        if passthrough and not pr.empty and not self.source_data.empty:
            pr = pr.sort_values("schema_score", ascending=False, kind="stable")
            multi = set(self.multi_valued_fields)
            for f, grp in pr.groupby("curated_field", sort=False):
                if f in blocks or f in out.columns:
                    continue
                cols = [c for c in grp["source_column"] if c in self.source_data.columns]
                if not cols:
                    continue
                score = dict(zip(grp["source_column"], grp["schema_score"]))
                cand = pd.DataFrame({c: _clean_cells(self.source_data[c]) for c in cols})
                present = cand.notna()
                if f in multi:
                    value = cand.apply(lambda r: ";".join(r.dropna()), axis=1)
                    src = present.apply(lambda r: ";".join(r.index[r]), axis=1)
                    value, src = value.where(value != ""), src.where(src != "")
                else:
                    value = cand.bfill(axis=1).iloc[:, 0]
                    src = present.idxmax(axis=1).where(present.any(axis=1))
                b = {f: value.values}
                if provenance:
                    b[f"{f}_source_column"] = src.values
                    b[f"{f}_schema_score"] = src.map(lambda s: min(
                        (score[c] for c in str(s).split(";")), default=float("nan"))
                        if isinstance(s, str) else float("nan")).values
                blocks[f] = b

        order = [f for f in self.field_order if f in blocks]
        order += [f for f in blocks if f not in order]
        new = {name: col for f in order for name, col in blocks[f].items()}
        if not new:
            return out
        return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


# --- engine factories (module-level so tests can monkeypatch them) ---------

def _make_schema_engine(input_path: str, **kwargs):
    from metaharmonizer.models.schema_mapper import SchemaMapEngine
    return SchemaMapEngine(input_path, **kwargs)


def _make_onto_engine(category: str, query_ls: List[str], **kwargs):
    from metaharmonizer.engine.ontology_mapping_engine import OntoMapEngine
    return OntoMapEngine(category, query_ls, **kwargs)


def _noise_values() -> set:
    from metaharmonizer.models.schema_mapper.config import NOISE_VALUES
    return set(NOISE_VALUES)


# --- helpers ---------------------------------------------------------------

def _label_to_term_id(vc) -> Dict[str, str]:
    """Lower-cased label → CURIE, read verbatim from a schema corpus.

    The CURIE is the corpus's own ``obo_id`` (e.g. ``NCIT:C2965``), not a
    reconstruction from OntoMapEngine's normalized ``clean_code``. Labels
    shared by several codes keep the first. For a local corpus
    (allowed-value labels) only labels the schema gave a CURIE
    (``static.enum``) have one; the rest get an empty term ID.
    """
    if vc.local:
        return dict(vc.term_ids)
    df = vc.corpus_df
    out: Dict[str, str] = {}
    for lab, code in zip(df["label"].astype(str), df["obo_id"].astype(str)):
        out.setdefault(lab.strip().lower(), code.strip())
    return out


def _build_harmonized(
    data: pd.DataFrame,
    routing: pd.DataFrame,
    combined: pd.DataFrame,
    multi_valued_fields: Iterable[str],
) -> pd.DataFrame:
    """Merge every routed column into one entry per (input row, curated field).

    Single-valued fields keep, per row, the highest-``schema_score`` column
    that has a mapped value for that row (ties: input column order); other
    columns with a value are recorded in ``dropped``. Multi-valued fields
    keep every column's value, de-duplicated by term.

    A row's cell contributes only when ``(column, value)`` is in ``combined``,
    so noise and non-answer values (never mapped) contribute nothing — while
    an indicator column's positive flags (mapped to the header's concept by
    :func:`harmonize`) do.
    """
    cols_out = [ROW_ID] + _HARMONIZED_COLS
    if combined.empty:
        return pd.DataFrame(columns=cols_out)
    multi = set(multi_valued_fields)
    tid_col = "match1_term_id" if "match1_term_id" in combined.columns else None
    def _tid(r):
        t = r.get(tid_col) if tid_col else None
        return t if isinstance(t, str) else ""

    lookup = {
        (r["source_column"], r["value"]): (r.get("match1"), _tid(r), r.get("match1_score"),
                                           r.get("corpus_category"), r.get("ontology_source"))
        for _, r in combined.iterrows()
        if isinstance(r.get("match1"), str) and r.get("match1")
    }
    col_order = {c: i for i, c in enumerate(data.columns)}
    rows = []
    routing = routing.drop_duplicates(["curated_field", "source_column"])
    for fld, grp in routing.groupby("curated_field", sort=False):
        grp = grp.assign(_o=grp["source_column"].map(col_order)) \
                 .sort_values(["schema_score", "_o"], ascending=[False, True])
        cols = grp["source_column"].tolist()
        series = {c: data[c].tolist() for c in cols}
        for i in range(len(data)):
            entries = []
            for c in cols:
                raw = series[c][i]
                if raw is None or (isinstance(raw, float) and pd.isna(raw)):
                    continue
                v = str(raw).strip()
                hit = lookup.get((c, v))
                if hit is not None:
                    entries.append((c, v, *hit))
            if not entries:
                continue
            if fld in multi:
                kept, dropped = entries, []
            else:
                kept, dropped = entries[:1], entries[1:]
            seen, uniq = set(), []
            for e in kept:  # de-duplicate by term ID, else by label
                key = e[3] or e[2].lower()
                if key not in seen:
                    seen.add(key)
                    uniq.append(e)
            conflict = any((d[3] or d[2].lower()) not in seen for d in dropped)
            scores = [float(e[4]) for e in uniq if e[4] is not None and not pd.isna(e[4])]
            rows.append({
                ROW_ID: i, "curated_field": fld,
                "corpus_category": ";".join(dict.fromkeys(str(e[5]) for e in uniq)),
                "ontology_source": ";".join(dict.fromkeys(str(e[6]) for e in uniq)),
                "value": ";".join(e[2] for e in uniq),
                "term_id": ";".join(e[3] for e in uniq),
                "original_value": ";".join(e[1] for e in uniq),
                "source_columns": ";".join(e[0] for e in uniq),
                "min_score": min(scores) if scores else None,
                "dropped": ";".join(f"{d[0]}={d[1]}→{d[2]}" for d in dropped),
                "conflict": conflict,
            })
    return pd.DataFrame(rows, columns=cols_out)


def _best_per_value(combined: pd.DataFrame) -> pd.DataFrame:
    """Keep, per ``(source_column, value)``, the row with the highest
    ``match1_score`` (a column routed to several corpora gets one answer).

    On a tied score, a local-corpus match whose term ID the schema gave
    (``static.enum``) wins: when an allowed value's label is also an ontology
    term with a different ID, the schema's explicit ID is kept."""
    if combined.empty or not combined.duplicated(["source_column", "value"]).any():
        return combined
    score = pd.to_numeric(combined.get("match1_score"), errors="coerce").fillna(-1.0)
    src = combined.get("ontology_source", pd.Series("", index=combined.index))
    tid = combined.get("match1_term_id", pd.Series("", index=combined.index))
    static = (src.astype(str) == "local") & (tid.fillna("").astype(str) != "")
    order = combined.assign(_s=score, _p=static.astype(int), _i=range(len(combined))) \
                    .sort_values(["_s", "_p", "_i"], ascending=[False, False, True])
    best = order.drop_duplicates(["source_column", "value"]).sort_values("_i")
    return best.drop(columns=["_s", "_p", "_i"]).reset_index(drop=True)


def _clean_values(series: pd.Series, noise: Iterable[str],
                  drop_non_answers: bool = True) -> List[str]:
    """Distinct, stripped, non-empty, non-noise string values (order kept).

    With ``drop_non_answers``, survey non-answers
    (:data:`NON_ANSWER_VALUES`) are dropped too, so OntologyMapper — which
    never abstains — is not asked to force-map them onto a concept.
    """
    noise = {n.lower() for n in noise}
    vals = series.dropna().astype(str).str.strip()
    keep = ~vals.str.lower().isin(_EMPTY_STRINGS | noise)
    if drop_non_answers:
        keep &= ~vals.map(lambda v: _norm_answer(v) in NON_ANSWER_VALUES)
    return vals[keep].unique().tolist()


_ROUTE_COLS = ["source_column", "curated_field", "schema_score", "schema_stage",
               "corpus_category", "ontology_source"]
_PASS_COLS = ["source_column", "curated_field", "schema_score", "schema_stage"]


def _clean_cells(series: pd.Series) -> pd.Series:
    """Stripped string values, with empty / ``nan`` / ``none`` cells as NaN."""
    s = series.astype("string").str.strip()
    return s.where(s.notna() & ~s.str.lower().isin(_EMPTY_STRINGS)).astype(object)


def _passthrough_route(schema_map: pd.DataFrame, field_categories: Mapping[str, Any],
                       min_schema_score: float, exclude: Iterable[str] = ()) -> pd.DataFrame:
    """Columns whose SchemaMapper top-1 is a field *without* a vocabulary,
    scoring at least ``min_schema_score``: their values are carried over
    as-is by :meth:`HarmonizeResult.wide`."""
    if schema_map.empty or "match1" not in schema_map.columns:
        return pd.DataFrame(columns=_PASS_COLS)
    exclude = set(exclude)
    score = pd.to_numeric(schema_map["match1_score"], errors="coerce")
    keep = (schema_map["match1"].map(lambda t: isinstance(t, str) and t not in field_categories
                                     and t not in exclude)
            & (score >= min_schema_score))
    sm = schema_map[keep]
    return pd.DataFrame({"source_column": sm["query"].values, "curated_field": sm["match1"].values,
                         "schema_score": score[keep].astype(float).values,
                         "schema_stage": sm["stage"].values if "stage" in sm else None},
                        columns=_PASS_COLS)


def _skip_reason(
    series: pd.Series,
    max_numeric_frac: float,
    max_unique_ratio: Optional[float],
    min_rows_for_unique_check: int = 20,
) -> Optional[str]:
    """Why a column's *values* are unfit for ontology mapping, else ``None``.

    Guards against SchemaMapper Stage-3 false positives that the score alone
    lets through: numeric columns (counts, scores) and identifier columns
    (patient/sample IDs, UUIDs) that are near-unique per row.
    """
    vals = series.dropna().astype(str).str.strip()
    vals = vals[~vals.str.lower().isin(_EMPTY_STRINGS)]
    if vals.empty:
        return None
    numeric_frac = pd.to_numeric(vals, errors="coerce").notna().mean()
    if numeric_frac > max_numeric_frac:
        return f"numeric values ({numeric_frac:.0%})"
    if max_unique_ratio is not None and len(vals) >= min_rows_for_unique_check:
        ratio = vals.nunique() / len(vals)
        if ratio > max_unique_ratio:
            return f"identifier-like values ({ratio:.0%} unique)"
    return None


def _specs(spec: FieldSpec) -> List[CategorySpec]:
    """A field's corpora as a list of ``(category, source)`` pairs."""
    if (isinstance(spec, tuple) and len(spec) == 2
            and all(isinstance(x, str) for x in spec)):
        return [spec]
    return [tuple(s) for s in spec]


def _route(
    schema_map: pd.DataFrame,
    field_categories: Mapping[str, FieldSpec],
    min_schema_score: float,
    data: Optional[pd.DataFrame] = None,
    max_numeric_frac: float = 0.5,
    max_unique_ratio: Optional[float] = 0.9,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Select columns whose SchemaMapper top-1 is an ontology-backed field.

    Returns ``(routing, skipped)``.
    """
    rows, skipped = [], []
    if schema_map.empty or "match1" not in schema_map.columns:
        return (pd.DataFrame(columns=_ROUTE_COLS),
                pd.DataFrame(columns=_ROUTE_COLS + ["reason"]))
    for _, r in schema_map.iterrows():
        target = r.get("match1")
        spec = field_categories.get(target) if isinstance(target, str) else None
        if spec is None:
            continue
        score = pd.to_numeric(r.get("match1_score"), errors="coerce")
        base = {
            "source_column": r["query"],
            "curated_field": target,
            "schema_score": None if pd.isna(score) else float(score),
            "schema_stage": r.get("stage"),
        }
        if pd.isna(score) or score < min_schema_score:
            reason = f"schema score {score} < {min_schema_score}"
        elif data is not None and r["query"] in data.columns:
            reason = _skip_reason(data[r["query"]], max_numeric_frac, max_unique_ratio)
        else:
            reason = None
        if reason:
            logger.info("[harmonize] skip %r -> %r: %s", r["query"], target, reason)
        for cat, src in _specs(spec):
            row = {**base, "corpus_category": cat, "ontology_source": src}
            if reason:
                skipped.append({**row, "reason": reason})
            else:
                rows.append(row)
    return (pd.DataFrame(rows, columns=_ROUTE_COLS),
            pd.DataFrame(skipped, columns=_ROUTE_COLS + ["reason"]))


# --- public API ------------------------------------------------------------

def _sibling_dicts(schema_table, schema_kwargs: Dict[str, Any]) -> None:
    """Pass ``<stem>.alias.csv`` / ``<stem>.values.json`` next to a schema
    table file to SchemaMapEngine, unless ``schema_kwargs`` already sets them.

    harmonize() hands SchemaMapEngine a derived target-schema file in the
    cache, so the engine's own sibling-by-name lookup would not find these.
    """
    if not isinstance(schema_table, (str, Path)):
        return
    p = Path(schema_table)
    for suffix, key in ((".alias.csv", "alias_dict_path"),
                        (".values.json", "value_dict_path")):
        sib = p.with_name(p.stem + suffix)
        if key not in schema_kwargs and sib.exists():
            schema_kwargs[key] = str(sib)
            logger.info("[harmonize] using %s next to the schema table", sib.name)


def harmonize(
    input_path: str,
    schema_table: Optional[Union[str, Path, pd.DataFrame]] = None,
    *,
    vocab_cache_dir: Optional[Union[str, Path]] = None,
    min_schema_score: float = 0.8,
    max_numeric_frac: float = 0.5,
    max_unique_ratio: Optional[float] = 0.9,
    drop_noise_values: bool = True,
    drop_non_answer_values: bool = True,
    map_indicator_headers: bool = True,
    indicator_min_score: float = 0.5,
    schema_kwargs: Optional[Dict[str, Any]] = None,
    onto_kwargs: Optional[Dict[str, Any]] = None,
    multi_valued_fields: Optional[Iterable[str]] = None,
    id_columns: Optional[Sequence[str]] = None,
    raise_on_error: bool = False,
) -> HarmonizeResult:
    """Run SchemaMapper then OntologyMapper over one clinical table.

    Args:
        input_path: Clinical CSV/TSV (as for :class:`SchemaMapEngine`).
        schema_table: The target schema as a data dictionary (path or
            DataFrame) with ``ColName`` and, optionally, ``ColClass``,
            ``MultipleValues``, ``DynamicEnum``, ``DynamicEnumProperty`` and
            ``AllowedValues`` columns (see :mod:`metaharmonizer.schema_vocab`).
            Required. Its fields are the SchemaMapper target schema (unless
            ``schema_kwargs`` sets ``target_schema_path``), and each field's
            ``DynamicEnum`` roots and ``AllowedValues`` labels are its
            OntologyMapper corpora. Fields with neither are not sent to
            OntologyMapper. When it is a file, ``<stem>.alias.csv`` and
            ``<stem>.values.json`` beside it are used as SchemaMapper's alias
            and value dictionaries. To start from a bundled preset, see
            :func:`metaharmonizer.schema_vocab.write_schema_table_draft`.
        vocab_cache_dir: Where corpora built from ``schema_table`` roots are
            cached. Defaults to ``<data dir>/corpus/schema_vocab``.
        min_schema_score: Minimum SchemaMapper ``match1_score`` (0–1) for a
            column to be sent to OntologyMapper. Defaults to ``0.8``: Stage-1/2
            hits score ~1.0, while Stage-3 embedding matches in the 0.5–0.8
            band are mostly wrong (e.g. ``ICD_10`` → ``treatment_name``).
        max_numeric_frac: Skip a column when more than this fraction of its
            non-empty values parse as numbers. Defaults to ``0.5``.
        max_unique_ratio: Skip a column (with ≥20 non-empty values) when its
            distinct/non-empty ratio exceeds this, i.e. identifier-like
            (patient IDs, UUIDs). ``None`` disables. Defaults to ``0.9``.
        drop_noise_values: Drop SchemaMapper noise values (``unknown``,
            ``not reported``, ``na``…) before ontology mapping, so they are not
            forced onto an ontology term. Defaults to ``True``.
        drop_non_answer_values: Also drop survey non-answers
            (:data:`NON_ANSWER_VALUES`: ``QUESTION_LEFT_BLANK``,
            ``DON'T_KNOW``, ``PREFER_NOT_TO_ANSWER``…) before ontology
            mapping — they answer the question process, not the question,
            and OntologyMapper never abstains. Defaults to ``True``.
        map_indicator_headers: Detect one-hot indicator columns — a routed
            column whose whole value domain is yes/no-style flags (plus noise
            and non-answers), such as survey checkboxes
            (``DIAGNOSIS_CANCER_LOC_LIVER`` = Yes/No). The information is in
            the column *name*, so its header is ontology-mapped against the
            routed field's corpus and rows whose cell is a positive flag
            receive that concept; negative flags and non-answers receive
            nothing. Also rescues 0/1 flag columns from the
            ``max_numeric_frac`` skip. These columns appear in
            :attr:`HarmonizeResult.indicator_routing` instead of ``routing``.
            Defaults to ``True``.
        indicator_min_score: Minimum OntologyMapper ``match1_score`` for an
            indicator column's *header* mapping to be emitted; below it the
            column stays listed in ``indicator_routing`` but contributes no
            values. Guards binary attribute columns whose field corpus holds
            no concept for the header (``antibiotics_current_use`` against an
            allowed-values corpus of ``{Yes, No}`` maps to *No* at 0.35):
            without a floor, that junk match would be stamped on every
            positive row. Legitimate header mappings score well above it
            (family-stripped site headers hit Stage 1 at 1.0; embedded ones
            ~0.7+). Defaults to ``0.5``, the engine's Stage-2 convention.
        schema_kwargs: Extra keyword args for :class:`SchemaMapEngine`
            (e.g. ``mode="auto"``, ``target_schema_path``, ``settings``).
        onto_kwargs: Extra keyword args for every :class:`OntoMapEngine` run
            (e.g. ``s3_strategy="rag"``, ``top_k``, ``output_dir``).
            ``corpus_df`` and ``ontology_source`` come from the schema table
            and cannot be set here.
        multi_valued_fields: Curated fields that may hold several values per
            row. When several source columns are routed to one of these,
            :attr:`HarmonizeResult.harmonized` keeps the union of their terms.
            Every other field is single-valued: per row, the highest-scoring
            column that has a mapped value wins, and the rest are recorded in
            ``dropped``. Defaults to the ``MultipleValues`` column of
            ``schema_table``.
        id_columns: Input columns to carry into :attr:`HarmonizeResult.harmonized`
            and :meth:`HarmonizeResult.wide` (e.g. ``["study_name", "sample_id"]``).
            They must not share a name with a generated output column
            (``metaharmonizer_row_id``, ``value``, ``term_id``…) or with a
            schema field that has a vocabulary.
        raise_on_error: Re-raise an OntoMapEngine failure instead of recording
            it in :attr:`HarmonizeResult.errors`. Defaults to ``False``.

    Returns:
        HarmonizeResult
    """
    from metaharmonizer import schema_vocab as sv

    if schema_table is None or (isinstance(schema_table, str)
                                and not Path(schema_table).exists()
                                and schema_table in sv.PRESET_FIELD_CORPORA):
        hint = schema_table or "cbio"
        raise ValueError(
            "harmonize() needs a schema_table: a data dictionary whose DynamicEnum "
            "and AllowedValues columns define each field's vocabulary. To start "
            f"from the bundled {hint!r} preset, draft one, review it, and pass its "
            "path: metaharmonizer.schema_vocab.write_schema_table_draft("
            f"{hint!r}, '{hint}_schema.csv').")
    schema_kwargs = dict(schema_kwargs or {})
    onto_kwargs = dict(onto_kwargs or {})
    clash = {"corpus_df", "ontology_source"} & set(onto_kwargs)
    if clash:
        raise ValueError(f"onto_kwargs cannot set {sorted(clash)}: each field's corpus "
                         f"and its ontology come from schema_table")

    from metaharmonizer._paths import CORPUS_DIR
    cache = Path(vocab_cache_dir) if vocab_cache_dir else CORPUS_DIR / "schema_vocab"
    table = sv.load_schema_table(schema_table)
    vocabs = sv.read_schema_table(table)
    field_order = list(vocabs)
    if "target_schema_path" not in schema_kwargs:
        ts = sv.target_schema_frame(table)
        cache.mkdir(parents=True, exist_ok=True)
        import hashlib
        digest = hashlib.sha1(ts.to_csv(index=False).encode()).hexdigest()[:10]
        ts_path = cache / f"target_schema_{digest}.csv"
        ts.to_csv(ts_path, index=False)
        schema_kwargs["target_schema_path"] = str(ts_path)
    _sibling_dicts(schema_table, schema_kwargs)
    if multi_valued_fields is None:
        multi_valued_fields = [f for f, v in vocabs.items() if v.multiple_values]
    multi_valued_fields = list(multi_valued_fields)

    id_columns = list(id_columns or [])
    reserved = {ROW_ID, *_HARMONIZED_COLS}
    with_vocab = {f for f, v in vocabs.items() if v.has_vocabulary}
    clash = [c for c in id_columns if c in reserved or c in with_vocab]
    if clash:
        raise ValueError(
            f"id_columns {clash} clash with columns harmonize() generates "
            f"({sorted(reserved)}) or with schema fields that have a vocabulary; "
            f"rename them in the input first.")

    fc = sv.build_field_corpora(vocabs, cache)
    field_categories = {f: [(c.key, c.ontology_source) for c in cs] for f, cs in fc.items()}
    corpora = {c.key: c for cs in fc.values() for c in cs}
    logger.info("[harmonize] %d fields with a vocabulary, %d corpora",
                len(field_categories), len(corpora))

    # ---- Stage A: schema mapping -----------------------------------------
    sm = _make_schema_engine(input_path, schema=None, **schema_kwargs)
    schema_map = sm.run_schema_mapping()
    data = sm.df.reset_index(drop=True)  # engine's already-loaded (dtype=str) table

    missing = [c for c in id_columns if c not in data.columns]
    if missing:
        raise ValueError(f"id_columns not in input: {missing}")
    samples = pd.concat([pd.DataFrame({ROW_ID: range(len(data))}),
                         data[id_columns].reset_index(drop=True)], axis=1)

    routing, skipped = _route(schema_map, field_categories, min_schema_score,
                              data, max_numeric_frac, max_unique_ratio)
    noise = _noise_values() if drop_noise_values else set()
    pos_map: Dict[str, List[str]] = {}
    indicators = pd.DataFrame(columns=_ROUTE_COLS)
    if map_indicator_headers:
        routing, skipped, indicators, pos_map = _split_indicator_columns(
            routing, skipped, data, noise)
    passthrough = _passthrough_route(schema_map, field_categories, min_schema_score,
                                     exclude=id_columns)
    result = HarmonizeResult(schema_map=schema_map, routing=routing,
                             skipped=skipped, samples=samples,
                             passthrough_routing=passthrough,
                             indicator_routing=indicators, source_data=data,
                             field_order=field_order,
                             multi_valued_fields=multi_valued_fields)
    if routing.empty and indicators.empty:
        logger.info("[harmonize] no columns routed to OntologyMapper")
        return result

    # ---- Stage B: ontology mapping, pooled per corpus ---------------------
    # Indicator columns contribute their *header* as a query; their positive
    # flag values then point at the header's match in `combined`, so Stage C
    # emits the header's concept exactly for the rows that are flagged.
    group_cols = ["corpus_category", "ontology_source"]
    val_groups = {k: g for k, g in routing.groupby(group_cols, sort=False)} \
        if not routing.empty else {}
    ind_groups = {k: g for k, g in indicators.groupby(group_cols, sort=False)} \
        if not indicators.empty else {}
    keys = list(val_groups) + [k for k in ind_groups if k not in val_groups]

    pieces = []
    for category, source in keys:
        grp = val_groups.get((category, source))
        ind = ind_groups.get((category, source))
        col_values = {c: _clean_values(data[c], noise, drop_non_answer_values)
                      for c in grp["source_column"]} if grp is not None else {}
        headers = {}
        if ind is not None:
            for _, fam in ind.groupby("curated_field", sort=False):
                queries = _indicator_queries(list(dict.fromkeys(fam["source_column"])))
                headers.update({c: q for c, q in queries.items()
                                if pos_map.get(c) and q})
        pooled = list(dict.fromkeys(
            [v for vals in col_values.values() for v in vals] + list(headers.values())))
        if not pooled:
            logger.info("[harmonize] (%s, %s): no values after cleaning", category, source)
            continue

        logger.info("[harmonize] OntoMapEngine(%s, %s): %d values from %d column(s)",
                    category, source, len(pooled), len(col_values) + len(headers))
        vc = corpora[category]
        try:
            om = _make_onto_engine(category, pooled, ontology_source=source,
                                   corpus_df=vc.corpus_df, **onto_kwargs)
            om_res = om.run()
        except Exception as exc:  # noqa: BLE001 — isolate one category's failure
            if raise_on_error:
                raise
            logger.exception("[harmonize] OntoMapEngine(%s, %s) failed", category, source)
            result.errors[(category, source)] = f"{type(exc).__name__}: {exc}"
            continue

        if "match1" in om_res.columns:
            om_res = om_res.copy()
            om_res["match1_term_id"] = (om_res["match1"].astype(str).str.strip()
                                        .str.lower().map(_label_to_term_id(vc)).fillna(""))
        result.ontology_maps[(category, source)] = om_res
        om_by_value = om_res.rename(columns={"query": "value"})
        if grp is not None:
            for _, route in grp.iterrows():
                vals = pd.DataFrame({"value": col_values[route["source_column"]]})
                for k in _ROUTE_COLS:
                    vals[k] = route[k]
                pieces.append(vals.merge(om_by_value, on="value", how="left"))
        if ind is not None:
            by_query = om_res.drop_duplicates("query").set_index("query")
            for _, route in ind.iterrows():
                col = route["source_column"]
                query = headers.get(col)
                if not query or query not in by_query.index:
                    continue
                rec = by_query.loc[query]
                if not isinstance(rec.get("match1"), str) or not rec["match1"]:
                    continue
                try:
                    score = float(rec.get("match1_score"))
                except (TypeError, ValueError):
                    score = float("nan")
                if not score >= indicator_min_score:
                    logger.info(
                        "[harmonize] indicator %s: header %r -> %r scores %.3f "
                        "< indicator_min_score %.2f — not emitted",
                        col, query, rec["match1"], score, indicator_min_score)
                    continue
                # One combined row per raw positive flag value, carrying the
                # header's match: Stage C then finds (column, "Yes") etc.
                vals = pd.DataFrame({"value": pos_map[col]})
                for k in _ROUTE_COLS:
                    vals[k] = route[k]
                for k, v in rec.items():
                    if k not in vals.columns:
                        vals[k] = v
                pieces.append(vals)

    if pieces:
        combined = _best_per_value(pd.concat(pieces, ignore_index=True))
        lead = _ROUTE_COLS + ["value"]
        result.combined = combined[lead + [c for c in combined.columns if c not in lead]]

    # ---- Stage C: per-row merge across columns sharing a curated field ----
    routing_all = pd.concat([routing, indicators], ignore_index=True) \
        if not indicators.empty else routing
    h = _build_harmonized(data, routing_all, result.combined, multi_valued_fields)
    if id_columns and not h.empty:
        h = h.merge(samples, on=ROW_ID, how="left")
        lead = [ROW_ID] + id_columns
        h = h[lead + [c for c in h.columns if c not in lead]]
    result.harmonized = h
    return result
