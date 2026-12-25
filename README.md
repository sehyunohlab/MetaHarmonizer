# MetaHarmonizer: a robust, fully local biomedical metadata harmonization system

1.  [Introduction](#1-introduction)
2.  [Installation](#2-installation)
3.  [Environment variables](#3-environment-variables)
    -   [Project config file](#project-config-file)
    -   [Per-run overrides](#per-run-overrides-settings)
4.  [Quickstart](#4-quickstart)
    -   [Minimal setup](#minimal-setup)
    -   [Schema mapping](#schema-mapping)
    -   [Ontology mapping](#ontology-mapping)
5.  [Datasets](#5-datasets)
6.  [SchemaMapper](#6-schemamapper)
7.  [OntologyMapper](#7-ontologymapper)
8.  [Example notebooks](#8-example-notebooks)
9.  [Frequently asked questions](#9-frequently-asked-questions)
    -   [Prepare inputs](#prepare-inputs)
    -   [Interpret outputs](#interpret-outputs)
    -   [Choosing an engine and mode](#choosing-an-engine-and-mode)
    -   [Performance and caching](#performance-and-caching)
    

## 1. Introduction
The pre-print is now available:

> ***MetaHarmonizer: robust biomedical metadata harmonization and a
> contamination control for inflated LLM performance on public
> benchmarks***\
> Changchang Li, Abhilash Dhal, Kai Gravel-Pucillo, Kaelyn Long, Michele
> Waters, Ino de Bruijn, Sean Davis, Sehyun Oh\
> doi: <https://doi.org/10.64898/2026.06.13.732088>

MetaHarmonizer currently provides two key modules:

| Module | Engine | Purpose |
|------------------------|------------------------|------------------------|
| SchemaMapper (SM) | `SchemaMapEngine` | Map clinical-data columns to standardized field names (dict → fuzzy → value → name). |
| OntologyMapper (OM) | `OntoMapEngine` | Map free-text values to ontology terms (exact → semantic → synonym). |

![](metaharmonizer_diagram.png)

## 2. Installation

``` bash
# Clone
git clone https://github.com/shbrief/MetaHarmonizer
cd MetaHarmonizer

# Create a Python 3.10 environment
conda create -n mh python=3.10 -y
conda activate mh

# Install FAISS (intentionally NOT a pip dependency of this package).
#   - macOS: use conda-forge. The PyPI `faiss-cpu` wheel bundles its own libomp,
#     which collides with torch's and segfaults during search; the conda-forge
#     build links the env's shared llvm-openmp instead.
#   - Linux / Windows / any conda-free env (incl. CI): `pip install faiss-cpu`
#     works — the libomp clash is macOS-specific.
conda install -c conda-forge faiss-cpu -y   # macOS
# pip install faiss-cpu                      # Linux / Windows / CI

# Install the package. Pick one of:
pip install -e .                       # core only (no LLM backends)
pip install -e ".[llm-gemini]"         # + Gemini (Stage-4 LLM, OntoMapLLM, etc.)
pip install -e ".[llm-openai]"         # + OpenAI (FieldSuggester semantic clustering)
pip install -e ".[llm-anthropic]"      # + Anthropic (Claude LLM backend)
pip install -e ".[notebook]"           # + nest-asyncio for Jupyter workflows
pip install -e ".[dev]"                # + pytest & coverage
pip install -e ".[eval]"               # + scipy for evaluation scripts
pip install -e ".[all]"                # notebook + eval + all three LLM backends
```

Install directly from GitHub (non-editable). FAISS is not a pip
dependency, so install it first — conda-forge on macOS, pip elsewhere
(see the note above):

``` bash
conda install -c conda-forge faiss-cpu -y   # macOS
# pip install faiss-cpu                      # Linux / Windows / CI
pip install "git+https://github.com/shbrief/MetaHarmonizer#egg=metaharmonizer[llm-gemini]"
```

> The full ontology corpus is **not bundled** in the wheel. Set
> `METAHARMONIZER_DATA_DIR` (see [Environment
> variables](#3-environment-variables)) to point at a local copy, or let
> the engine fetch/build it on first run (set `UMLS_API_KEY` and/or pass
> `corpus_df=`). A small reference dataset
> (`schema/cbio_target_attrs.csv`, `corpus/oncotree_code_to_name.csv`,
> etc.) ships inside the wheel for `SchemaMapEngine` and OncoTree
> lookups. Small, runnable sample inputs for the demo notebooks live
> under [`examples/data/`](examples/data/).

## 3. Environment variables

Configuration is resolved through a single precedence chain (highest
wins):

```         
engine/CLI argument  >  environment variable  >  project config file  >  built-in default
```

-   **Arguments** — what changes per run, passed to `OntoMapEngine` /
    `SchemaMapEngine` (e.g. `s2_method`, `top_k`, `target_schema_path`,
    `value_dict_path`, `alias_dict_path`, `corpus_hash`, or a `settings=`
    snapshot for the SchemaMapper thresholds — see [Per-run
    overrides](#per-run-overrides-settings)).
-   **Environment variables** — secrets and deployment/ops (table
    below).
-   **Project config file** — project-level defaults; see [Project
    config file](#project-config-file).
-   **Built-in defaults** — ship with the package; everything works
    unset.

Copy `.env.example` → `.env` (or export in your shell) before running
the mappers. `python-dotenv` auto-loads `.env` on import.

```         
# Set up environment variables (see the table below)
cp .env.example .env
```

`UMLS_API_KEY` and `GEMINI_API_KEY` are **secrets** — env-only, never
put them in a config file. Here are the environment variables set in
`.env`.

| Variable | Required for | Default | Notes |
|------------------|------------------|------------------|--------------------|
| `UMLS_API_KEY` | OM Stage 2.5 NCI Thesaurus lookups, concept-table builder, `update_term_via_code` | — | Required for `ontology_source="ncit"` pipeline stages that hit the live API. |
| `METAHARMONIZER_DATA_DIR` | Locating corpus + schema reference files (`oncotree_code_to_name.csv`, `cbio_target_attrs.csv`, etc.) | `~/.metaharmonizer/data` | Small reference files ship inside the wheel as a fallback when this dir is empty; set this to a local corpus copy to override. |
| `SM_OUTPUT_DIR` | `SM` output path | `$METAHARMONIZER_DATA_DIR/schema_mapping_eval` | Overrides where CSV results are written. |
| `TARGET_ATTRS_ALLOWED_VALUES_JSON` | SM value dictionary | `$METAHARMONIZER_DATA_DIR/schema/gdc_target_attrs_allowed_values.json` | Point at an alternative value dict. |
| `VECTOR_DB_PATH` | OM Knowledge-DB SQLite file | `$KNOWLEDGE_DB_DIR/vector_db.sqlite` | — |
| `FAISS_INDEX_DIR` | OM STage 2/3 FAISS index cache | `$KNOWLEDGE_DB_DIR/faiss_indexes` | — |
| `KNOWLEDGE_DB_DIR` | Root dir for KnowledgeDb assets | `~/.metaharmonizer/KnowledgeDb` | — |
| `METHOD_MODEL_YAML` | Method→model registry | bundled `src/metaharmonizer/models/method_model.yaml` | — |
| `MODEL_CACHE_ROOT` / `MODEL_CACHE_DIR` | Hugging Face model cache | `~/.metaharmonizer/model_cache` | `MODEL_CACHE_ROOT` takes precedence; `MODEL_CACHE_DIR` is a fallback. |
| `FIELD_MODEL` | SM embedding stages encoder | `all-MiniLM-L6-v2` | — |
| `NCIT_POOL_SIZE` | NCI async client connection pool | `8` | Raise for bulk corpus builds. |
| `SM_NCI_ONTOLOGY` | SM Stage-2 NCI EVS ontology matcher | `0` (off) | `1`/`true`/`on` enables it: Stage 2 then sends each column's unique values and name to the public NCI EVS API. Off, SchemaMapper makes no web calls. Same as `SchemaMapEngine(nci_ontology=True)`. Useful only for targets without a value dictionary. |
| `LOG_FILE` / `LOG_ENV` | Logger config | `out.log` / `development` | — |

### Project config file

Project-level defaults (thresholds, model keys, the noise-value set) can
be set without code changes in `metaharmonizer.toml` (the whole file) or
a `[tool.metaharmonizer]` table in `pyproject.toml`, discovered from the
current working directory. These sit *below* environment variables and
per-run overrides in the precedence chain (`arg > env > project file >
default`), so a per-run `Settings` passed to the engine — see
[Per-run overrides](#per-run-overrides-settings) below — always wins.

``` toml
# metaharmonizer.toml  (or [tool.metaharmonizer] in pyproject.toml)
field_model = "minilm-l6"      # method key from method_model.yaml
llm_model   = "gemma-27b"
top_k        = 5

# SchemaMapper thresholds
fuzzy_thresh            = 92
numeric_thresh          = 0.6
field_alias_thresh      = 0.5
value_dict_thresh       = 0.85
value_unique_cap        = 50
value_percentage_thresh = 0.2
llm_threshold           = 0.5

# replaces the built-in noise-value set (for SchemaMapper) when present
noise_values = ["yes", "no", "unknown", "not reported", "n/a"]
```

> Parsing uses the stdlib `tomllib` (Python ≥ 3.11) or the optional
> `tomli` backport on 3.10. If neither is available the file layer is
> silently skipped and built-in defaults apply.

### Per-run overrides (`settings=`)

The project file sets process-wide defaults. To vary settings **per run**
in the same process — e.g. a threshold sweep, per-dataset tuning, or a
service handling different inputs — build a `Settings` snapshot and pass it
to the engine. This is the top of the precedence chain, so it wins over the
env vars and the project file:

``` python
from metaharmonizer.settings import Settings
from metaharmonizer.models.schema_mapper.engine import SchemaMapEngine

# Settings.resolve() starts from env/file/defaults, then applies the
# overrides — fields you don't name keep their configured values.
settings = Settings.resolve(fuzzy_thresh=88, value_dict_thresh=0.9)

engine = SchemaMapEngine("data.csv", settings=settings)
```

All SchemaMapper thresholds are read live from this object at match time
(`fuzzy_thresh`, `numeric_thresh`, `field_alias_thresh`, `value_dict_thresh`,
`value_unique_cap`, `value_percentage_thresh`, `llm_threshold`), so different
engine instances in one process can use different thresholds.

> Use `Settings.resolve(**overrides)`, not the bare `Settings(...)`
> constructor: `resolve()` keeps the env-var and project-file layers for any
> field you don't override, whereas `Settings(...)` takes only literal values
> and falls back to the hard-coded defaults.

## 4. Quickstart

The snippets below read the small sample inputs under
[`examples/data/`](examples/data/) (run them from the repo root, or
adjust the paths to your own files).

### Minimal setup

``` bash
# Clone
git clone https://github.com/shbrief/MetaHarmonizer
cd MetaHarmonizer

# Create a Python 3.10 environment
conda create -n mh python=3.10 -y
conda activate mh

# Install FAISS from conda-forge (NOT pip) — see note in §2 Installation
conda install -c conda-forge faiss-cpu -y   # macOS
# pip install faiss-cpu                      # Linux / Windows / CI

# Install the package. Pick one of:
pip install -e .                       # core only (no LLM backends)

# Set up environment variables (see the table below)
cp .env.example .env
```

### Schema mapping

``` python
from metaharmonizer import SchemaMapEngine

engine = SchemaMapEngine(
    input_path="examples/data/Gillette_source.csv",
    schema="gdc",
)
results = engine.run_schema_mapping()
print(results.head())
```

### Ontology mapping

Pass `corpus_df=` to `OntoMapEngine` or set `UMLS_API_KEY` so the engine
can fetch the ontology corpus on first use.

> The initial `OntoMapEngine` run for the example below does one-time
> expensive work — fetching the NCIt corpus from the NCI API (\~14 min
> for the full \~15k-term disease corpus; network-bound, not CPU-bound),
> downloading the sap-bert encoder (\~440 MB), and building the corpus
> and synonym FAISS indexes (\~3–4 min each); \~20 min total. All of it
> is cached, so subsequent runs take seconds. Build times measured on
> the full \~15k-term `disease` corpus, on an Apple M4 Pro (12-core, 64
> GB).

``` python
import pandas as pd
from metaharmonizer import OntoMapEngine

df = pd.read_csv("examples/data/disease_query_updated.csv")
engine = OntoMapEngine(
    corpus_category="disease",
    query_ls=df["original_value"].tolist(),
    ground_truth_map=dict(zip(df["original_value"], df["curated_ontology"])),
    output_dir="examples/data/outputs",
)
results = engine.run()
print(results.head())
```

Richer examples (custom corpus, MONDO/UBERON sources, Stage-4 LLM
review) are in the reference sections below and the notebooks under
[`examples/`](examples/).

### End-to-end (SchemaMapper → OntologyMapper)

`harmonize()` runs both modules in one call. It takes the input table and
a **schema table**: a data dictionary that lists the curated fields and,
for each one, where its values come from:

| Column | Meaning |
|---|---|
| `ColName` | curated field name (required) |
| `ColClass` | `numeric`/`integer`/… marks a numeric field |
| `MultipleValues` | `TRUE` if a sample may hold several values |
| `DynamicEnum` | ontology root CURIE(s), `;`-separated, e.g. `NCIT:C3262` |
| `DynamicEnumProperty` | `descendant` (default) or `children` of each root |
| `DynamicEnumExclude` | optional (`dynamic.enum.exclude` in registry tables); CURIE(s) whose branches, each term and its descendants, are removed from the roots, e.g. `NCIT:C21599;NCIT:C34070` |
| `AllowedValues` | `;`-separated labels for a closed value set |

The schema table's fields are the SchemaMapper target schema, and each
field's `DynamicEnum` and `AllowedValues` columns are its OntologyMapper
corpora. There is one corpus per ontology among the roots, plus a local
corpus for allowed values that no root contains. Columns whose top-1
curated field has a vocabulary, and that score at least
`min_schema_score`, go on to `OntoMapEngine`. Fields without a vocabulary
are carried over unchanged. Columns that share a corpus are pooled into one
`OntoMapEngine` run.

``` python
from metaharmonizer import harmonize
from metaharmonizer.schema_vocab import write_schema_table_draft

# Start from a bundled SchemaMapper preset ("cbio" or "gdc"), then edit the
# DynamicEnum / AllowedValues / MultipleValues columns before using it.
write_schema_table_draft("cbio", "cbio_schema.csv")

res = harmonize(
    "examples/data/cesc_tcga_before_harmonization.csv",
    "cbio_schema.csv",                     # or your own data dictionary
    min_schema_score=0.8,                  # SM match1_score gate (0–1)
    onto_kwargs={"s3_strategy": "rag"},    # forwarded to every OntoMapEngine
    id_columns=["PATIENT_ID"],             # carried into the per-sample output
)
res.schema_map      # SchemaMapEngine output, one row per column
res.routing         # columns sent to OM, with curated field + corpus
res.skipped         # columns with a vocabulary NOT sent to OM, with reason
res.ontology_maps   # {(category, ontology_source): OntoMapEngine output}
res.combined        # one row per (source column, distinct value) + OM matches
res.harmonized      # one row per (input row, curated field), columns merged
res.wide()          # one row per input row: <field>, <field>_ontology_term_id
                    # (rows keyed by metaharmonizer_row_id)
res.errors          # any OM run that failed (others still complete)
```

**Several columns, one field.** When more than one source column is sent
to the same curated field, `res.harmonized` merges them for each row:

-   *Single-valued fields* (the default): the highest-`schema_score`
    column that has a mapped value for that row wins. Other columns'
    values go into `dropped` (`col=value→label`), and `conflict` is set
    when one of them maps to a different term. Because the winner is
    chosen per row, a lower-scoring column still fills rows where the
    better one is empty. That happens in pooled tables where each study
    uses a different column.
-   *Multi-valued fields* (`MultipleValues` is `TRUE`, or
    `multi_valued_fields=`): every column's term is kept, de-duplicated
    by term ID.

`value` and `term_id` are `;`-joined and paired by position (e.g.
`Type 2 Diabetes Mellitus;Schizophrenia` ↔ `NCIT:C26747;NCIT:C3362`).
`source_columns` and `original_value` record where each term came from.

`term_id` is the CURIE the corpus gave for that term (its `obo_id`). It is
empty for allowed-value labels that have no ontology code.

The draft written by `write_schema_table_draft()` is a starting point. Its
`DynamicEnum` roots are broad defaults (all of NCIt Neoplasm for each
disease field), and its `AllowedValues` come from the preset's value
dictionary. The preset's SchemaMapper alias and value dictionaries are
copied next to it as `<stem>.alias.csv` and `<stem>.values.json`;
`harmonize()` picks those up for any schema table that has them.
Noise values (`unknown`, `not reported`, `na`, …)
are dropped before ontology mapping unless `drop_noise_values=False`.
Columns that are mostly numeric (`max_numeric_frac`) or look like
identifiers (`max_unique_ratio`, e.g. patient IDs and UUIDs) are also
skipped. These guard against Stage-3 SchemaMapper false positives.

`harmonize()` does not rewrite the input table. `OntoMapEngine` always
returns a best guess, even when nothing in the corpus fits, so check
`min_score`, `dropped` and `conflict` in `res.harmonized` (or
`match1_score` and `stage` in `res.combined`) before you use the values.

## 5. Datasets

-   For **schema mapping**, provide a biomedical metadata file.
    Currently, it is verified for cancer-related metadata, but other
    domains should work with an alias dictionary. The schema-mapping
    reference dictionary ships bundled inside the wheel for key schemas.
    (`src/metaharmonizer/_bundled_data/schema/`).
-   For **ontology mapping**, you must provide:
    -   A list of query terms via the `query` parameter (or a
        `query_df` + `query_col` pair).
    -   A `corpus` list and/or `corpus_df` are **optional** — the engine
        auto-resolves them from cached CSV or the API when not provided;
        currently, it supports corpus for several key attributes.
-   Small, runnable sample inputs for the demo notebooks live under
    [`examples/data/`](examples/data/); they are illustrative, not the
    full research corpora.

## 6. SchemaMapper

> **The alias dictionary is highly recommended.** The Stage-1 `dict`
> step matches your column names against curated aliases (known
> synonyms, abbreviations, and naming variants for each target field),
> and most high-confidence hits come from this step rather than the
> fuzzy/value/semantic fallbacks. The bundled schema for GDC ships with
> an LLM-generated (Haiku 4.5) alias dictionary, so the default path is
> already covered. If you map to your own field set via
> `target_schema_path=`, the bundled aliases are disabled — generate a
> matching one with `generate_alias_dict()` (needs `ANTHROPIC_API_KEY`
> or `GEMINI_API_KEY`) and pass it as `alias_dict_path=`. Skipping this
> for a custom schema measurably degrades accuracy. See [input_formats
> §2.5](docs/input_formats.md#25-the-alias-dictionary-bundled-llm-generated).

``` python
from metaharmonizer import SchemaMapEngine

engine = SchemaMapEngine(
    input_path=YOUR_QUERY_FILE,
)

# Run Stage 1, 2 & 3 (and 4 if mode="auto")
engine.run_schema_mapping()

# (Optional) Run Stage 4 after manual review
engine.run_llm_on_file(
    input_csv="path_to_stage3_results.csv",
    output_csv="path_to_stage3_results_with_stage4.csv",
    stage_filter=["stage3"],
    merge_results=True,
)
```

**Parameters:**

| Parameter | Type | Description |
|-------------|-------------|----------------------------------------------|
| `input_path` | str | Path to clinical dataset (TSV or CSV). |
| `mode` | str | `"auto"` → automatically proceed to Stage 4 if Stage 3 confidence is low. `"manual"` (Default) → output Stage 3 results for review; Stage 4 must be triggered manually. |
| `top_k` | int | Number of top matches returned for each column. |
| `nci_ontology` | bool \| None | Stage 2's NCI EVS ontology matcher, which sends each column's unique values and its name to the live NCI EVS API. Off (`False`), Stage 2 uses the local value dictionary only and schema mapping runs fully locally. `True` opts in. `None` (Default) reads `settings.nci_ontology` (env `SM_NCI_ONTOLOGY`, project-file key `nci_ontology`, built-in default `False`; it was `True` up to 0.4.1). Independent of the value dictionary (`value_dict_path`). Worth turning on only when the target schema has no value dictionary; once one exists it adds no accuracy (see `docs/input_formats.md`, section 2.3). |
| `stage_filter` | list[str] \| None | (`run_llm_on_file`) Only send rows from these stages to the LLM, selected by the `stage` column (e.g. `["stage3"]`). Combined with the confidence filter (`match1_score < llm_threshold`) via AND. `None` (Default) applies no stage restriction. |
| `merge_results` | bool | (`run_llm_on_file`) If `True`, replace re-matched rows in the input file with their Stage-4 results and write the merged table to `output_csv`; rows not re-matched pass through untouched. If `False` (Default), write only the LLM results. |

**Output:**

| Aspect | Detail |
|---------------------|---------------------------------------------------|
| Location | CSV file saved to `SM_OUTPUT_DIR` (see [Environment variables](#3-environment-variables)). |
| Filename (manual mode) | `<input_root>_s3_<field_model_short>_<mode>_<YYYYMMDD_HHMMSS>.csv` |
| Filename (auto mode) | `<input_root>_s3_<field_model_short>_s4_<llm_model_short>_<mode>_<YYYYMMDD_HHMMSS>.csv` |
| Filename (manual Stage 4) | When Stage 4 is run manually via `run_llm_on_file(...)`, `output_csv` controls the filename and location. |
| Columns | `query`, `stage` (stage1/stage2/stage3), `method` (dict, fuzzy, numeric, alias, bert, freq), and `match{i}`, `match{i}_score`, `match{i}_source` for the top-k matches. |

## 7. OntologyMapper

**Using a non-NCIt ontology (e.g. MONDO):**

``` python
from metaharmonizer import OntoMapEngine

engine = OntoMapEngine(
    corpus_category="disease",
    query_ls=query_list,
    ontology_source="mondo",  # uses EBI OLS4 API
)
results = engine.run()
```

**Custom corpus (advanced):**

``` python
import pandas as pd
from metaharmonizer import OntoMapEngine

# Provide your own corpus_df — ontology_source is inferred from code prefixes.
# A content hash isolates user tables from the official ones, so different
# corpora never cross-contaminate each other or the built-in tables.
my_corpus = pd.read_csv("my_custom_corpus.csv")  # must have 'label' and 'obo_id' columns
engine = OntoMapEngine(
    corpus_category="disease",
    query_ls=query_list,
    corpus_df=my_corpus,
    output_dir="data/outputs/my_run",  # optional: auto-save results here
)
results = engine.run()
```

**Parameters:**

| Parameter | Type (default) | Description |
|-----------------|-----------------|---------------------------------------|
| `category` | str | Ontology category — `disease`, `bodysite`, `treatment`, or `phenotype`. |
| `query` | list | List of query terms to map. |
| `query_df` | DataFrame (optional) | DataFrame query mode (alternative to `query`); requires `query_col`. |
| `query_col` | str (optional) | Column in `query_df` holding the query terms. |
| `ground_truth_map` | dict | Mapping of query terms to curated ontology values (for evaluation in `test` mode). |
| `corpus` | list (optional) | Explicit list of corpus terms for **Stage 2 matching only** (Stage 3 always uses `corpus_df`). Auto-derived from `corpus_df` when omitted. |
| `corpus_df` | DataFrame (optional) | DataFrame with `label` and `obo_id` columns. Auto-loaded from cached CSV or built from API when omitted. |
| `ontology_source` | str (`"ncit"`) | Ontology backend. Supported `(category, ontology_source)` pairs: `disease`/`bodysite`/`treatment` → `ncit` (NCI Thesaurus via EVSREST); `disease` → `mondo`, `bodysite` → `uberon` (via EBI OLS4 API); `phenotype` → `efo` (pre-built static corpus, no API key needed). When `corpus_df` is provided, omit it (it is read from the code prefixes) or pass the same ontology; a contradicting value raises `ValueError`. |
| `s2_strategy` | str | Stage 2 strategy — `lm` (CLS-token pooling) or `st` (SentenceTransformer mean pooling). |
| `s2_method` | str | Transformer model key from `method_model.yaml` (e.g. `sap-bert`, `pubmed-bert`). |
| `s3_strategy` | str (optional) | Stage 3 strategy — `rag`, `rag_bie`, or `None` to disable. |
| `top_k` | int (5) | Number of top matches per query. |
| `output_dir` | str (optional) | Directory to auto-save result CSV. Filename pattern: `om_{ontology_source}_{category}_s2_{strategy}_{method}_{timestamp}.csv`. |
| `persist_corpus` | bool (`False`) | When `True` and `corpus_df` is caller-provided, persist it to the cache CSV. |

**Pipeline stages:**

| Stage | Description |
|-----------------|-------------------------------------------------------|
| Stage 1 | Exact matching against corpus. |
| Stage 2 | Embedding-based similarity (LM or ST strategy). |
| Stage 2.5 | Synonym verification — boosts low-confidence Stage 2 matches using synonym data from concept tables. |
| Stage 3 (optional) | RAG-based re-matching with retrieved context from the knowledge database. |

**Output:** DataFrame with top-k matches, scores, and match levels for
each query term.

## 8. Example notebooks

Demonstration notebooks for the ontology and schema mappers live under
[`examples/`](examples/). See [examples/README.md](examples/README.md)
for an overview of each notebook and its required inputs.

## 9. Frequently asked questions

### Prepare inputs

A deeper, example-driven walk-through of every input and output lives in
[docs/input_formats.md](docs/input_formats.md); the answers below are
the short version.

#### 🤔 What are the minimum inputs for SchemaMapper?

Just one: a path to your clinical data file (CSV or TSV) whose **column
names** are what get mapped. Everything else — the target schema and the 
alias dictionary — ships bundled inside the wheel (currently, supporting
gdc schema (default) and OmicsMLRepo-cBioPortal schema). So `mode="manual"`
runs with no keys and no extra files.

``` python
SchemaMapEngine(input_path="examples/data/Gillette_source.csv").run_schema_mapping()
```

#### 🤔 How to prepare my inputs for SchemaMapper?

The column *names* are the input; values are sampled to help value-based
and numeric matching, so a few real rows is plenty. To map to your own
field/column set instead of the bundled one, pass `target_schema_path=` — and
usually a matching `alias_dict_path=` too, since a custom schema
disables the bundled alias dictionary. See [input_formats
§2.1–2.3](docs/input_formats.md#21-the-clinical-data-file-required) and
[§2.5](docs/input_formats.md#25-the-alias-dictionary-bundled-llm-generated).

#### 🤔 What are the minimum inputs for OntologyMapper?

Just a list of query terms. That alone runs:

``` python
OntoMapEngine(corpus_category="disease", query_ls=["TNBC"]).run()
```

Pass a `ground_truth_map` (term → known-correct label) and the engine
switches to `test` mode automatically, scoring accuracy via
`match_level`. You can still force the production mode with `test_or_prod="prod"` 
if needed. The corpus is **optional** — the engine resolves it from cache
or the source API. NCIt corpus/concept-table builds need `UMLS_API_KEY`;
`mondo`/`uberon` (EBI OLS4) need no key.

#### 🤔 How to prepare my inputs for OntologyMapper?

Supply queries either as a plain list (`query=`) or as a DataFrame +
column (`query_df=` and `query_col=`: required for the `rag_bie` Stage-3 
(alpha) strategy). The query column is de-duplicated, stripped, and 
blank/`nan` values dropped automatically. To bring your own corpus, pass
`corpus_df=` with a label column (`official_label` or `label`) and a
code column (`clean_code` or `obo_id`); `ontology_source` is read
from the code prefixes (naming a different one raises `ValueError`). See [input_formats
§1.1–1.3](docs/input_formats.md#11-the-query-required).

### Interpret outputs

#### 🤔 How to interpret my outputs from SchemaMapper?

`run_schema_mapping()` returns a DataFrame with one row per **input
column** (and writes a CSV under `SM_OUTPUT_DIR`). Key columns: `query`
(original column name), `stage` (`stage1`–`stage4`), `method` (how it
matched — `std_exact`, `std_fuzzy`, `value`, `numeric`, `semantic`,
`llm`, …), and `match{i}` / `match{i}_score` / `match{i}_source` for the
top-k mapped field names. See [§6](#6-schemamapper) and [input_formats
§2.4](docs/input_formats.md#24-output).

#### 🤔 How to interpret my outputs from OntologyMapper?

`run()` returns a DataFrame, one row per query term: `query`, the top-k
`match{i}` / `match{i}_score` candidates (best first), `stage` (e.g., 1 
exact, 2 embedding, 2.5 synonym, etc.), plus `match_level` and
`ref_match` — the latter two are **meaningful in `test` mode only**
(`ref_match` is `"Not Found"` in `prod`; ignore it there). Set
`output_dir=` to also write a timestamped CSV. See [input_formats
§1.5](docs/input_formats.md#15-output).

#### 🤔 Do I need LLM? If so, where and how?

No, for the default paths. Both engines run their core stages with **no
LLM key**: SchemaMapper `mode="manual"` (Stages 1–3) and OntologyMapper
with `s4_strategy=None` (the default). An LLM is only needed for the
**Stage 4** refinement, which are currently alpha features:

-   **SchemaMapper `mode="auto"`** and **OntologyMapper
    `s4_strategy="llm"`** call the Stage-4 LLM (set `GEMINI_API_KEY`).
-   **Generating an alias dictionary** for a custom schema via
    `generate_alias_dict()` needs `ANTHROPIC_API_KEY` or
    `GEMINI_API_KEY`. Highly recommended even for the default paths if 
    you want to bring your own schema.

Note that `UMLS_API_KEY` (for NCIt) is *not* an LLM key — it's a
vocabulary API. See [input_formats
§3](docs/input_formats.md#3-which-environment-variable-gates-which-stage)
for which variable gates which stage.

### Choosing an engine and mode

#### 🤔 Which engine do I use — OntologyMapper or SchemaMapper?

Pick by *what* you are aligning. If you have a data file whose
**column names** are non-standard and want them mapped to your standard
field names, use **`SchemaMapEngine`**. If you have free-text **values** 
(e.g.`"SQUAMOUS CELL CARCINOMA, PHARYNX"`) and want the matching ontology
term and code, use **`OntoMapEngine`**. See the [engine-picker
table](docs/input_formats.md#preparing-inputs-for-metaharmonizer) in
input_formats.

#### 🤔 What is the difference between `test` and `prod` mode of OntologyMapper?

`prod` is for mapping real, **unlabelled** data — you supply only the
terms and the engine fills in the answers; no ground truth needed.
`test` is for **measuring accuracy** when you already know the correct
answer for each term: you pass a `ground_truth_map` (term →
known-correct label), and the output adds `match_level` / `ref_match` so
you can score how often the right label was recovered. (SchemaMapper has
the analogous `manual`/`auto` mode split — see the LLM question above.)

### Performance and caching

#### 🤔 Why is the first OntologyMapper run so slow, and later runs fast?

The first run for a given NCIt corpus does the one-time expensive work:
it builds concept tables from the NCI API (\~14 min for the full
\~15k-term disease corpus — network-bound, not CPU-bound — seconds for a
small slice), downloads the sap-bert encoder (\~440 MB), then builds the
corpus and synonym FAISS indexes (\~3–4 min each); \~20 min total. All of
it is cached, so subsequent runs reuse the indexes and take seconds
(\~19 sec for the full 1,560-term example below, less for smaller query
sets). `SchemaMapEngine` similarly downloads `all-MiniLM-L6-v2` once on
first use. Build times measured on the full \~15k-term `disease` corpus;
the \~19 sec warm figure is for the 1,560-term query example below
(`examples/data/disease_query_updated.csv`). Apple M4 Pro (12-core, 64
GB).

#### 🤔 I map the same values against several corpora. Can the runs share work?

Yes, when they encode the same values. Each `OntoMapEngine` run encodes
the values that exact matching leaves (stage 2) and the low-scoring ones
(synonym stage). Inside `shared_query_embeddings()`, a run that encodes
the same list as an earlier run, with the same model and options, reuses
its vectors, so the results do not change.
`run_ontology_partitioned` already maps its partitions inside this block.

``` python
from metaharmonizer import OntoMapEngine
from metaharmonizer.utils.embeddings import shared_query_embeddings

with shared_query_embeddings():
    results = [OntoMapEngine(corpus_category="disease", query_ls=values,
                             corpus_df=corpus).run()
               for corpus in corpora]
```

#### 🤔 Where does MetaHarmonizer store its caches and models?

Under `~/.metaharmonizer/` by default: Hugging Face encoders in
`model_cache/`, FAISS indexes and the vector DB in `KnowledgeDb/`, and
corpus/schema reference files in `data/`. Each location is overridable
via an environment variable (`MODEL_CACHE_ROOT`, `KNOWLEDGE_DB_DIR`,
`FAISS_INDEX_DIR`, `METAHARMONIZER_DATA_DIR`); see
[§3](#3-environment-variables).

#### 🤔 Where are my output CSVs written?

SchemaMapper writes to `SM_OUTPUT_DIR` (default
`$METAHARMONIZER_DATA_DIR/schema_mapping_eval`). OntologyMapper only
writes a CSV when you pass `output_dir=`. Both use timestamped filename
patterns documented in [§6](#6-schemamapper) and
[§7](#7-ontologymapper).
