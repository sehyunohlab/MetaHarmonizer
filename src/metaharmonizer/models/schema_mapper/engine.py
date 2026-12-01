"""Main schema mapping engine."""
import os
import time
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from metaharmonizer.settings import Settings
from functools import lru_cache
from metaharmonizer.utils.model_loader import load_sentence_transformer_cached
import torch

from . import config as _config
from .config import NOISE_VALUES, OUTPUT_DIR, FIELD_MODEL, LLM_MODEL
from .loaders.dict_loader import DictLoader
from .loaders.value_loader import ValueLoader
from .matchers.base import MatchStrategy
from .matchers.stage1_matchers import (
    StandardExactMatcher, AliasExactMatcher,
    StandardFuzzyMatcher, AliasFuzzyMatcher
)
from .matchers.stage2_matchers import (
    ValueDictMatcher, OntologyMatcher
)
from .matchers.stage3_matchers import (
    NumericCombinedMatcher, SemanticCombinedMatcher
)
from metaharmonizer.utils.schema_mapper_utils import normalize, is_numeric_column, extract_valid_value
from metaharmonizer.utils.ncit_match_utils import NCIClientSync
from metaharmonizer.custom_logger.custom_logger import CustomLogger

logger = CustomLogger().custlogger(loglevel='WARNING')
_YAML_PATH = os.path.join(os.path.dirname(__file__), "../../models/method_model.yaml")

def _model_short_name(full_name: str) -> str:
    """Return the short key for a model from method_model.yaml, or clean the full name."""
    try:
        with open(_YAML_PATH) as f:
            mapping = yaml.safe_load(f)
        reverse = {v: k for k, v in mapping.items() if isinstance(v, str)}
        if full_name in reverse:
            return reverse[full_name]
    except Exception:
        pass
    return full_name.replace('-', '_').replace('.', '_').split('/')[-1]


def _sibling_path(schema_path: Union[str, Path], suffix: str) -> Path:
    """Matched-sibling path by naming convention.

    ``<stem>.csv`` co-locates its matched dicts as ``<stem><suffix>`` in the
    same directory, e.g. ``myschema.csv`` -> ``myschema.alias.csv`` /
    ``myschema.values.json``. Lets a user supply one schema and have its alias
    and value dicts picked up automatically (see ``SchemaMapEngine.__init__``).
    """
    p = Path(schema_path)
    return p.with_name(p.stem + suffix)

ONTOLOGY_ROOT_COLUMN = "ontology_root"


def _parse_ontology_roots(schema_df: pd.DataFrame) -> Optional[Dict[str, List[str]]]:
    """Read the optional ``ontology_root`` column of a target schema.

    Each cell holds one or more CURIEs separated by ``|``, e.g.
    ``NCIT:C1909``. A column whose values fall under a root becomes a stage-2
    candidate for that row's field.

    Returns ``None`` when the column is absent (the caller then uses the
    built-in NCIt table), otherwise NCIt code -> field names. Only ``NCIT:``
    roots are supported for now; others are skipped with a warning.
    """
    if schema_df is None or ONTOLOGY_ROOT_COLUMN not in schema_df.columns:
        return None
    roots: Dict[str, List[str]] = {}
    skipped = []
    for field, cell in zip(schema_df["field_name"], schema_df[ONTOLOGY_ROOT_COLUMN]):
        if pd.isna(field) or pd.isna(cell):
            continue
        for curie in str(cell).split("|"):
            curie = curie.strip()
            if not curie:
                continue
            prefix, sep, local = curie.partition(":")
            if not sep or prefix.strip().upper() != "NCIT" or not local.strip():
                skipped.append(f"{field}={curie}")
                continue
            fields = roots.setdefault(local.strip(), [])
            if field not in fields:
                fields.append(field)
    if skipped:
        logger.warning(
            f"[Engine] {ONTOLOGY_ROOT_COLUMN}: only NCIT: roots are supported; "
            f"skipped {', '.join(skipped)}"
        )
    logger.info(f"[Engine] {ONTOLOGY_ROOT_COLUMN}: {len(roots)} NCIt root(s) from schema")
    return roots


class SchemaMapEngine:
    """
    Main schema mapping engine with multi-stage cascade matching.

    Stages:
    - Stage 1: Dictionary matching (exact + fuzzy, standard + alias)
    - Stage 2: Value matching (local value dict + optional NCI EVS ontology, ``nci_ontology``)
    - Stage 3: Field matching (numeric + semantic, standard + alias)
    - Stage 4: LLM fallback (auto mode only)
    """

    def __init__(
        self,
        input_path: str,
        schema: Optional[str] = "gdc",
        *,
        top_k: Optional[int] = 5,
        mode: str = "manual",
        target_schema_path: Optional[Union[str, Path]] = None,
        value_dict_path: Optional[Union[str, Path]] = None,
        alias_dict_path: Optional[Union[str, Path]] = None,
        settings: Optional["Settings"] = None,
        stage2_min_score: Optional[float] = None,
        stage3_prefer_semantic: bool = False,
        nci_ontology: Optional[bool] = None,
    ):
        """
        Initialize the schema mapping engine.

        Args:
            input_path: Path to clinical data CSV/TSV file.
            schema: Optional bundled schema preset name (see
                ``config.SCHEMA_PRESETS``, e.g. ``"cbio"`` or ``"gdc"``). Selects
                a matched curated + alias + value dict set, so the alias dict is
                used as-is rather than auto-disabled. Any explicit
                ``*_dict_path`` arg overrides the corresponding preset entry.
                Defaults to ``"gdc"`` (the 736-field GDC schema); pass
                ``schema="cbio"`` for the 33-field cBioPortal schema, or
                ``None`` to use the bundled config defaults (also GDC) with no
                preset. Ignored when ``target_schema_path`` is supplied (a
                custom schema is not a preset, so the preset's bundled dicts
                are not glued on).
            top_k: Number of top matches to return. Defaults to ``5``. ``None``
                falls back to the resolved settings default (``settings.top_k``).
            mode: Execution mode ('auto' or 'manual'). Defaults to ``"manual"``.
            target_schema_path: Optional override for the curated schema CSV.
                If None, uses the bundled default (config.TARGET_SCHEMA_PATH) and
                the bundled alias / value dicts are used as-is. If overridden:
                  * matched sibling dicts are auto-discovered by naming
                    convention next to the schema — ``<stem>.csv`` picks up
                    ``<stem>.alias.csv`` and ``<stem>.values.json`` when present
                    (the alias is validated against the schema fields and
                    disabled if it shares none).
                  * absent a sibling (and absent ``alias_dict_path``) the alias
                    dict is disabled (it's keyed to the default schema).
                  * value dict is still loaded but filtered to the user schema's
                    fields; if no overlap, value matching is skipped.
            value_dict_path: Optional per-run override for the value dictionary
                JSON. Pass ``""`` to explicitly disable value matching. ``None``
                falls back to ``config.VALUE_DICT_PATH`` (env ``TARGET_ATTRS_ALLOWED_VALUES_JSON``
                or the bundled default). Replaces mutating ``config.VALUE_DICT_PATH``.
            alias_dict_path: Optional per-run override for the alias dictionary
                CSV. Pass ``""`` to disable alias matching. ``None`` uses the
                default behavior (bundled alias dict, auto-disabled when a custom
                ``target_schema_path`` is supplied).
            settings: Optional pre-resolved :class:`metaharmonizer.settings.Settings`
                snapshot. Defaults to the process-wide ``get_settings()``
                (resolves arg > env > project file > built-in default). Pass an
                explicit snapshot to override the matching thresholds for *this
                run only*, without touching a ``metaharmonizer.toml`` /
                ``pyproject.toml`` file or restarting the process — useful for
                threshold sweeps and per-dataset tuning::

                    from metaharmonizer.settings import Settings

                    # Start from env/file/defaults, then override two thresholds:
                    s = Settings.resolve(fuzzy_thresh=88, value_dict_thresh=0.9)
                    SchemaMapEngine("data.csv", settings=s)

                All SchemaMapper thresholds are read live from this object at
                match time — ``fuzzy_thresh``, ``numeric_thresh``,
                ``field_alias_thresh``, ``value_dict_thresh``,
                ``value_unique_cap``, ``value_percentage_thresh`` and
                ``llm_threshold`` (see :class:`Settings` for defaults). Use
                ``Settings.resolve(**overrides)`` rather than ``Settings(...)``
                so the un-overridden fields still pick up env vars and the
                project file.
            stage2_min_score: Minimum stage-2 top-1 score required for value
                matching to claim a column. A stage-2 matcher's result is
                accepted only if its top-1 score is at least
                ``max(settings.value_percentage_thresh, stage2_min_score)``;
                otherwise the next stage-2 matcher is tried, and if none
                qualifies stage 2 returns no match and the column falls
                through to stage 3. ``None`` (default) keeps the historical
                behavior: any stage-2 match (both matchers only return
                matches at or above ``value_percentage_thresh``, default 0.2)
                claims the column.
            stage3_prefer_semantic: When True, stage 3 evaluates the semantic
                and numeric matchers and prefers SEMANTIC unless numeric clears
                ``settings.numeric_thresh`` while semantic fails
                ``settings.field_alias_thresh``. Default ``False`` preserves the
                historical cascade, in which numeric runs first and early-stops
                on its own threshold so semantic is never consulted, and in
                which a below-threshold tie is broken by comparing a numeric
                score against a cosine similarity — quantities on different
                scales.

                Both flags exist because the stage a column is routed to, not
                the quality of any single matcher, is what source values
                change; see ``docs/values_effect_stage_ablation.md`` in the
                benchmark-data repo.
            nci_ontology: Enable stage 2's NCI EVS ontology matcher, which
                sends each column's unique values and its name to the live
                NCI EVS web API. ``False`` (the built-in default) creates no
                NCI client: stage 2 runs the local value dictionary only and
                schema mapping itself makes no web calls (source values never
                leave the machine). ``True`` opts in. ``None`` (default) uses
                ``settings.nci_ontology`` (env ``SM_NCI_ONTOLOGY``, project
                file key ``nci_ontology``; built-in default ``False``; it was
                ``True`` in releases up to 0.4.1). Independent of ``value_dict_path``:
                values can be on with the NCI matcher off.
        """
        from metaharmonizer.settings import get_settings
        self.settings = settings or get_settings()
        # Load data
        if input_path.endswith(".tsv"):
            self.df = pd.read_csv(input_path, sep="\t", dtype=str)
        else:
            self.df = pd.read_csv(input_path, sep=",", dtype=str)

        logger.info(f"[Load] df_shape={self.df.shape} first_cols={list(self.df.columns[:5])}")

        self.top_k = top_k if top_k is not None else self.settings.top_k
        self.mode = mode
        self.stage2_min_score = stage2_min_score
        self.stage3_prefer_semantic = stage3_prefer_semantic
        self.nci_ontology = (self.settings.nci_ontology if nci_ontology is None
                             else bool(nci_ontology))

        # A preset bundles a matched curated + alias + value set; explicit
        # *_dict_path args below override individual entries. ``schema=None``
        # selects no preset and falls back to the bundled config defaults (also
        # GDC). An explicit ``target_schema_path`` overrides the preset entirely
        # — a custom schema is not a preset, so the bundled alias/value dicts
        # (keyed to the preset's own schema) must not be glued onto it.
        preset = _config.resolve_schema_preset(schema) if schema is not None else None

        # Resolve dictionary paths (explicit arg > preset > convention/config).
        if target_schema_path is not None:
            self.target_schema_path = Path(target_schema_path)
            user_schema = True
            preset = None  # custom schema: don't inherit the preset's dicts
        elif preset is not None:
            self.target_schema_path = preset["target_schema_path"]
            user_schema = False
        else:  # schema=None: bundled config defaults (GDC)
            self.target_schema_path = _config.TARGET_SCHEMA_PATH
            user_schema = False
        # Alias precedence: explicit alias_dict_path > preset alias > convention
        # sibling (user schema) > config default (schema=None). "" is the
        # loader's explicit-disable sentinel. A convention-discovered alias is
        # validated against the schema in _load_dictionaries (mismatched sibling
        # -> warn + disable).
        self._alias_from_convention = False
        if alias_dict_path is not None:
            self.alias_dict_path = alias_dict_path
        elif preset is not None:
            self.alias_dict_path = preset["alias_dict_path"]
        elif user_schema:  # discover a sibling by convention, else disable
            sibling = _sibling_path(self.target_schema_path, ".alias.csv")
            if sibling.exists():
                self.alias_dict_path = sibling
                self._alias_from_convention = True
                logger.info(f"[Engine] Found sibling alias dict by convention: {sibling.name}")
            else:
                self.alias_dict_path = ""
        else:  # schema=None
            self.alias_dict_path = _config.ALIAS_DICT_PATH
        # Value dict: explicit arg ("" disables) > preset > convention sibling >
        # config default. ValueLoader filters to the active schema, so an
        # unrelated default contributes nothing rather than corrupting results.
        if value_dict_path is not None:
            self.value_dict_path = value_dict_path
        elif preset is not None:
            self.value_dict_path = preset["value_dict_path"]
        elif user_schema and _sibling_path(self.target_schema_path, ".values.json").exists():
            self.value_dict_path = _sibling_path(self.target_schema_path, ".values.json")
            logger.info(
                f"[Engine] Found sibling value dict by convention: {self.value_dict_path.name}"
            )
        else:
            self.value_dict_path = _config.VALUE_DICT_PATH

        # Setup output
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        base = os.path.basename(input_path)
        root, _ = os.path.splitext(base)
        self.output_file = os.path.join(OUTPUT_DIR, f"{root}.csv")

        # Load dictionaries
        self._load_dictionaries()

        # Initialize models
        self.dict_model = load_sentence_transformer_cached(FIELD_MODEL)

        # Initialize NCI client (only when the NCI EVS ontology matcher is on).
        # A schema with an ``ontology_root`` column names the NCIt root(s) for
        # each field; otherwise the built-in cBioPortal table is used and its
        # names are filtered to the schema.
        self.ontology_roots = _parse_ontology_roots(self.target_schema_df)
        self.ontology_roots_from_schema = self.ontology_roots is not None
        self.nci_client = (NCIClientSync(root_fields=self.ontology_roots)
                           if self.nci_ontology else None)
        logger.info(f"[Engine] NCI EVS ontology matcher: {'on' if self.nci_ontology else 'off'}")
        if self.nci_ontology:
            logger.warning(
                "[Engine] NCI EVS ontology matcher is ON: stage 2 sends each "
                "column's unique values and its name to the public NCI EVS API "
                "(api-evsrest.nci.nih.gov). Set nci_ontology=False or "
                "SM_NCI_ONTOLOGY=0 to keep source values on this machine.")

        # Initialize matchers
        self._init_matchers()

        # Lazy-loaded components
        self._numeric_embs = None
        self._std_numeric_embs = None
        self._std_numeric_fields = []
        self._std_field_embs = None
        self._col_values_cache = {}
        self._col_freq_cache: Dict[str, Dict[str, float]] = {}

        logger.info("SchemaMapEngine initialized")

    def _load_dictionaries(self):
        """Load all dictionaries."""
        # Standard dict
        (self.standard_fields,
        self.standard_fields_normed,
        self.normed_std_to_std,
        self.target_schema_df) = DictLoader.load_standard_dict(self.target_schema_path)

        # Alias dict (may be disabled or missing)
        (self.sources_to_fields,
        self.sources_keys,
        self.normed_source_to_source,
        self.has_alias_dict) = DictLoader.load_alias_dict(self.alias_dict_path)

        # Load full alias DataFrame for numeric matching (only if alias dict exists)
        if self.has_alias_dict:
            self.df_dict = pd.read_csv(self.alias_dict_path)
            self.df_num, self.numeric_sources = DictLoader.load_numeric_dict(self.df_dict)

            # Encode alias keys
            self.alias_embs = DictLoader.encode_fields(self.sources_keys)
        else:
            self.df_dict = None
            self.df_num = None
            self.numeric_sources = []
            self.alias_embs = None
            logger.warning("[Engine] Alias dictionary not available, alias-based matching will be skipped")

        # Validate a convention-discovered alias dict against the schema. An
        # explicit/preset alias is trusted as-is; a sibling found purely by name
        # might be stale or mismatched, so require its field_name set to overlap
        # the curated schema — otherwise disable it rather than feed bad aliases
        # into matching.
        if self._alias_from_convention and self.has_alias_dict:
            alias_fields = set(self.df_dict["field_name"].astype(str))
            if not (alias_fields & set(self.standard_fields)):
                logger.warning(
                    f"[Engine] Sibling alias dict {Path(self.alias_dict_path).name} shares no "
                    f"field_name with the schema ({len(self.standard_fields)} fields); "
                    f"disabling alias matching."
                )
                self.has_alias_dict = False
                self.df_dict = None
                self.df_num = None
                self.numeric_sources = []
                self.alias_embs = None

        # Load value dict (filtered to the effective curated schema fields)
        ValueLoader.load_value_dict(
            self,
            json_path=self.value_dict_path,
            allowed_fields=self.standard_fields,
        )

    def _init_matchers(self):
        """Initialize all matcher instances."""
        # Stage 1
        self.std_exact = StandardExactMatcher(self)
        self.std_fuzzy = StandardFuzzyMatcher(self)

        if self.has_alias_dict:
            self.alias_exact = AliasExactMatcher(self)
            self.alias_fuzzy = AliasFuzzyMatcher(self)
        else:
            self.alias_exact = None
            self.alias_fuzzy = None

        # Stage 2
        self.value_dict = ValueDictMatcher(self)
        self.ontology = OntologyMatcher(self) if self.nci_ontology else None

        # Stage 3
        self.numeric_combined = NumericCombinedMatcher(self)
        self.semantic_combined = SemanticCombinedMatcher(self)

        # Stage 4 - LLM (auto-initialized here only when mode == "auto").
        # LLMMatcher is imported lazily so that mode="manual" can run without
        # google.generativeai installed and still initialize LLM on demand.
        if self.mode == "auto":
            try:
                from .matchers.stage4_matchers import LLMMatcher
                self.llm = LLMMatcher(self)
                logger.info("[Engine] LLM matcher initialized for auto mode")
            except Exception as e:
                logger.warning(f"[Engine] Failed to initialize LLM matcher: {e}")
                self.llm = None
        else:
            self.llm = None

    def _ensure_numeric_index(self):
        """Lazy-build alias numeric embedding index on first use."""
        if self._numeric_embs is not None:
            return
        self.norm_numeric = [normalize(s) for s in self.numeric_sources]
        if not self.norm_numeric:
            self._numeric_embs = torch.empty(0)
            return
        self._numeric_embs = self.dict_model.encode(
            self.norm_numeric,
            convert_to_tensor=True
        )

    def _ensure_std_numeric_index(self):
        """Lazy-build standard numeric field embedding index."""
        if self._std_numeric_embs is not None:
            return
        std_numeric = self.target_schema_df[
            self.target_schema_df['is_numeric_field'] == 'yes'
        ]['field_name'].unique().tolist()
        if not std_numeric:
            self._std_numeric_fields = []
            self._std_numeric_embs = torch.empty(0)
            logger.warning("[NumericStd] No standard numeric fields found")
            return
        self._std_numeric_fields = std_numeric
        self._std_numeric_fields_normed = [normalize(f) for f in std_numeric]
        self._std_numeric_embs = self.dict_model.encode(
            self._std_numeric_fields_normed,
            convert_to_tensor=True
        )
        logger.info(f"[NumericStd] Indexed {len(std_numeric)} standard numeric fields")

    def _ensure_std_field_embs(self):
        """Lazy-build standard field embedding index."""
        if self._std_field_embs is not None:
            return
        self._std_field_embs = self.dict_model.encode(
            self.standard_fields_normed,
            convert_to_tensor=True
        )
        logger.info(f"[SemanticStd] Encoded {len(self.standard_fields)} standard fields")

    @lru_cache(maxsize=None)
    def is_col_numeric(self, col: str) -> bool:
        """Cached wrapper around is_numeric_column."""
        return is_numeric_column(self.df, col)

    @lru_cache(maxsize=None)
    def _enc(self, text: str):
        """Cached text encoding."""
        return self.dict_model.encode(text, convert_to_tensor=True)

    def unique_values(self, col: str, cap: Optional[int] = None) -> List[str]:
        """Get unique values from a column with caching."""
        if col not in self._col_values_cache:
            series = self.df[col].dropna().astype(str).apply(extract_valid_value)
            uniq, seen = [], set()
            for lst in series:
                for v in lst:
                    from .config import NOISE_VALUES
                    nv = normalize(v)
                    if nv and (nv not in NOISE_VALUES) and (nv not in seen):
                        seen.add(nv)
                        uniq.append(v)
            self._col_values_cache[col] = uniq

        vals = self._col_values_cache[col]
        return vals if (cap is None or cap >= len(vals)) else vals[:cap]

    def value_frequencies(self, col: str) -> Dict[str, float]:
        if col not in self._col_freq_cache:
            series = self.df[col].dropna().astype(str).apply(extract_valid_value)
            counts: Dict[str, int] = {}
            for lst in series:
                for v in lst:
                    nv = normalize(v)
                    if nv and nv not in NOISE_VALUES:
                        counts[v] = counts.get(v, 0) + 1
            total = sum(counts.values()) or 1
            self._col_freq_cache[col] = {v: c / total for v, c in counts.items()}
        return self._col_freq_cache[col]

    def format_matches_to_row(
        self,
        col: str,
        stage: str,
        detail: str,
        matches: List,
    ) -> Dict[str, Any]:
        """
        Format matches into a dictionary row for output.

        Args:
            col: Original column name
            stage: Stage identifier (e.g., "stage1")
            detail: Method name (e.g., "std_exact")
            matches: List of (field, score, source) tuples

        Returns:
            Dictionary row for DataFrame
        """
        row = {"query": col, "stage": stage, "method": detail}

        for i, (field, score, source) in enumerate(matches[:self.top_k], start=1):
            row[f"match{i}"] = field
            row[f"match{i}_score"] = round(score, 4)
            row[f"match{i}_source"] = source

        return row

    def _run_cascade(
        self,
        col: str,
        stage: str,
        strategies: List[MatchStrategy],
        min_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run a cascade of matching strategies.

        Cascade logic:
        - Try each strategy in order
        - If a strategy returns results with top1_score >= threshold, stop and return
        - If top1_score < threshold, continue to next strategy
        - Always keep the best result seen so far

        Args:
            col: Column name to match
            stage: Stage identifier
            strategies: List of matching strategies to try in order

        Returns:
            Formatted result dict with the best match found
        """
        best_result = None
        best_score = -1.0  # highest top-1 score across the strategies tried

        for strategy in strategies:
            matches = strategy.match_func(col)

            if not matches:
                continue

            # Format the result
            result = self.format_matches_to_row(
                col=col,
                stage=stage,
                detail=strategy.name,
                matches=matches[:self.top_k]
            )

            # Top-1 score of this strategy alone
            top1_score = matches[0][1] if matches else 0.0

            # Update best result if this is better
            if top1_score > best_score:
                best_result = result
                best_score = top1_score

            # Early stop if threshold is met. With min_score, a result must
            # also clear the gate here; otherwise any match at or above the
            # strategy threshold would return before the gate below is
            # reached.
            accept = strategy.threshold if min_score is None else max(strategy.threshold, min_score)
            if top1_score >= accept:
                logger.info(
                    f"[{stage}] '{col}' matched by {strategy.name} "
                    f"(score={top1_score:.3f} >= thresh={accept}), stopping cascade"
                )
                return best_result
            else:
                logger.info(
                    f"[{stage}] '{col}' matched by {strategy.name} "
                    f"(score={top1_score:.3f} < thresh={accept}), continuing cascade"
                )

        # Historically the best below-threshold result is still returned,
        # which lets a weak match claim the column and short-circuit every
        # later stage. With min_score the stage declines instead and the
        # column falls through.
        if min_score is not None and best_score < min_score:
            logger.info(
                f"[{stage}] '{col}' best score {best_score:.3f} < gate "
                f"{min_score}; declining so later stages can run"
            )
            return {}

        # Return best result found (even if below threshold)
        if best_result:
            logger.info(
                f"[{stage}] '{col}' cascade complete, returning best result "
                f"(score={best_score:.3f})"
            )
            return best_result

        return {}

    def stage1_match(self, col: str) -> Dict[str, Any]:
        """Stage 1: Dictionary matching cascade."""
        strategies = [
            MatchStrategy("std_exact", self.std_exact.match, threshold=1.0),
        ]

        # Add alias strategies only if alias dict exists
        if self.has_alias_dict and self.alias_exact:
            strategies.append(
                MatchStrategy("alias_exact", self.alias_exact.match, threshold=1.0)
            )

        strategies.append(
            MatchStrategy("std_fuzzy", self.std_fuzzy.match, threshold=self.settings.fuzzy_thresh / 100)
        )

        if self.has_alias_dict and self.alias_fuzzy:
            strategies.append(
                MatchStrategy("alias_fuzzy", self.alias_fuzzy.match, threshold=self.settings.fuzzy_thresh / 100)
            )

        return self._run_cascade(col, "stage1", strategies)

    def stage2_match(self, col: str) -> Dict[str, Any]:
        """Stage 2: Value matching cascade."""
        if self.is_col_numeric(col):
            return {}

        strategies = [
            MatchStrategy("value", self.value_dict.match, threshold=self.settings.value_percentage_thresh),
        ]
        if self.ontology is not None:
            strategies.append(MatchStrategy(
                "ontology", self.ontology.match, threshold=self.settings.value_percentage_thresh))
        return self._run_cascade(
            col, "stage2", strategies,
            min_score=self.stage2_min_score)

    def stage3_match(self, col: str) -> Dict[str, Any]:
        """Stage 3: Field matching with combined results."""
        if self.stage3_prefer_semantic:
            return self._stage3_prefer_semantic(col)

        strategies = [
            MatchStrategy("numeric", self.numeric_combined.match, threshold=self.settings.numeric_thresh),
            MatchStrategy("semantic", self.semantic_combined.match, threshold=self.settings.field_alias_thresh),
        ]

        return self._run_cascade(col, "stage3", strategies)

    def _stage3_prefer_semantic(self, col: str) -> Dict[str, Any]:
        """Stage 3 with the numeric matcher demoted to a fallback.

        Both matchers are evaluated, then one is chosen on its OWN threshold,
        never by comparing a numeric score with a cosine similarity. The
        numeric matcher is name-blind, so it is used only where it is
        confident and the semantic matcher is not.
        """
        sem = self.semantic_combined.match(col)
        num = self.numeric_combined.match(col)
        sem_top = sem[0][1] if sem else 0.0
        num_top = num[0][1] if num else 0.0

        sem_ok = bool(sem) and sem_top >= self.settings.field_alias_thresh
        num_ok = bool(num) and num_top >= self.settings.numeric_thresh

        if num_ok and not sem_ok:
            pick, name, score = num, "numeric", num_top
        elif sem:
            pick, name, score = sem, "semantic", sem_top
        elif num:
            pick, name, score = num, "numeric", num_top
        else:
            return {}

        logger.info(
            f"[stage3] '{col}' prefer-semantic picked {name} "
            f"(sem={sem_top:.3f}/{self.settings.field_alias_thresh}, "
            f"num={num_top:.3f}/{self.settings.numeric_thresh})"
        )
        return self.format_matches_to_row(
            col=col, stage="stage3", detail=name, matches=pick[:self.top_k])

    def stage4_match(self, col: str) -> Dict[str, Any]:
        """Stage 4: LLM matching."""
        if self.llm is None:
            return {}

        matches = self.llm.match(col)

        if not matches:
            return {}

        return self.format_matches_to_row(
            col=col,
            stage="stage4",
            detail="llm",
            matches=matches
        )

    def run_schema_mapping(self) -> pd.DataFrame:
        """
        Run schema mapping pipeline.

        Returns:
            DataFrame with mapping results
        """
        results = []

        for col in self.df.columns:
            # Check invalid
            # is_invalid = check_invalid(self.df, col)
            # if is_invalid:
            #     results.append({
            #         "query": col,
            #         "stage": "invalid",
            #         "method": is_invalid
            #     })
            #     continue

            # Stage 1: Dictionary matching
            t0 = time.perf_counter()
            row = self.stage1_match(col)
            if row:
                results.append(row)
                logger.info(f"[Stage1] '{col}' matched in {time.perf_counter() - t0:.2f}s")
                continue

            # Stage 2: Value matching
            t0 = time.perf_counter()
            row = self.stage2_match(col)
            if row:
                results.append(row)
                logger.info(f"[Stage2] '{col}' matched in {time.perf_counter() - t0:.2f}s")
                continue

            # Stage 3: Field matching
            t0 = time.perf_counter()
            row = self.stage3_match(col)
            if row:
                # Auto mode: check if LLM fallback should be triggered
                if self.mode == "auto" and self.llm and row.get('match1_score', 0) < self.settings.llm_threshold:
                    logger.info(
                        f"[Stage3] '{col}' low confidence "
                        f"({row.get('match1_score', 0):.3f} < {self.settings.llm_threshold}), "
                        f"trying LLM fallback"
                    )

                    # Try LLM fallback
                    t0_llm = time.perf_counter()
                    llm_row = self.stage4_match(col)

                    if llm_row and llm_row.get('match1_score', 0) > row.get('match1_score', 0):
                        logger.info(
                            f"[Stage4] '{col}' LLM improved: "
                            f"{row.get('match1_score', 0):.3f} → {llm_row.get('match1_score', 0):.3f}"
                        )
                        results.append(llm_row)
                    else:
                        logger.info(f"[Stage4] '{col}' keeping Stage2 result")
                        results.append(row)

                    logger.info(f"[Stage4] '{col}' in {time.perf_counter() - t0_llm:.2f}s")
                else:
                    results.append(row)

                logger.info(f"[Stage3] '{col}' matched in {time.perf_counter() - t0:.2f}s")
                continue

            # No match found - try LLM as last resort (auto mode only)
            if self.mode == "auto" and self.llm:
                logger.info(f"[NoMatch] '{col}' trying LLM as last resort")
                t0 = time.perf_counter()
                row = self.stage4_match(col)
                if row:
                    results.append(row)
                    logger.info(f"[Stage4] '{col}' matched in {time.perf_counter() - t0:.2f}s")
                    continue

            # Really no match found
            logger.warning(f"[NoMatch] '{col}' did not match any stage")

        df_out = pd.DataFrame(results)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        parts = [f"s3_{_model_short_name(FIELD_MODEL)}"]
        if self.mode == "auto":
            parts.append(f"s4_{_model_short_name(LLM_MODEL)}")
        parts += [self.mode, ts]
        out_file = self.output_file.replace(".csv", f"_{'_'.join(parts)}.csv")
        df_out.to_csv(out_file, index=False)
        logger.info(f"Saved results to {out_file}")

        return df_out

    def run_llm_on_file(
        self,
        input_csv: str,
        output_csv: str,
        stage_filter: Optional[List[str]] = None,
        merge_results: bool = False
    ) -> pd.DataFrame:
        """
        Run LLM on an existing results file (manual mode).

        Args:
            input_csv: Path to existing results CSV
            output_csv: Path to save LLM results
            stage_filter: Only re-match specific stages (e.g., ['stage2'])
            merge_results: If True, merge with original results

        Returns:
            DataFrame with LLM results (merged or standalone)
        """
        # Initialize LLM matcher if not already done (lazy import)
        if self.llm is None:
            try:
                from .matchers.stage4_matchers import LLMMatcher
                self.llm = LLMMatcher(self)
                logger.info("[Engine] LLM matcher initialized for manual mode")
            except Exception as e:
                logger.error(f"[Engine] Failed to initialize LLM matcher: {e}")
                return pd.DataFrame()

        # Load input file
        try:
            df_input = pd.read_csv(input_csv)
            logger.info(f"[Engine] Loaded {len(df_input)} rows from {input_csv}")
        except Exception as e:
            logger.error(f"[Engine] Failed to load input CSV: {e}")
            raise

        # Identify queries to re-match
        needs_rematching = pd.Series([True] * len(df_input))

        # Filter by confidence threshold
        if 'match1_score' in df_input.columns:
            needs_rematching &= (
                df_input['match1_score'].isna() |
                (df_input['match1_score'] < self.settings.llm_threshold)
            )

        # Filter by stage
        if stage_filter and 'stage' in df_input.columns:
            needs_rematching &= df_input['stage'].isin(stage_filter)

        queries_to_rematch = df_input[needs_rematching]['query'].tolist()

        logger.info(f"[Engine] Found {len(queries_to_rematch)} queries for LLM")
        logger.info(f"[Engine] Criteria: match1_score < {self.settings.llm_threshold}")
        if stage_filter:
            logger.info(f"[Engine] Stage filter: {stage_filter}")

        if len(queries_to_rematch) == 0:
            logger.info("[Engine] No queries need LLM")
            if merge_results:
                df_input.to_csv(output_csv, index=False)
                return df_input
            return pd.DataFrame()

        # Re-match queries
        results = []
        for idx, query in enumerate(queries_to_rematch, 1):
            logger.info(f"[Engine] LLM {idx}/{len(queries_to_rematch)}: '{query}'")

            row = self.stage4_match(query)
            if row:
                results.append(row)
            else:
                results.append({
                    'query': query,
                    'stage': 'stage4',
                    'method': 'llm_no_match'
                })

            # Rate limiting
            time.sleep(2.0)

        df_llm = pd.DataFrame(results)

        # Save or merge
        if merge_results:
            # Merge: replace original results with LLM results
            rematched_queries = set(df_llm['query'].tolist())
            df_keep = df_input[~df_input['query'].isin(rematched_queries)]
            df_merged = pd.concat([df_keep, df_llm], ignore_index=True)

            df_merged.to_csv(output_csv, index=False)
            logger.info(f"[Engine] Saved merged results ({len(df_merged)} rows) to {output_csv}")
            return df_merged
        else:
            # Save only LLM results
            df_llm.to_csv(output_csv, index=False)
            logger.info(f"[Engine] Saved LLM results ({len(df_llm)} rows) to {output_csv}")
            return df_llm
