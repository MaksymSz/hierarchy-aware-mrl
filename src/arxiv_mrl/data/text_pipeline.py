"""Composable TextPipeline producing multiple named text views.

Each *TextStep* is a named transformation that can be stateful (fitted on train
only) or stateless.  The :class:`TextPipeline` chains steps and produces
multiple *views* (``raw``, ``neural``, ``sparse``, ``sparse_stem``,
``sparse_ngrams``) that are persisted as parquet columns.

Stateful steps (vocabulary-derived domain stop words, phrase model) are fitted
via :meth:`TextPipeline.fit` on the *train* token lists only.

This module depends on:
* :mod:`arxiv_mrl.data.tokenization` — base tokenizer.
* ``nltk`` — English stop words, POS tagger, WordNet lemmatiser.
* ``gensim`` — phrase detection (``Phrases`` model).
* ``snowballstemmer`` — Snowball stemmer (no NLTK dependency).
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Optional heavy imports (graceful degradation for tests)

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer
    from nltk import pos_tag

    _HAS_NLTK = True
except ImportError:  # pragma: no cover
    _HAS_NLTK = False

try:
    from nltk.stem.snowball import SnowballStemmer as _SnowballStemmer

    _HAS_SNOWBALL = True
except ImportError:  # pragma: no cover
    _HAS_SNOWBALL = False

try:
    from gensim.models.phrases import Phrases, ENGLISH_CONNECTOR_WORDS

    _HAS_GENSIM = True
except ImportError:  # pragma: no cover
    _HAS_GENSIM = False


# NLTK data download helper


def _ensure_nltk_data() -> None:
    """Download required NLTK corpora if not already present."""
    if not _HAS_NLTK:
        return
    for pkg in ("stopwords", "wordnet", "averaged_perceptron_tagger",
                "averaged_perceptron_tagger_eng", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}" if pkg not in ("averaged_perceptron_tagger",
                                                             "averaged_perceptron_tagger_eng")
                           else f"taggers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:  # pragma: no cover
                pass


# WordNet POS mapping helper (the key point: lemmatiser needs POS)

def _wn_pos(tag: str) -> str:
    """Map Penn Treebank POS tag to WordNet POS constant."""
    if not _HAS_NLTK:
        return "n"
    if tag.startswith("J"):
        return str(wordnet.ADJ)
    if tag.startswith("V"):
        return str(wordnet.VERB)
    if tag.startswith("R"):
        return str(wordnet.ADV)
    return str(wordnet.NOUN)  # default


# Abstract base step


class TextStep(ABC):
    """A single named step in the text pipeline.

    Stateless steps implement only :meth:`transform`.
    Stateful steps also implement :meth:`fit`.
    """

    name: str

    @property
    def is_stateful(self) -> bool:
        """True if this step must be fitted on train before transforming."""
        return False

    def fit(self, token_lists: list[list[str]]) -> None:
        """Fit the step on training token lists.  No-op for stateless steps."""

    @abstractmethod
    def transform(self, tokens: list[str]) -> list[str]:
        """Transform a single token list and return the result."""


# Concrete steps

class LowercaseStep(TextStep):
    name = "lowercase"

    def transform(self, tokens: list[str]) -> list[str]:
        return [t.lower() for t in tokens]


class RemovePunctStep(TextStep):
    name = "remove_punct"

    _KEEP_RE = re.compile(r"[A-Za-z0-9]|^<(?:math|url|email|arxiv|doi|num)>$")

    def transform(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if self._KEEP_RE.search(t)]


class RemoveStopwordsStep(TextStep):
    """Remove stop words using the NLTK English set plus custom extras and
    optionally domain-derived stop words (fitted on train)."""

    name = "remove_stopwords"

    def __init__(
        self,
        base: str = "nltk_english",
        extra: list[str] | None = None,
        domain_df_threshold: float = 0.30,
    ) -> None:
        self._base = base
        self._extra = set(extra or [])
        self._domain_df_threshold = domain_df_threshold
        self._static_stopwords: frozenset[str] = frozenset()
        self._domain_stopwords: frozenset[str] = frozenset()

    @property
    def is_stateful(self) -> bool:
        return True

    def _load_static(self) -> None:
        if self._static_stopwords:
            return
        if _HAS_NLTK and self._base == "nltk_english":
            _ensure_nltk_data()
            try:
                sw = set(nltk_stopwords.words("english"))
            except Exception:
                sw = set()
        else:
            sw = set()
        self._static_stopwords = frozenset(sw | self._extra)

    def fit(self, token_lists: list[list[str]]) -> None:
        """Derive domain stop words from document frequency on train."""
        self._load_static()
        n_docs = len(token_lists)
        if n_docs == 0:
            self._domain_stopwords = frozenset()
            return
        doc_freq: Counter[str] = Counter(
            tok for tl in token_lists for tok in set(tl)
        )
        threshold = self._domain_df_threshold * n_docs
        self._domain_stopwords = frozenset(
            tok for tok, df in doc_freq.items() if df >= threshold
        )
        logger.info(
            "Derived %d domain stop words (df >= %.0f%% of %d docs)",
            len(self._domain_stopwords),
            self._domain_df_threshold * 100,
            n_docs,
        )

    def transform(self, tokens: list[str]) -> list[str]:
        self._load_static()
        sw = self._static_stopwords | self._domain_stopwords
        return [t for t in tokens if t.lower() not in sw]

    def get_domain_stopwords(self) -> frozenset[str]:
        return self._domain_stopwords

    def save_domain_stopwords(self, path: Path) -> None:
        """Persist domain stop words to a text file for inspection."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            fh.write("\n".join(sorted(self._domain_stopwords)))
        logger.info("Domain stop words saved to %s (%d words)", path, len(self._domain_stopwords))


class ExpandAbbreviationsStep(TextStep):
    """Expand scientific abbreviations using a dictionary."""

    name = "expand_abbreviations"

    def __init__(self, abbreviation_map: dict[str, str] | None = None) -> None:
        self._map = {k.lower(): v for k, v in (abbreviation_map or {}).items()}

    def transform(self, tokens: list[str]) -> list[str]:
        result: list[str] = []
        for tok in tokens:
            expanded = self._map.get(tok.lower())
            if expanded:
                result.extend(expanded.split())
            else:
                result.append(tok)
        return result


class StemPorterStep(TextStep):
    name = "stem_porter"

    def __init__(self) -> None:
        if _HAS_NLTK:
            from nltk.stem import PorterStemmer

            self._stemmer: Any = PorterStemmer()
        else:
            self._stemmer = None

    def transform(self, tokens: list[str]) -> list[str]:
        if self._stemmer is None:
            return tokens
        return [self._stemmer.stem(t) for t in tokens]


class StemSnowballStep(TextStep):
    name = "stem_snowball"

    def __init__(self, language: str = "english") -> None:
        if _HAS_SNOWBALL:
            self._stemmer: Any = _SnowballStemmer(language)
        else:
            self._stemmer = None

    def transform(self, tokens: list[str]) -> list[str]:
        if self._stemmer is None:
            return tokens
        return [self._stemmer.stem(t) for t in tokens]


class LemmatizePOSStep(TextStep):
    """WordNet lemmatiser with Penn-to-WordNet POS mapping.

    Without POS, NLTK treats everything as a noun: ``running`` stays
    ``running`` instead of being lemmatised to ``run``.  This step uses
    ``nltk.pos_tag`` to get the correct POS first.
    """

    name = "lemmatize_pos"

    def __init__(self) -> None:
        if _HAS_NLTK:
            _ensure_nltk_data()
            self._lemmatiser: Any = WordNetLemmatizer()
        else:
            self._lemmatiser = None

    def transform(self, tokens: list[str]) -> list[str]:
        if self._lemmatiser is None or not tokens:
            return tokens
        tagged = pos_tag(tokens)
        return [
            self._lemmatiser.lemmatize(tok, pos=_wn_pos(tag))
            for tok, tag in tagged
        ]


class PhrasesStep(TextStep):
    """Gensim-based collocation/phrase detection fitted on train.

    Replaces co-occurring token pairs with underscore-joined bigrams,
    e.g. ``["neural", "network"]`` → ``["neural_network"]``.
    """

    name = "phrases"

    def __init__(self, min_count: int = 5, threshold: float = 10.0) -> None:
        self._min_count = min_count
        self._threshold = threshold
        self._model: Any = None

    @property
    def is_stateful(self) -> bool:
        return True

    def fit(self, token_lists: list[list[str]]) -> None:
        if not _HAS_GENSIM:
            logger.warning("gensim not installed; PhrasesStep is a no-op")
            return
        self._model = Phrases(
            token_lists,
            min_count=self._min_count,
            threshold=self._threshold,
            connector_words=ENGLISH_CONNECTOR_WORDS,
        )
        logger.info("Phrase model fitted on %d documents", len(token_lists))

    def transform(self, tokens: list[str]) -> list[str]:
        if self._model is None:
            return tokens
        return list(self._model[tokens])


class SpellingCorrectionStep(TextStep):
    """Disabled spelling-correction stub.

    Scientific vocabulary (``Hamiltonian``, ``ResNet``, gene names) is
    out-of-dictionary and would be corrupted by a generic corrector.
    This step is intentionally *disabled* and exists only to document the
    decision.  See the project report for the measured impact.
    """

    name = "spelling_correction"

    def transform(self, tokens: list[str]) -> list[str]:
        # No-op: spelling correction is disabled by design.
        return tokens


# Step registry

_STEP_REGISTRY: dict[str, type[TextStep]] = {
    "lowercase": LowercaseStep,
    "remove_punct": RemovePunctStep,
    "remove_stopwords": RemoveStopwordsStep,
    "expand_abbreviations": ExpandAbbreviationsStep,
    "stem_porter": StemPorterStep,
    "stem_snowball": StemSnowballStep,
    "lemmatize_pos": LemmatizePOSStep,
    "phrases": PhrasesStep,
    "spelling_correction": SpellingCorrectionStep,
}


def _build_step(name: str, step_configs: dict[str, Any], full_cfg: dict[str, Any]) -> TextStep:
    """Build a step instance from its name + optional per-step config."""
    cls = _STEP_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown TextStep: {name!r}. Available: {sorted(_STEP_REGISTRY)}")

    if name == "remove_stopwords":
        sw_cfg = full_cfg.get("stopwords", {})
        return RemoveStopwordsStep(
            base=sw_cfg.get("base", "nltk_english"),
            extra=sw_cfg.get("extra", []),
            domain_df_threshold=float(sw_cfg.get("domain_df_threshold", 0.30)),
        )
    if name == "expand_abbreviations":
        abbrev_path = full_cfg.get("abbreviation_expansion")
        abbrev_map: dict[str, str] = {}
        if abbrev_path:
            p = Path(abbrev_path)
            if p.exists():
                with p.open(encoding="utf-8") as fh:
                    raw = json.load(fh)
                abbrev_map = {k: v for k, v in raw.items() if not k.startswith("_")}
        return ExpandAbbreviationsStep(abbreviation_map=abbrev_map)

    return cls()


# TextPipeline

@dataclass
class ViewSpec:
    name: str
    steps: list[str]


class TextPipeline:
    """Composable pipeline of :class:`TextStep`s producing multiple text views.

    Views are defined in ``configs/preprocessing.yaml`` under the ``views:``
    key.  Each view is a named list of step names applied sequentially after
    base tokenization.

    Stateful steps (stop-word derivation, phrase models) are fitted once on
    the *train* token lists and frozen before transforming val/test.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        views_raw: dict[str, list[str]] = config.get("views", {})
        self._views: list[ViewSpec] = [
            ViewSpec(name=k, steps=list(v)) for k, v in views_raw.items()
        ]
        # Build unique steps needed across all views
        all_step_names: set[str] = set()
        for v in self._views:
            all_step_names.update(v.steps)

        step_cfgs: dict[str, Any] = config.get("step_configs", {})
        self._steps: dict[str, TextStep] = {
            name: _build_step(name, step_cfgs.get(name, {}), config)
            for name in all_step_names
        }

    # Fit (train only)

    def fit(self, train_token_lists: list[list[str]]) -> "TextPipeline":
        """Fit all stateful steps on train token lists.

        Each view's steps are applied in sequence to build the intermediate
        representations on which later stateful steps are fitted.
        """

        for view in self._views:
            current: list[list[str]] = list(train_token_lists)
            for step_name in view.steps:
                step = self._steps[step_name]
                if step.is_stateful:
                    step.fit(current)
                current = [step.transform(tl) for tl in current]
        return self

    # Transform

    def transform_one(self, tokens: list[str]) -> dict[str, list[str]]:
        """Apply all views to a single token list.

        Returns a dict ``{view_name: token_list}``.
        """
        results: dict[str, list[str]] = {}
        for view in self._views:
            current = list(tokens)
            for step_name in view.steps:
                current = self._steps[step_name].transform(current)
            results[view.name] = current
        return results

    def transform_batch(
        self, token_lists: list[list[str]]
    ) -> dict[str, list[list[str]]]:
        """Apply all views to a batch of token lists.

        Returns a dict ``{view_name: [token_list_0, token_list_1, ...]}``.
        """
        # Initialise with copies
        batch: dict[str, list[list[str]]] = {
            v.name: [list(tl) for tl in token_lists] for v in self._views
        }
        for view in self._views:
            current_batch = batch[view.name]
            for step_name in view.steps:
                step = self._steps[step_name]
                current_batch = [step.transform(tl) for tl in current_batch]
            batch[view.name] = current_batch
        return batch

    # Persistence helpers

    def save_domain_stopwords(self, output_dir: Path) -> None:
        """Write domain stop words for the ``remove_stopwords`` step."""
        step = self._steps.get("remove_stopwords")
        if isinstance(step, RemoveStopwordsStep):
            step.save_domain_stopwords(output_dir / "stopwords_domain.txt")

    def views_report(
        self,
        val_token_lists: list[list[str]],
        train_vocab: set[str] | None = None,
        *,
        vocab: set[str] | None = None,
    ) -> dict[str, Any]:
        """Compute per-view statistics for ``views_report.json``.

        Args:
            val_token_lists: Token lists from val (or any split to evaluate OOV on).
            train_vocab: Set of tokens seen in train (for OOV rate).  ``vocab``
                is an alias accepted for backwards compatibility.
        """
        effective_vocab = train_vocab if train_vocab is not None else (vocab or set())

        val_batch = self.transform_batch(val_token_lists)
        report: dict[str, Any] = {}
        for view_name, token_lists in val_batch.items():
            view_vocab: set[str] = set()
            lengths: list[int] = []
            oov_counts: list[int] = []
            for tl in token_lists:
                lengths.append(len(tl))
                oov = sum(1 for t in tl if t not in effective_vocab)
                oov_counts.append(oov)
                view_vocab.update(tl)
            n = len(token_lists)
            report[view_name] = {
                "vocab_size": len(view_vocab),
                "mean_length": sum(lengths) / max(n, 1),
                "oov_rate": sum(oov_counts) / max(sum(lengths), 1),
            }
        return report



# Config loading helper

def load_text_pipeline(config: dict[str, Any]) -> TextPipeline:
    """Build a :class:`TextPipeline` from the full preprocessing config dict."""
    return TextPipeline(config)
