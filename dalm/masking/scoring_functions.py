"""Word-importance scoring for selective masking.

Each scorer exposes ``score_sequence(words) -> list[float]`` returning one weight
per word. The data collator later samples the words to mask proportionally to
these weights.

Strategies
----------
tfidf         : topic weighting  s(t,d) = tf_{d,t} * idf(t)          (Tf-Idf)
idf           : inverse document frequency only
metadiscourse : genre weighting  (df/N) * (df/tf) * (1 - std(tfd)/max(tfd))
term          : binary weight from an external legal-term list
random        : uniform weights  (== whole-word random masking)

Adapted from legal-masking (ICAIL 2025), cleaned up and with `random` added.
"""
import json
import logging
import os
from string import punctuation

from tqdm import tqdm

logger = logging.getLogger(__name__)

_EXTRA_PUNCT = set("—…“”’–")


class ScoringFunction:
    def __init__(self, epsilon: float = 1e-5, load_from_cache_file: bool = True):
        import nltk.corpus

        self.epsilon = epsilon
        self.load_from_cache_file = load_from_cache_file
        self.stop_words = (
            set(nltk.corpus.stopwords.words("english")) | set(punctuation) | _EXTRA_PUNCT
        )

    @staticmethod
    def normalize(lst):
        total = sum(lst)
        if total <= 0:
            return [1.0 / len(lst)] * len(lst) if lst else lst
        return [w / total for w in lst]

    def score_sequence(self, words, normalize: bool = True):
        raise NotImplementedError


def _identity_analyzer(x):
    return x


# --------------------------------------------------------------------------- #
# random
# --------------------------------------------------------------------------- #
class RandomScoring(ScoringFunction):
    """Uniform weights -> reproduces whole-word random masking."""

    def __init__(self, docs=None, epsilon: float = 1e-5, cache_file_prefix=None,
                 load_from_cache_file: bool = True):
        super().__init__(epsilon, load_from_cache_file)

    def score_sequence(self, words, normalize: bool = True):
        weights = [1.0 for _ in words]
        return self.normalize(weights) if normalize else weights


# --------------------------------------------------------------------------- #
# tf-idf / idf
# --------------------------------------------------------------------------- #
class TfIdfScoring(ScoringFunction):
    def __init__(self, docs, epsilon: float = 1e-5, cache_file_prefix=None,
                 load_from_cache_file: bool = True):
        super().__init__(epsilon, load_from_cache_file)
        self.cache_file_tfidf = (
            cache_file_prefix + "-tfidf.pkl" if cache_file_prefix else None
        )
        self.tfidf = None
        self._fit_or_load_tfidf(docs)

    def _fit_or_load_tfidf(self, docs):
        from joblib import dump, load
        from sklearn.feature_extraction.text import TfidfVectorizer

        if (
            self.load_from_cache_file
            and self.cache_file_tfidf
            and os.path.exists(self.cache_file_tfidf)
        ):
            logger.info("Loading cached Tf-Idf from %s", self.cache_file_tfidf)
            self.tfidf = load(self.cache_file_tfidf)
        else:
            logger.info("Fitting Tf-Idf")
            self.tfidf = TfidfVectorizer(analyzer=_identity_analyzer)
            self.tfidf.fit(docs)
            if self.cache_file_tfidf:
                dump(self.tfidf, self.cache_file_tfidf)
                logger.info("Cached Tf-Idf to %s", self.cache_file_tfidf)
        logger.info("Tf-Idf vocabulary size: %d", len(self.tfidf.get_feature_names_out()))

    def score_sequence(self, words, normalize: bool = True):
        scores = self.tfidf.transform([words]).toarray()[0]
        idx = [self.tfidf.vocabulary_.get(w) for w in words]
        weights = [scores[i] if i is not None else self.epsilon for i in idx]
        return self.normalize(weights) if normalize else weights


class IdfScoring(TfIdfScoring):
    def __init__(self, docs, epsilon: float = 1e-5, cache_file_prefix=None,
                 load_from_cache_file: bool = True):
        super().__init__(docs, epsilon, cache_file_prefix, load_from_cache_file)
        self.word2score = {
            k: v
            for k, v in zip(self.tfidf.get_feature_names_out(), self.tfidf.idf_)
            if v > 0
        }

    def score_sequence(self, words, normalize: bool = True):
        weights = [self.word2score.get(w, self.epsilon) for w in words]
        return self.normalize(weights) if normalize else weights


# --------------------------------------------------------------------------- #
# meta-discourse (genre)
# --------------------------------------------------------------------------- #
class MetaDiscourseScoring(ScoringFunction):
    def __init__(self, docs, epsilon: float = 1e-5, phrase_delimiter: str = "ĊĊ",
                 cache_file_prefix=None, load_from_cache_file: bool = True):
        super().__init__(epsilon, load_from_cache_file)
        self.phrase_delimiter = phrase_delimiter
        self.cache_file_word2score = (
            cache_file_prefix + "-metadiscourse.json" if cache_file_prefix else None
        )
        self.cache_file_phrasemodel = (
            cache_file_prefix + "-phrasemodel.pkl" if cache_file_prefix else None
        )
        self.word2score = None
        self.phrase_model = None

        need_docs = (
            not self.load_from_cache_file
            or not self.cache_file_phrasemodel
            or not os.path.exists(self.cache_file_phrasemodel)
        )
        if need_docs:
            logger.info("Materialising documents for phrase model (may be slow)")
            docs = list(docs)

        self._fit_or_load_phrasemodel(docs)
        self._fit_or_load_word2score(docs)

    def _fit_or_load_phrasemodel(self, docs):
        from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phrases

        if (
            self.load_from_cache_file
            and self.cache_file_phrasemodel
            and os.path.exists(self.cache_file_phrasemodel)
        ):
            logger.info("Loading cached phrase model from %s", self.cache_file_phrasemodel)
            self.phrase_model = Phrases.load(self.cache_file_phrasemodel)
        else:
            logger.info("Fitting phrase model")
            self.phrase_model = Phrases(
                docs,
                min_count=5,
                threshold=0.5,
                delimiter=self.phrase_delimiter,
                connector_words=ENGLISH_CONNECTOR_WORDS,
                scoring="npmi",
            )
            if self.cache_file_phrasemodel:
                self.phrase_model.save(self.cache_file_phrasemodel)
                logger.info("Cached phrase model to %s", self.cache_file_phrasemodel)

    def _fit_or_load_word2score(self, docs):
        if (
            self.load_from_cache_file
            and self.cache_file_word2score
            and os.path.exists(self.cache_file_word2score)
        ):
            logger.info("Loading cached meta-discourse weights from %s", self.cache_file_word2score)
            with open(self.cache_file_word2score) as f:
                self.word2score = json.load(f)
        else:
            self._compute_word2score(docs)

    def _compute_word2score(self, docs):
        import statistics

        docs_phrase = self.phrase_model[docs]
        df, tfd, tf = self._df_tf(docs_phrase)

        logger.info("Computing meta-discourse score")
        self.word2score = {}
        n_docs = max(self._n_docs, 1)
        for t in tqdm(tf, desc="score"):
            if t.lower() in self.stop_words:
                continue
            occ = tfd[t]
            if len(occ) == 1:
                occ = occ + occ  # variance needs >= 2 points
            self.word2score[t] = (
                (df[t] / n_docs)
                * (df[t] / tf[t])
                * (1 - statistics.stdev(occ) / max(occ))
            )

        if self.cache_file_word2score:
            with open(self.cache_file_word2score, "w") as f:
                json.dump(self.word2score, f)
            logger.info("Cached meta-discourse weights to %s", self.cache_file_word2score)

    def _df_tf(self, corpus):
        df, tfd = {}, {}
        self._n_docs = 0
        for d in tqdm(corpus, desc="df/tf"):
            self._n_docs += 1
            counts = {}
            for t in d:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                df[t] = df.get(t, 0) + 1
                tfd.setdefault(t, []).append(c)
        tf = {t: sum(v) for t, v in tfd.items()}
        return df, tfd, tf

    def score_sequence(self, words, normalize: bool = True):
        phrases = self.phrase_model[words]
        merged = [(t, self.word2score.get(t, self.epsilon)) for t in phrases]
        weights = []
        for t, s in merged:
            weights += [s] * len(t.split(self.phrase_delimiter))
        return self.normalize(weights) if normalize else weights


# --------------------------------------------------------------------------- #
# term list
# --------------------------------------------------------------------------- #
class TermScoring(ScoringFunction):
    def __init__(self, docs=None, term_path=None, epsilon: float = 1e-5, **kwargs):
        super().__init__(epsilon=epsilon, load_from_cache_file=False)
        if term_path is None:
            raise ValueError("TermScoring requires term_path")
        with open(term_path) as f:
            terms = [l.strip() for l in f if l.strip()]
        self.word2score = {
            w.strip().lower(): 1.0
            for term in terms
            for w in term.split(" ")
            if w and w not in self.stop_words
        }

    def score_sequence(self, words, normalize: bool = True):
        weights = [self.word2score.get(w, self.epsilon) for w in words]
        return self.normalize(weights) if normalize else weights


MASKING_STRATEGIES = {
    "default": None,          # handled by the plain whole-word collator
    "random": RandomScoring,
    "tfidf": TfIdfScoring,
    "idf": IdfScoring,
    "metadiscourse": MetaDiscourseScoring,
    "term": TermScoring,
}
