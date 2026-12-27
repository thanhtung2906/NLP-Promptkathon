"""Shared Pydantic request/response schemas for IELTS Writing Analyzer."""

from typing import Literal
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    task_type: Literal["task1", "task2"] = "task2"
    prompt: str = Field("", description="IELTS Writing task prompt")
    prompt_image_url: str | None = Field(None, description="Optional uploaded prompt/chart image URL")
    essay: str = Field(..., min_length=20, description="Student essay text")
    scoring_mode: Literal["rule", "ml"] = "rule"


# --- Module 1: Lexical Resource ---

class RepeatedWordItem(BaseModel):
    word: str
    pos: str
    count: int
    suggestions: list[str] = []


class NgramItem(BaseModel):
    phrase: str
    count: int


class LexicalResult(BaseModel):
    word_count: int
    unique_words: int
    academic_word_count: int
    academic_word_ratio: float
    academic_words_found: list[str]
    ttr: float
    mtld: float
    mattr: float = 0.0
    hdd: float = 0.0
    vocabulary_diversity: float
    advanced_word_count: int
    advanced_words_found: list[str]
    repeated_words: list[RepeatedWordItem]
    top_collocations: list[NgramItem]
    tfidf_keywords: list[str]
    feedback: list[str]


# --- Module 2: Grammatical Range and Accuracy ---

class GrammarErrorItem(BaseModel):
    category: str
    message: str
    sentence: str
    sentence_index: int
    start_char: int
    end_char: int
    error_text: str
    suggestion: str
    source: Literal["rule_based", "languagetool"] = "rule_based"


class GrammarResult(BaseModel):
    total_errors: int
    error_rate_per_100_words: float
    errors_by_category: dict[str, int]
    errors: list[GrammarErrorItem]
    feedback: list[str]


# --- Module 3: Syntactic Complexity ---

class SyntaxResult(BaseModel):
    total_sentences: int
    avg_sentence_length: float
    simple_count: int
    compound_count: int
    complex_count: int
    simple_ratio: float
    compound_ratio: float
    complex_ratio: float
    subordinate_clause_count: int
    passive_voice_count: int
    passive_voice_ratio: float
    structure_diversity: float
    t_unit_count: int = 0
    clause_count: int = 0
    mlt: float = 0.0
    mlc: float = 0.0
    clauses_per_t_unit: float = 0.0
    dependent_clauses_per_clause: float = 0.0
    subordination_index: float = 0.0
    feedback: list[str]


# --- Module 4: Coherence and Cohesion ---

class SentencePairSimilarity(BaseModel):
    sent_a_index: int
    sent_b_index: int
    similarity: float


class CoherenceAlert(BaseModel):
    alert_type: Literal["repetition", "topic_shift", "low_linking", "short_paragraphs"]
    sentence_indices: list[int]
    message: str


class CoherenceResult(BaseModel):
    paragraph_count: int
    paragraph_roles: list[str] = []
    linking_word_count: int
    linking_words_by_category: dict[str, list[str]]
    avg_adjacent_similarity: float
    intra_paragraph_similarity: float = 0.0
    logical_flow_score: float = 0.0
    coherence_subscores: dict[str, float] = {}
    adjacent_similarities: list[SentencePairSimilarity]
    alerts: list[CoherenceAlert]
    embedding_method: str
    feedback: list[str]


# --- Module 5: Task Response ---

class TaskResponseResult(BaseModel):
    prompt_essay_similarity: float
    keyword_coverage_ratio: float
    prompt_keywords: list[str]
    covered_keywords: list[str]
    missing_keywords: list[str]
    min_word_target: int
    meets_word_count: bool
    has_thesis_signal: bool
    has_supporting_examples: bool
    paragraph_relevances: list[float]
    off_topic_warning: bool
    prompt_category: str = "general"
    task_specific_signals: dict[str, bool] = {}
    embedding_method: str
    feedback: list[str]


# --- Module 6: Band Prediction ---

class CriterionScores(BaseModel):
    task_response: float
    coherence_cohesion: float
    lexical_resource: float
    grammatical_range: float
    overall: float


class BandPredictionResult(BaseModel):
    scores: CriterionScores
    scoring_mode: str
    model_version: str = "rule-v1"
    ml_available: bool
    disclaimer: str = (
        "Estimated score for learning purposes only; not an official IELTS exam score."
    )
    summary_feedback: list[str]


# --- Full Response ---

class AnalyzeResponse(BaseModel):
    task_type: Literal["task1", "task2"]
    lexical: LexicalResult
    grammar: GrammarResult
    syntax: SyntaxResult
    coherence: CoherenceResult
    task_response: TaskResponseResult
    band_prediction: BandPredictionResult
