"""Module 2: Rule-based Grammatical Range & Accuracy checker using spaCy POS + dependency parsing."""

from collections import Counter
import re
from spacy.tokens import Span, Token

from backend.nlp.preprocess import PreprocessedEssay
from backend.schemas import GrammarErrorItem, GrammarResult

# Common uncountable / mass nouns that should not trigger missing-article or singular/plural warnings.
UNCOUNTABLE_NOUNS = {
    "advice", "air", "art", "behavior", "behaviour", "bread", "coffee", "data",
    "education", "employment", "energy", "entertainment", "environment", "equipment",
    "evidence", "experience", "feedback", "food", "freedom", "furniture", "happiness",
    "health", "help", "homework", "housing", "information", "knowledge", "leisure",
    "literature", "love", "luck", "money", "music", "nature", "news", "noise",
    "patience", "peace", "pollution", "poverty", "power", "progress", "research",
    "respect", "rice", "safety", "science", "sleep", "society", "software", "space",
    "stress", "success", "sugar", "support", "tea", "technology", "time", "traffic",
    "training", "transport", "transportation", "travel", "truth", "violence", "water",
    "wealth", "weather", "work", "youth",
}

# Phonetic overrides for a/an checks.
AN_EXCEPTIONS_PREFIX = ("honest", "honor", "honour", "hour", "heir")
A_EXCEPTIONS_PREFIX = (
    "uni", "use", "usu", "eur", "one", "once", "ufo", "uk", "usa", "utensil", "ubiquit",
)
AN_ACRONYMS = {"mba", "mri", "faq", "fbi", "hr", "html", "http", "it", "mp3", "ngo", "npc", "sms", "sql", "xray"}

PLURAL_QUANTIFIERS = {
    "many", "several", "few", "various", "multiple", "both", "numerous",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "these", "those",
}
SINGULAR_QUANTIFIERS = {"each", "every"}

PAST_TIME_WORDS = {"yesterday", "ago"}
PAST_TIME_PHRASES = (
    re.compile(r"\blast\s+(?:year|month|week|night|decade|century|monday|tuesday|wednesday|thursday|friday|saturday|sunday|summer|winter|spring|autumn|fall)\b", re.I),
    re.compile(r"\bin\s+(?:19\d{2}|20[0-1]\d|202[0-5])\b"),
)

# Common IELTS preposition / collocation errors: (compiled regex, suggestion, message).
PREPOSITION_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bdiscuss(?:es|ed|ing)?\s+about\b", re.I), "discuss", "'discuss' is transitive and does not take 'about'."),
    (re.compile(r"\bemphasiz(?:e|es|ed|ing)\s+on\b", re.I), "emphasize", "'emphasize' does not take 'on'."),
    (re.compile(r"\bstress(?:es|ed|ing)?\s+on\b", re.I), "stress", "'stress' as a verb does not take 'on'."),
    (re.compile(r"\bmention(?:s|ed|ing)?\s+about\b", re.I), "mention", "'mention' does not take 'about'."),
    (re.compile(r"\bexplain(?:s|ed|ing)?\s+about\b", re.I), "explain", "'explain' does not take 'about'."),
    (re.compile(r"\bcompris(?:e|es|ed|ing)\s+of\b", re.I), "comprise", "'comprise' already means 'consist of'."),
    (re.compile(r"\bdepend(?:s|ed|ing)?\s+(?:in|of)\b", re.I), "depend on", "Use 'depend on' instead of 'depend in/of'."),
    (re.compile(r"\binterested\s+on\b", re.I), "interested in", "Use 'interested in' instead of 'interested on'."),
    (re.compile(r"\bgood\s+in\b", re.I), "good at", "Use 'good at' for skills or subjects."),
    (re.compile(r"\bmarried\s+with\b", re.I), "married to", "Use 'married to' when referring to a spouse."),
    (re.compile(r"\barriv(?:e|es|ed|ing)\s+to\b", re.I), "arrive at / arrive in", "Use 'arrive at' (a place) or 'arrive in' (a city/country)."),
    (re.compile(r"\bdifferent\s+than\b", re.I), "different from", "In formal IELTS writing, prefer 'different from'."),
    (re.compile(r"\bconsist(?:s|ed|ing)?\s+with\b", re.I), "consist of", "Use 'consist of' for components."),
    (re.compile(r"\bafraid\s+from\b", re.I), "afraid of", "Use 'afraid of' instead of 'afraid from'."),
    (re.compile(r"\bproud\s+for\b", re.I), "proud of", "Use 'proud of' instead of 'proud for'."),
    (re.compile(r"\bresponsible\s+of\b", re.I), "responsible for", "Use 'responsible for' instead of 'responsible of'."),
    (re.compile(r"\breason\s+of\b", re.I), "reason for", "Use 'reason for' instead of 'reason of'."),
    (re.compile(r"\bcop(?:e|es|ed|ing)\s+up\s+with\b", re.I), "cope with", "Use 'cope with' (without 'up')."),
    (re.compile(r"\breturn(?:s|ed|ing)?\s+back\b", re.I), "return", "'return' already means 'go/give back'."),
]

FREQUENCY_ADVERBS = {"always", "never", "often", "usually", "sometimes", "rarely", "seldom"}
ALLOWED_REPEATED_WORDS = {"had", "that"}
LINKING_BE_VERBS = {"is", "are", "am", "was", "were"}


def _make_error(
    category: str,
    message: str,
    sent: Span,
    sent_idx: int,
    start_char: int,
    end_char: int,
    cleaned_text: str,
    suggestion: str,
    source: str = "rule_based",
) -> GrammarErrorItem:
    return GrammarErrorItem(
        category=category,
        message=message,
        sentence=sent.text.strip(),
        sentence_index=sent_idx,
        start_char=start_char,
        end_char=end_char,
        error_text=cleaned_text[start_char:end_char],
        suggestion=suggestion,
        source=source,
    )


def _needs_an(word: str) -> bool:
    """Estimate whether a following English word begins with a vowel sound."""
    low = word.lower()
    if low in AN_ACRONYMS:
        return True
    if low.startswith(AN_EXCEPTIONS_PREFIX):
        return True
    if low.startswith(A_EXCEPTIONS_PREFIX):
        return False
    return low[0] in "aeiou" if low else False


def _subject_number_and_person(subj: Token) -> tuple[str | None, str | None]:
    """Return ('sing'|'plur', '1'|'2'|'3') for a subject token, if determinable."""
    low = subj.lower_
    if low in {"he", "she", "it", "everyone", "everybody", "someone", "somebody", "anyone", "anybody", "nobody", "each"}:
        return ("sing", "3")
    if low == "i":
        return ("sing", "1")
    if low == "you":
        return ("plur", "2")
    if low in {"we", "they"}:
        return ("plur", "3")

    if any(c.dep_ == "conj" for c in subj.children):
        # Coordinated subjects (e.g., "Tom and Jerry") are usually plural.
        if any(c.lower_ == "and" for c in subj.children):
            return ("plur", "3")

    if subj.tag_ in {"NN", "NNP"}:
        return ("sing", "3")
    if subj.tag_ in {"NNS", "NNPS"}:
        return ("plur", "3")

    nums = subj.morph.get("Number")
    persons = subj.morph.get("Person")
    num = "sing" if "Sing" in nums else ("plur" if "Plur" in nums else None)
    person = persons[0] if persons else ("3" if subj.pos_ in {"NOUN", "PROPN"} else None)
    return (num, person)


def _check_subject_verb_agreement(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    for tok in sent:
        if tok.dep_ not in {"nsubj"}:
            continue
        verb = tok.head
        if verb.pos_ not in {"VERB", "AUX"} or verb.i < tok.i:
            continue
        # Skip if governed by a modal auxiliary (e.g., "She can go") or do-support ("Does she go").
        has_modal_or_do = any(
            c.dep_ == "aux" and (c.tag_ == "MD" or c.lemma_.lower() == "do")
            for c in verb.children
        )
        if has_modal_or_do:
            continue

        num, person = _subject_number_and_person(tok)
        if not num:
            continue
        # Skip relative clauses / gerunds where tag is non-finite.
        if verb.tag_ in {"VBG", "VBN", "VBD", "MD", "TO"}:
            continue

        vlow = verb.lower_
        if num == "sing" and person == "3":
            if vlow in {"are", "am"}:
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Singular subject '{tok.text}' should take 'is' instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "is",
                ))
            elif vlow == "have":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Singular subject '{tok.text}' should take 'has' instead of 'have'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "has",
                ))
            elif vlow == "do":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Singular subject '{tok.text}' should take 'does' instead of 'do'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "does",
                ))
            elif verb.pos_ == "VERB" and verb.tag_ in {"VBP", "VB"} and vlow not in {"be", "is", "has", "does"}:
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Singular third-person subject '{tok.text}' requires a singular verb form (e.g., '-s'/'-es') instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, f"{verb.lemma_}s",
                ))
        elif num == "plur":
            if vlow in {"is", "am"}:
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Plural subject '{tok.text}' should take 'are' instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "are",
                ))
            elif vlow == "has":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Plural subject '{tok.text}' should take 'have' instead of 'has'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "have",
                ))
            elif vlow == "does":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Plural subject '{tok.text}' should take 'do' instead of 'does'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "do",
                ))
            elif verb.pos_ == "VERB" and verb.tag_ == "VBZ":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Plural subject '{tok.text}' should take the base verb form '{verb.lemma_}' instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, verb.lemma_,
                ))
        elif num == "sing" and person == "1":
            if vlow in {"is", "are"}:
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Subject 'I' should take 'am' instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, "am",
                ))
            elif verb.pos_ == "VERB" and verb.tag_ == "VBZ":
                errors.append(_make_error(
                    "subject_verb_agreement",
                    f"Subject 'I' should take '{verb.lemma_}' instead of '{verb.text}'.",
                    sent, sent_idx, verb.idx, verb.idx + len(verb.text), text, verb.lemma_,
                ))
    return errors


def _check_articles(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    tokens = list(sent)
    for idx, tok in enumerate(tokens):
        low = tok.lower_
        # 1. Double articles: "the a", "a the", "an the", "the an", "a an", "an a"
        if low in {"a", "an", "the"} and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            nlow = nxt.lower_
            if nlow in {"a", "an", "the"} and nlow != low:
                errors.append(_make_error(
                    "article_error",
                    f"Duplicate articles '{tok.text} {nxt.text}'; use only one article.",
                    sent, sent_idx, tok.idx, nxt.idx + len(nxt.text), text, low,
                ))
                continue

        # 2. Phonetic a/an mismatch
        if low in {"a", "an"} and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            if nxt.is_alpha and nxt.pos_ not in {"PUNCT", "SPACE"}:
                should_an = _needs_an(nxt.text)
                if low == "a" and should_an:
                    errors.append(_make_error(
                        "article_error",
                        f"Use 'an' before the vowel sound in '{nxt.text}'.",
                        sent, sent_idx, tok.idx, nxt.idx + len(nxt.text), text, f"an {nxt.text}",
                    ))
                elif low == "an" and not should_an:
                    errors.append(_make_error(
                        "article_error",
                        f"Use 'a' before the consonant sound in '{nxt.text}'.",
                        sent, sent_idx, tok.idx, nxt.idx + len(nxt.text), text, f"a {nxt.text}",
                    ))

        # 3. Missing article before bare singular countable noun after linking/common transitive verb
        if tok.pos_ == "NOUN" and tok.tag_ == "NN" and tok.lemma_.lower() not in UNCOUNTABLE_NOUNS:
            if tok.dep_ in {"attr", "dobj"} and tok.head.lemma_.lower() in {"be", "have", "buy", "own", "become", "find", "need", "write", "read"}:
                has_det_or_mod = any(
                    c.dep_ in {"det", "poss", "nummod", "compound", "quantmod"} or c.lower_ in {"no", "some", "any", "every", "each"}
                    for c in tok.children
                )
                prev_is_det = idx > 0 and tokens[idx - 1].pos_ in {"DET", "NUM", "PRON"}
                if not has_det_or_mod and not prev_is_det and len(tok.text) > 1:
                    art = "an" if _needs_an(tok.text) else "a"
                    errors.append(_make_error(
                        "article_error",
                        f"Missing article before singular countable noun '{tok.text}'.",
                        sent, sent_idx, tok.idx, tok.idx + len(tok.text), text, f"{art} {tok.text}",
                    ))
    return errors


def _check_tense(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    tokens = list(sent)
    sent_text = sent.text

    # 1. Modal + inflected verb (e.g., "can goes", "will went") and do-support + inflected verb ("did went")
    for idx, tok in enumerate(tokens[:-1]):
        if tok.tag_ == "MD" or tok.lower_ in {"do", "does", "did"}:
            nxt = tokens[idx + 1]
            # Allow negation in between: "didn't went"
            target = nxt
            if nxt.dep_ == "neg" and idx + 2 < len(tokens):
                target = tokens[idx + 2]
            if target.pos_ == "VERB" and target.tag_ in {"VBZ", "VBD", "VBN"}:
                # Skip "will be" / "will have" passive/perfect handled by AUX tag.
                errors.append(_make_error(
                    "tense_error",
                    f"After '{tok.text}', use the base verb form '{target.lemma_}' instead of '{target.text}'.",
                    sent, sent_idx, tok.idx, target.idx + len(target.text), text,
                    f"{text[tok.idx:target.idx]}{target.lemma_}",
                ))

    # 2. Explicit past time marker paired with present-tense finite verb
    has_past_marker = (
        any(t.lower_ in PAST_TIME_WORDS for t in tokens)
        or any(pat.search(sent_text) for pat in PAST_TIME_PHRASES)
    )
    if has_past_marker:
        for tok in tokens:
            if tok.dep_ == "ROOT" and tok.pos_ in {"VERB", "AUX"} and tok.tag_ in {"VBZ", "VBP"}:
                errors.append(_make_error(
                    "tense_error",
                    f"Sentence contains a past time marker, so '{tok.text}' should likely be in past tense.",
                    sent, sent_idx, tok.idx, tok.idx + len(tok.text), text,
                    f"past tense of '{tok.lemma_}'",
                ))
    return errors


def _check_singular_plural(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    tokens = list(sent)
    for idx, tok in enumerate(tokens):
        low = tok.lower_
        # 1. Plural quantifier + singular noun (skip compound modifiers like "many student loans")
        if low in PLURAL_QUANTIFIERS and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            # Handle "a few <noun>" as well (tok="few")
            if nxt.pos_ == "NOUN" and nxt.tag_ == "NN" and nxt.dep_ != "compound" and nxt.lemma_.lower() not in UNCOUNTABLE_NOUNS:
                # Make sure no plural noun immediately follows as head of a compound phrase
                if idx + 2 < len(tokens) and tokens[idx + 2].tag_ == "NNS":
                    continue
                errors.append(_make_error(
                    "singular_plural_error",
                    f"Plural quantifier '{tok.text}' should be followed by a plural noun instead of '{nxt.text}'.",
                    sent, sent_idx, tok.idx, nxt.idx + len(nxt.text), text, f"{tok.text} {nxt.text}s",
                ))

        # 2. Singular quantifier ("each", "every") + plural noun
        if low in SINGULAR_QUANTIFIERS and idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            if nxt.pos_ == "NOUN" and nxt.tag_ == "NNS" and nxt.dep_ != "compound":
                errors.append(_make_error(
                    "singular_plural_error",
                    f"'{tok.text}' requires a singular noun instead of '{nxt.text}'.",
                    sent, sent_idx, tok.idx, nxt.idx + len(nxt.text), text, f"{tok.text} {nxt.lemma_}",
                ))

    # 3. "one of the <singular noun>"
    for match in re.finditer(r"\bone\s+of\s+the\s+([A-Za-z]+)\b", sent.text, re.I):
        noun_str = match.group(1)
        abs_start = sent.start_char + match.start()
        abs_end = sent.start_char + match.end()
        noun_tok = next((t for t in tokens if t.idx == sent.start_char + match.start(1)), None)
        if noun_tok and noun_tok.pos_ == "NOUN" and noun_tok.tag_ == "NN" and noun_tok.dep_ != "compound":
            errors.append(_make_error(
                "singular_plural_error",
                f"'one of the' should be followed by a plural noun instead of '{noun_str}'.",
                sent, sent_idx, abs_start, abs_end, text, f"one of the {noun_str}s",
            ))
    return errors


def _check_prepositions(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    sent_text = sent.text
    for pattern, suggestion, message in PREPOSITION_PATTERNS:
        for match in pattern.finditer(sent_text):
            abs_start = sent.start_char + match.start()
            abs_end = sent.start_char + match.end()
            errors.append(_make_error(
                "preposition_error", message, sent, sent_idx, abs_start, abs_end, text, suggestion,
            ))
    return errors


def _check_word_order(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    tokens = list(sent)
    for idx in range(len(tokens) - 1):
        cur, nxt = tokens[idx], tokens[idx + 1]
        # 1. Repeated consecutive words (e.g., "the the")
        if (
            cur.is_alpha and nxt.is_alpha
            and cur.lower_ == nxt.lower_
            and cur.lower_ not in ALLOWED_REPEATED_WORDS
        ):
            errors.append(_make_error(
                "word_order_error",
                f"Repeated consecutive word '{cur.text} {nxt.text}'.",
                sent, sent_idx, cur.idx, nxt.idx + len(nxt.text), text, cur.text,
            ))
        # 2. Frequency adverb before linking 'be' verb (e.g., "She always is late")
        if cur.lower_ in FREQUENCY_ADVERBS and nxt.lower_ in LINKING_BE_VERBS:
            if idx > 0 and tokens[idx - 1].dep_ in {"nsubj"}:
                errors.append(_make_error(
                    "word_order_error",
                    f"Frequency adverb '{cur.text}' typically comes after '{nxt.text}'.",
                    sent, sent_idx, cur.idx, nxt.idx + len(nxt.text), text, f"{nxt.text} {cur.text}",
                ))
        # 3. "very much" directly before an adjective
        if cur.lower_ == "very" and nxt.lower_ == "much" and idx + 2 < len(tokens):
            adj = tokens[idx + 2]
            if adj.pos_ == "ADJ" and adj.tag_ == "JJ":
                errors.append(_make_error(
                    "word_order_error",
                    f"Use 'very {adj.text}' instead of 'very much {adj.text}'.",
                    sent, sent_idx, cur.idx, adj.idx + len(adj.text), text, f"very {adj.text}",
                ))
    return errors


def _check_sentence_structure(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    alpha_tokens = [t for t in sent if t.is_alpha]
    if not alpha_tokens:
        return errors

    start = alpha_tokens[0].idx
    end = sent.text.rstrip()
    end_char = sent.start_char + len(end)

    # 1. Fragment: >= 4 words with no finite verb/auxiliary/modal
    has_finite = any(
        t.tag_ in {"VBZ", "VBP", "VBD", "MD"} or (t.pos_ == "AUX" and t.tag_ in {"VBZ", "VBP", "VBD", "MD"})
        for t in sent
    )
    if len(alpha_tokens) >= 4 and not has_finite:
        errors.append(_make_error(
            "sentence_structure_error",
            "Possible sentence fragment: no main finite verb detected.",
            sent, sent_idx, start, end_char, text,
            "Add a subject and a main finite verb to form a complete sentence.",
        ))

    # 2. Run-on / comma splice: > 45 words with multiple independent clauses joined by comma alone
    if len(alpha_tokens) > 45:
        clause_starts = 0
        tokens = list(sent)
        for i, tok in enumerate(tokens[:-2]):
            if tok.text == ",":
                nxt = tokens[i + 1]
                if nxt.dep_ == "nsubj" and nxt.head.tag_ in {"VBZ", "VBP", "VBD", "MD"}:
                    clause_starts += 1
        if clause_starts >= 1:
            errors.append(_make_error(
                "sentence_structure_error",
                f"Possible run-on sentence or comma splice ({len(alpha_tokens)} words).",
                sent, sent_idx, start, end_char, text,
                "Split into two clearer sentences or add a conjunction (e.g., 'and', 'while', 'which').",
            ))
    return errors


def _check_punctuation(sent: Span, sent_idx: int, text: str) -> list[GrammarErrorItem]:
    errors: list[GrammarErrorItem] = []
    sent_text = sent.text

    # 1. Space before punctuation
    for match in re.finditer(r" +([,.;:!?])", sent_text):
        abs_start = sent.start_char + match.start()
        abs_end = sent.start_char + match.end()
        errors.append(_make_error(
            "punctuation_error",
            f"Remove extra space before '{match.group(1)}'.",
            sent, sent_idx, abs_start, abs_end, text, match.group(1),
        ))

    # 2. Double punctuation (excluding ellipsis '...')
    for match in re.finditer(r"(?<!\.)\.\.(?!\.)|,,|\?\?|!!|;;|::|\.,|,\.", sent_text):
        abs_start = sent.start_char + match.start()
        abs_end = sent.start_char + match.end()
        errors.append(_make_error(
            "punctuation_error",
            f"Repeated or conflicting punctuation '{match.group(0)}'.",
            sent, sent_idx, abs_start, abs_end, text, match.group(0)[0],
        ))

    # 3. Lowercase sentence start
    alpha_tokens = [t for t in sent if t.is_alpha]
    if alpha_tokens:
        first = alpha_tokens[0]
        if first.text[0].islower():
            errors.append(_make_error(
                "punctuation_error",
                f"Sentence starts with lowercase letter '{first.text}'.",
                sent, sent_idx, first.idx, first.idx + len(first.text), text, first.text.capitalize(),
            ))

    # 4. Missing terminal punctuation
    stripped = sent_text.rstrip()
    if stripped and stripped[-1] not in ".?!:\"'”’":
        last_char_idx = sent.start_char + len(stripped) - 1
        errors.append(_make_error(
            "punctuation_error",
            "Sentence is missing ending punctuation ('.', '?', or '!').",
            sent, sent_idx, last_char_idx, last_char_idx + 1, text, f"{stripped[-1]}.",
        ))
    return errors


def check_with_languagetool(text: str) -> list[GrammarErrorItem]:
    """Optional LanguageTool check; gracefully returns [] if unavailable or Java is missing."""
    try:
        import language_tool_python  # type: ignore
    except ImportError:
        return []

    try:
        tool = language_tool_python.LanguageTool("en-US")
        matches = tool.check(text)
    except Exception:
        return []

    items: list[GrammarErrorItem] = []
    for m in matches:
        start = m.offset
        end = m.offset + m.errorLength
        items.append(GrammarErrorItem(
            category=m.category or "languagetool",
            message=m.message,
            sentence=m.context,
            sentence_index=0,
            start_char=start,
            end_char=end,
            error_text=text[start:end],
            suggestion=m.replacements[0] if m.replacements else "",
            source="languagetool",
        ))
    return items


def _build_feedback(errors: list[GrammarErrorItem], counts: Counter[str], error_rate: float) -> list[str]:
    if not errors:
        return ["No rule-based grammar errors were detected; keep checking nuance and collocations manually."]
    feedback: list[str] = []
    if error_rate > 8:
        feedback.append(f"Error density is high ({error_rate:.1f} per 100 words); proofread sentence by sentence before submitting.")
    elif error_rate > 4:
        feedback.append(f"Moderate error density ({error_rate:.1f} per 100 words); focus on your most frequent error types.")
    else:
        feedback.append(f"Relatively low error density ({error_rate:.1f} per 100 words); polish minor issues to reach a higher band.")

    top_category, top_count = counts.most_common(1)[0]
    readable = top_category.replace("_", " ")
    feedback.append(f"Most frequent issue: {readable} ({top_count} occurrence{'s' if top_count != 1 else ''}).")
    return feedback


def analyze_grammar(essay: PreprocessedEssay, use_languagetool: bool = False) -> GrammarResult:
    """Run custom rule-based grammar checks (and optionally LanguageTool) on a preprocessed essay."""
    text = essay.cleaned_text
    raw_errors: list[GrammarErrorItem] = []

    for sent_idx, sent in enumerate(essay.sentences):
        raw_errors.extend(_check_subject_verb_agreement(sent, sent_idx, text))
        raw_errors.extend(_check_articles(sent, sent_idx, text))
        raw_errors.extend(_check_tense(sent, sent_idx, text))
        raw_errors.extend(_check_singular_plural(sent, sent_idx, text))
        raw_errors.extend(_check_prepositions(sent, sent_idx, text))
        raw_errors.extend(_check_word_order(sent, sent_idx, text))
        raw_errors.extend(_check_sentence_structure(sent, sent_idx, text))
        raw_errors.extend(_check_punctuation(sent, sent_idx, text))

    if use_languagetool:
        raw_errors.extend(check_with_languagetool(text))

    # Deduplicate identical (category, start_char, end_char) hits and sort in reading order.
    seen: set[tuple[str, int, int]] = set()
    errors: list[GrammarErrorItem] = []
    for err in sorted(raw_errors, key=lambda e: (e.start_char, e.end_char, e.category)):
        key = (err.category, err.start_char, err.end_char)
        if key not in seen:
            seen.add(key)
            errors.append(err)

    counts = Counter(e.category for e in errors)
    word_count = len(essay.word_tokens)
    error_rate = round((len(errors) / word_count) * 100, 2) if word_count > 0 else 0.0

    return GrammarResult(
        total_errors=len(errors),
        error_rate_per_100_words=error_rate,
        errors_by_category=dict(counts),
        errors=errors,
        feedback=_build_feedback(errors, counts, error_rate),
    )
