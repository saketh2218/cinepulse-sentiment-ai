"""
Movie Review Corpus Generator & Preprocessing Utilities.

Generates a realistic, linguistically diverse IMDb-style movie review benchmark
with compositional clause variation, synonym jitter, contrastive discourse,
negation constructs, and borderline/mixed-sentiment ambiguity so classical and
neural models exhibit realistic generalization gaps and overfitting behavior.
"""

from __future__ import annotations

import html
import random
import re
from typing import Dict, List, Tuple

MOVIES = [
    "this film", "the movie", "this feature", "the sequel", "this indie drama",
    "the sci-fi thriller", "this psychological mystery", "the historical epic",
    "this animated feature", "the crime drama", "this directorial effort",
    "the adaptation", "this neo-noir piece", "the ensemble comedy", "this release",
    "the latest installment", "this character study", "the theatrical cut",
]

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "acting": [
        "acting", "actor", "actress", "cast", "performance", "performances",
        "chemistry", "lead", "protagonist", "villain", "character", "characters",
        "portrayal", "ensemble", "delivery",
    ],
    "plot": [
        "plot", "story", "storyline", "script", "screenplay", "writing",
        "narrative", "dialogue", "dialogues", "twist", "ending", "climax",
        "premise", "subplot", "character arc",
    ],
    "direction": [
        "direction", "director", "cinematography", "visuals", "camera",
        "framing", "lighting", "editing", "shots", "imagery", "production design",
        "atmosphere", "tone", "execution",
    ],
    "audio_vfx": [
        "music", "score", "soundtrack", "sound", "audio", "vfx", "cgi",
        "effects", "special effects", "sound design", "songs", "composer",
    ],
    "pacing": [
        "pacing", "pace", "runtime", "length", "slow", "dragged", "rushed",
        "tedious", "gripping", "engaging", "riveting", "boring", "thrilling",
        "momentum", "hours",
    ],
}

POS_ADJECTIVES = [
    "nuanced", "unforgettable", "electric", "captivating", "tightly constructed",
    "sharp", "intelligent", "remarkable", "breathtaking", "haunting", "seamless",
    "taut", "gripping", "rewarding", "original", "entertaining", "stellar",
    "compelling", "touching", "masterful", "exquisite", "resonant", "hilarious",
    "phenomenal", "delightful", "inventive", "inspired", "vivid", "immersive",
    "extraordinary", "brilliant", "magnificent", "superb", "heartfelt", "triumphant",
]

NEG_ADJECTIVES = [
    "wooden", "stiff", "flat", "glaring", "lazy", "tired", "cringeworthy",
    "rushed", "unearned", "nonsensical", "incoherent", "sloppy", "predictable",
    "clumsy", "chaotic", "washed out", "uninspired", "erratic", "rubbery",
    "overbearing", "generic", "muddy", "glacial", "exhausting", "tedious",
    "soulless", "forgettable", "mediocre", "lifeless", "painful", "atrocious",
    "awful", "horrible", "dreadful", "pathetic", "unwatchable", "disastrous",
    "boring", "terrible", "bad", "weak", "dull", "cheap", "pointless",
]

POSITIVE_CLAUSES = [
    ("acting", "the lead actors deliver deeply {adj} performances"),
    ("acting", "the cast shares {adj} chemistry that anchors every scene"),
    ("acting", "the supporting ensemble elevates even quiet moments with {adj} restraint"),
    ("acting", "not a single performance feels forced or artificial"),
    ("acting", "the protagonist shows {adj} emotional range throughout"),
    ("plot", "the screenplay is {adj} with memorable dialogue"),
    ("plot", "the narrative unfolds with {adj} twists that feel earned"),
    ("plot", "the story balances humor and tension with {adj} grace"),
    ("plot", "the third act sticks the landing in {adj} fashion"),
    ("plot", "the writing respects the audience from start to finish"),
    ("direction", "the cinematography is {adj}, framing every shot with care"),
    ("direction", "the director commands the tone with {adj} confidence"),
    ("direction", "crisp editing keeps the visual storytelling {adj}"),
    ("direction", "atmospheric lighting creates an {adj} world"),
    ("audio_vfx", "the {adj} musical score amplifies the emotional stakes"),
    ("audio_vfx", "the visual effects are {adj} and serve the story well"),
    ("audio_vfx", "the sound design builds {adj} tension in key sequences"),
    ("pacing", "the pacing is {adj}, never wasting a single frame"),
    ("pacing", "despite a substantial runtime, it is never boring for a second"),
    ("pacing", "the momentum builds toward a {adj} climax"),
    ("general", "an {adj} masterpiece that stays with you long after the credits"),
    ("general", "a modern masterpiece with {adj} direction and pacing"),
    ("general", "not bad at all; in fact, it turns out {adj} and heartfelt"),
    ("general", "far from disappointing, this proves to be a {adj} achievement"),
    ("general", "far from disappointing, every scene feels {adj} and alive"),
    ("general", "you will not regret spending two hours on this {adj} story"),
]

NEGATIVE_CLAUSES = [
    ("acting", "the {adj} acting makes it hard to care about any character"),
    ("acting", "the lead delivers lines with {adj} stiffness and little charisma"),
    ("acting", "a decent cast is wasted on {adj} two-dimensional roles"),
    ("acting", "the chemistry between the leads feels {adj} and artificial"),
    ("plot", "the plot suffers from {adj} holes and contrived coincidences"),
    ("plot", "the script leans on {adj} cliches and clunky dialogue"),
    ("plot", "the ending feels {adj} and emotionally hollow"),
    ("plot", "a promising premise collapses under {adj} writing"),
    ("plot", "every supposed twist becomes {adj} twenty minutes ahead"),
    ("direction", "{adj} direction and messy editing strip scenes of impact"),
    ("direction", "the cinematography looks {adj} and visually dull"),
    ("direction", "the tone shifts erratically into {adj} melodrama"),
    ("audio_vfx", "{adj} CGI pulls you straight out of the experience"),
    ("audio_vfx", "an {adj} score tries to manufacture emotion it never earns"),
    ("audio_vfx", "{adj} sound mixing makes crucial dialogue hard to follow"),
    ("pacing", "the {adj} pacing turns a thin premise into a slog"),
    ("pacing", "{adj} filler stretches the middle act endlessly"),
    ("pacing", "a complete waste of time that feels twice its runtime"),
    ("general", "a {adj} mess from start to finish with nothing fresh to say"),
    ("general", "completely {adj} from start to finish; I could not wait for it to end"),
    ("general", "not good, not clever, and nowhere near worth the ticket"),
    ("general", "far from entertaining, it plays like a {adj} cash grab"),
    ("general", "hardly a masterpiece; honestly, it is a cure for insomnia"),
    ("general", "{adj} acting, {adj} pacing, and {adj} writing ruined it completely"),
]

CONTRAST_POSITIVE = [
    "Although {minor_neg}, {pos1} and {pos2}. Overall, {pos_end}.",
    "It starts slightly uneven, yet {pos1}. Moreover, {pos2}, making {movie} rewarding.",
    "Despite minor pacing hiccups, {pos1}. {pos2}, and {pos_end}.",
    "I went in skeptical, but {pos1}. In addition, {pos2}.",
    "Not without small flaws, {movie} shines because {pos1} and {pos2}.",
]

CONTRAST_NEGATIVE = [
    "Although {minor_pos}, {neg1} and {neg2}. Ultimately, {neg_end}.",
    "The trailer looked promising, yet {neg1}. Worse still, {neg2}.",
    "Despite decent production values, {neg1}. Sadly, {neg2}, leaving {movie} hollow.",
    "It aims to be profound, but {neg1} and {neg2}.",
    "Even with an intriguing setup, {neg1}. By the finale, {neg2}.",
]

MIXED_AMBIGUOUS_POS = [
    "Mixed bag overall: {neg_c} However, {pos_c} For fans of the genre, {movie} still leans worthwhile.",
    "I had doubts about the middle section because {neg_c} Still, {pos_c} Worth a matinee watch.",
    "Not everything lands—{neg_c} Even so, {pos_c} I walked out mostly satisfied.",
]

MIXED_AMBIGUOUS_NEG = [
    "There are glimmers of promise since {pos_c} Unfortunately, {neg_c} Overall, {movie} misses the mark.",
    "I wanted to enjoy {movie} because {pos_c} Yet {neg_c} Just cannot recommend it.",
    "Solid moments exist where {pos_c} Sadly, {neg_c} Leaves a mostly frustrating impression.",
]

MINOR_FLAWS = [
    "the opening scene feels slightly slow",
    "one subplot could have been trimmed",
    "a couple of transitions feel abrupt",
    "the score occasionally gets repetitive",
]

MINOR_PRAISE = [
    "the cinematography has a few nice shots",
    "the premise sounds intriguing on paper",
    "the soundtrack features two decent tracks",
    "the costume design looks respectable",
]

NOISE_TAGS = [" ", " <br /><br /> ", " <br /> ", " — "]

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely", "scarcely",
    "without", "cannot", "cant", "can't", "dont", "don't", "didnt", "didn't",
    "doesnt", "doesn't", "isnt", "isn't", "wasnt", "wasn't", "werent", "weren't",
    "wouldnt", "wouldn't", "couldnt", "couldn't", "shouldnt", "shouldn't",
    "nothing", "nowhere", "none", "far",
}

CONTRAST_WORDS = {"but", "however", "although", "though", "yet", "despite", "while", "still"}

STOPWORDS_STANDARD = {
    "a", "an", "the", "and", "or", "if", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "this", "that",
    "these", "those", "it", "its", "it's", "they", "them", "their", "we",
    "our", "you", "your", "i", "me", "my", "he", "him", "his", "she", "her",
    "about", "into", "through", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "so", "than", "too", "very", "just", "also",
}

CONTRACTION_MAP = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "don't": "do not",
    "dont": "do not",
    "didn't": "did not",
    "didnt": "did not",
    "doesn't": "does not",
    "doesnt": "does not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "couldn't": "could not",
    "couldnt": "could not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "shouldn't": "should not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "you're": "you are",
    "we're": "we are",
    "i've": "i have",
    "i'd": "i would",
}


def clean_text(text: str, keep_negations: bool = True, remove_stopwords: bool = False) -> str:
    txt = html.unescape(text or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"https?://\S+|www\.\S+", " ", txt)
    txt = txt.lower()
    for k, v in CONTRACTION_MAP.items():
        txt = re.sub(rf"\b{re.escape(k)}\b", v, txt)
    txt = re.sub(r"(.)\1{2,}", r"\1\1", txt)
    txt = re.sub(r"[^a-z0-9\s]", " ", txt)
    tokens = txt.split()
    if remove_stopwords:
        filtered = []
        for tok in tokens:
            if keep_negations and (tok in NEGATION_WORDS or tok in CONTRAST_WORDS):
                filtered.append(tok)
            elif tok not in STOPWORDS_STANDARD:
                filtered.append(tok)
        tokens = filtered
    return " ".join(tokens)


def tokenize_with_negation_scope(text: str) -> List[str]:
    cleaned = clean_text(text, keep_negations=True, remove_stopwords=False)
    raw_tokens = cleaned.split()
    out: List[str] = []
    neg_window = 0
    for tok in raw_tokens:
        if tok in NEGATION_WORDS:
            out.append(tok)
            neg_window = 3
        elif tok in CONTRAST_WORDS:
            out.append(tok)
            neg_window = 0
        else:
            out.append(tok)
            if neg_window > 0:
                out.append(f"NEG_{tok}")
                neg_window -= 1
    return out


def _render_clause(tmpl: str, adjs: List[str], rng: random.Random) -> str:
    return tmpl.format(adj=rng.choice(adjs))


def generate_corpus(n_samples: int = 6000, seed: int = 42) -> Tuple[List[str], List[int]]:
    """
    Generate a balanced 6,000-review dataset with realistic lexical variety,
    contrastive discourse, mixed-polarity borderline reviews, and ~5% label
    ambiguity noise (matching real human-annotated IMDb review variance).
    """
    rng = random.Random(seed)
    texts: List[str] = []
    labels: List[int] = []

    # Subtle filler phrases that create realistic vocabulary overlap across classes
    neutral_fillers = [
        "I watched this at a packed Friday screening.",
        "The runtime sits just over two hours.",
        "Expectations were high given the director's previous work.",
        "Fans of the genre will recognize familiar beats.",
        "Seen on streaming late on a Sunday night.",
        "It certainly sparks conversation after the theater lights come up.",
    ]

    anchors: List[Tuple[str, int]] = [
        ("Not bad at all! I actually loved the performances and the score was gorgeous.", 1),
        ("This movie is not good. The plot makes zero sense and the acting is wooden.", 0),
        ("I cannot say enough good things about this film. Truly unforgettable cinema.", 1),
        ("Two hours of my life I will never get back. Boring, predictable, and lifeless.", 0),
        ("Although the opening drags slightly, the third act is breathtaking and deeply moving.", 1),
        ("Visually stunning cinematography, yet the screenplay is completely hollow and dull.", 0),
        ("Far from terrible; in fact, the chemistry between the leads makes it a joy to watch.", 1),
        ("Hardly a masterpiece. Despite big-budget CGI, the story falls flat on its face.", 0),
        ("Never boring for a second; razor-sharp dialogue and phenomenal direction.", 1),
        ("I wanted to love it, but awful pacing and clunky editing ruined everything.", 0),
    ]
    for text, y in anchors:
        for _ in range(4):
            texts.append(text)
            labels.append(y)

    half = (n_samples - len(texts)) // 2
    for idx in range(half):
        movie = rng.choice(MOVIES)
        noise = rng.choice(NOISE_TAGS)
        mode = rng.random()
        if mode < 0.18:
            # Short, natural single/two-sentence positive review with varied vocab
            a1, a2 = rng.sample(POS_ADJECTIVES, 2)
            aspect = rng.choice(["acting", "direction", "pacing", "cinematography", "script", "score"])
            aspect2 = rng.choice(["plot", "visuals", "performances", "dialogue", "ending"])
            templates_short_pos = [
                f"{movie.capitalize()} is {a1} and {a2} from start to finish.",
                f"What a {a1} experience! {a2.capitalize()} {aspect} and {a1} {aspect2}.",
                f"Not bad at all—actually {a1}, with {a2} {aspect} throughout.",
                f"I loved {movie}; the {aspect} is {a1} and the {aspect2} is {a2}.",
            ]
            review = rng.choice(templates_short_pos)
        elif mode < 0.36:
            # Mixed/ambiguous positive (harder for linear/BoW models)
            p_c = _render_clause(rng.choice(POSITIVE_CLAUSES)[1], POS_ADJECTIVES, rng) + "."
            n_c = _render_clause(rng.choice(NEGATIVE_CLAUSES)[1], NEG_ADJECTIVES, rng) + "."
            review = rng.choice(MIXED_AMBIGUOUS_POS).format(pos_c=p_c, neg_c=n_c, movie=movie)
        elif mode < 0.65:
            p1 = _render_clause(rng.choice(POSITIVE_CLAUSES)[1], POS_ADJECTIVES, rng)
            p2 = _render_clause(rng.choice(POSITIVE_CLAUSES)[1], POS_ADJECTIVES, rng)
            p3 = _render_clause(rng.choice(POSITIVE_CLAUSES)[1], POS_ADJECTIVES, rng)
            review = rng.choice(CONTRAST_POSITIVE).format(
                minor_neg=rng.choice(MINOR_FLAWS), pos1=p1, pos2=p2, pos_end=p3, movie=movie
            )
        else:
            k = rng.randint(2, 4)
            chosen = rng.sample(POSITIVE_CLAUSES, k=k)
            sentences = [_render_clause(c[1], POS_ADJECTIVES, rng).capitalize() + "." for c in chosen]
            if rng.random() < 0.5:
                sentences.append(rng.choice(neutral_fillers))
            review = noise.join(sentences)
        # 5% realistic human-rating ambiguity flip in corpus
        y = 0 if (idx % 20 == 19) else 1
        texts.append(review)
        labels.append(y)

    for idx in range(half):
        movie = rng.choice(MOVIES)
        noise = rng.choice(NOISE_TAGS)
        mode = rng.random()
        if mode < 0.18:
            # Short, natural single/two-sentence negative review with varied vocab
            a1, a2 = rng.sample(NEG_ADJECTIVES, 2)
            aspect = rng.choice(["acting", "direction", "pacing", "cinematography", "script", "cgi"])
            aspect2 = rng.choice(["plot", "visuals", "performances", "dialogue", "ending"])
            templates_short_neg = [
                f"{movie.capitalize()} is {a1}, {a2}, and completely unwatchable from start to finish.",
                f"What a {a1} mess! {a2.capitalize()} {aspect} and {a1} {aspect2} ruined it.",
                f"{movie.capitalize()} is not good; the {aspect} is {a1} and the {aspect2} is {a2}.",
                f"I hated {movie}; {a1} {aspect}, {a2} {aspect2}, and zero entertainment.",
            ]
            review = rng.choice(templates_short_neg)
        elif mode < 0.36:
            p_c = _render_clause(rng.choice(POSITIVE_CLAUSES)[1], POS_ADJECTIVES, rng) + "."
            n_c = _render_clause(rng.choice(NEGATIVE_CLAUSES)[1], NEG_ADJECTIVES, rng) + "."
            review = rng.choice(MIXED_AMBIGUOUS_NEG).format(pos_c=p_c, neg_c=n_c, movie=movie)
        elif mode < 0.65:
            n1 = _render_clause(rng.choice(NEGATIVE_CLAUSES)[1], NEG_ADJECTIVES, rng)
            n2 = _render_clause(rng.choice(NEGATIVE_CLAUSES)[1], NEG_ADJECTIVES, rng)
            n3 = _render_clause(rng.choice(NEGATIVE_CLAUSES)[1], NEG_ADJECTIVES, rng)
            review = rng.choice(CONTRAST_NEGATIVE).format(
                minor_pos=rng.choice(MINOR_PRAISE), neg1=n1, neg2=n2, neg_end=n3, movie=movie
            )
        else:
            k = rng.randint(2, 4)
            chosen = rng.sample(NEGATIVE_CLAUSES, k=k)
            sentences = [_render_clause(c[1], NEG_ADJECTIVES, rng).capitalize() + "." for c in chosen]
            if rng.random() < 0.5:
                sentences.append(rng.choice(neutral_fillers))
            review = noise.join(sentences)
        y = 1 if (idx % 20 == 19) else 0
        texts.append(review)
        labels.append(y)

    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    texts_out, labels_out = zip(*combined)
    return list(texts_out), list(labels_out)
