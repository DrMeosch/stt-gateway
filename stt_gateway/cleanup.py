"""Transcript cleanup: filler sounds and accidentally repeated words.

This is diktat's cleanup (https://github.com/DrMeosch/diktat, src/text.rs), applied to the words of a whole
transcript. Each function takes the words' texts and returns the words kept, as (index of the word in the input, its
text now): a kept word may take over the sentence punctuation or the capital of a word removed next to it, so its text
can change, but it is always one of the input's words, and its timestamps stay its own.
"""

from __future__ import annotations

# Fillers that are also unit symbols (ampere-hour, micrometre, millimetre, hectometre): kept straight after a number.
UNIT_SYMBOLS = ("ah", "um", "mm", "hm")

# Spelled-out numbers, which are never collapsed: "nine one one".
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "null")

DIGITS = set("0123456789")

# Sounds a speaker holds while hesitating: vowels, h and m.
HELD_SOUNDS = set("aeiouyäöüàáâéèêëíìîïóòôúùûœæhmаеёиоуыэюям")

Kept = list[tuple[int, str]]


def clean(words: list[str], fillers: tuple[str, ...], repeat_min: int, keep_doubles: tuple[str, ...]) -> Kept:
    """The words left once the fillers are removed and the repeats collapsed."""
    without_fillers = remove_fillers(words, fillers)
    collapsed = collapse_repeats([text for _, text in without_fillers], repeat_min, keep_doubles)
    return [(without_fillers[i][0], text) for i, text in collapsed]


def _trim(token: str, also: str = "") -> str:
    """The token without the punctuation around it: the characters at either end that are neither letters, digits,
    nor in `also`."""
    return token.strip("".join(c for c in set(token) if not c.isalnum() and c not in also))


def _core(token: str) -> str:
    return _trim(token, also="'").lower()


def _ends_sentence(token: str) -> bool:
    return token.endswith((".", "!", "?", "…"))


def _capitalize(token: str) -> str:
    return token[:1].upper() + token[1:]


def _runs(word: str) -> list[tuple[str, int]]:
    """Runs of the same character: `hmmm` is [("h", 1), ("m", 3)]."""
    out: list[tuple[str, int]] = []
    for c in word:
        if out and out[-1][0] == c:
            out[-1] = (c, out[-1][1] + 1)
        else:
            out.append((c, 1))
    return out


def _is_stretched(word: str, entry: str) -> bool:
    """Whether `word` is `entry` with some sounds held longer: `ummm` and `uum` are `um`. Only vowels, h and m
    stretch, and letters the entry already doubles, so `err` is not `er` and `mm` is not `mmm`. Both lowercase."""
    if word == entry:
        return True
    w, e = _runs(word), _runs(entry)
    return len(w) == len(e) and all(
        wc == ec and (wn == en or (wn > en and (en >= 2 or wc in HELD_SOUNDS)))
        for (wc, wn), (ec, en) in zip(w, e, strict=True)
    )


def remove_fillers(words: list[str], fillers: tuple[str, ...]) -> Kept:
    """Without the fillers (case-insensitive, whole words or word sequences, also with sounds held longer: `ummm`
    for `um`). A hyphenated word is one word: `uh-huh` ("yes") stays unless listed itself. A short word in capitals
    is an abbreviation (`ER`), and a unit symbol straight after a number (`5 um`) a unit; both stay. Sentence
    punctuation and the capital a filler carried move to the neighbouring words."""
    patterns = [p for p in ([_core(w) for w in f.split()] for f in fillers) if p and all(p)]
    cores = [_core(w) for w in words]

    def protected(i: int, entry: str) -> bool:
        abbreviation = any(c.isupper() for c in _trim(words[i])[1:])
        unit = entry in UNIT_SYMBOLS and i > 0 and words[i - 1][-1:] in DIGITS
        return abbreviation or unit

    out: Kept = []
    capital_owed = False
    i = 0
    while i < len(words):
        matched = max(
            (
                len(p)
                for p in patterns
                if i + len(p) <= len(words)
                and all(_is_stretched(word, entry) for entry, word in zip(p, cores[i : i + len(p)], strict=True))
                and (cores[i] != p[0] or not protected(i, p[0]))
            ),
            default=0,
        )
        if not matched:
            out.append((i, _capitalize(words[i]) if capital_owed else words[i]))
            capital_owed = False
            i += 1
            continue
        sentence_start = not out or _ends_sentence(out[-1][1])
        if sentence_start and words[i][:1].isupper():
            capital_owed = True
        last = words[i + matched - 1]
        if _ends_sentence(last) and out and not _ends_sentence(out[-1][1]):
            # Keep the sentence end on the previous word.
            index, prev = out[-1]
            out[-1] = (index, prev.rstrip(",;:") + last[-1])
        i += matched
    return out


def _split(token: str) -> tuple[str, str, str]:
    """A token split into leading punctuation, the word, and trailing punctuation: `(Hello,` is `(`, `Hello`, `,`."""
    alnum = [i for i, c in enumerate(token) if c.isalnum()]
    if not alnum:
        return token, "", ""
    return token[: alnum[0]], token[alnum[0] : alnum[-1] + 1], token[alnum[-1] + 1 :]


def collapse_repeats(words: list[str], repeat_min: int, keep_doubles: tuple[str, ...]) -> Kept:
    """A word said `repeat_min` or more times in a row written once: `I I I think` and `I, I, I think` become
    `I think`, `the the` becomes `the`. Case does not matter; a comma may follow each repeat, other punctuation ends
    the run. The first repeat is the one kept, with its capital and the last one's punctuation. A double of a word
    in `keep_doubles` is correct speech (`he had had enough`), so it needs three or more; so does a run joined by a
    comma (`there, there was`). Numbers, digits or spelled out, are never collapsed."""
    keep = {w.strip().lower() for w in keep_doubles}
    parts = [_split(w) for w in words]
    out: Kept = []
    i = 0
    while i < len(words):
        lead, word, _ = parts[i]
        lower = word.lower()
        j = i + 1
        comma = False
        if word and all(c.isalpha() or c == "'" for c in word) and lower not in NUMBER_WORDS:
            while j < len(words):
                prev_trail = parts[j - 1][2]
                next_lead, next_word, _ = parts[j]
                if prev_trail not in ("", ",") or next_lead or next_word.lower() != lower:
                    break
                comma |= prev_trail == ","
                j += 1
        count = j - i
        needed = max(repeat_min, 3) if comma or lower in keep else repeat_min
        if count > 1 and count >= needed:
            out.append((i, lead + word + parts[j - 1][2]))
        else:
            out.extend((k, words[k]) for k in range(i, j))
        i = j
    return out
