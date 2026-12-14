"""The cases of diktat's cleanup tests (src/text.rs) for English."""

import pytest

from stt_gateway.cleanup import clean, collapse_repeats, remove_fillers

# Lists of the tests' own, not the configured ones.
FILLERS = ("uh", "uhm", "umm", "ehm", "erm", "hm", "mhm", "mmm", "um", "ah", "eh", "er")
KEEP = ("had", "that", "is", "on", "in")


def cleaned(text: str, fillers: tuple[str, ...] = FILLERS, repeat_min: int = 2, keep: tuple[str, ...] = KEEP) -> str:
    return " ".join(word for _, word in clean(text.split(), fillers, repeat_min, keep))


def without(text: str, fillers: tuple[str, ...]) -> str:
    return " ".join(word for _, word in remove_fillers(text.split(), fillers))


def test_fillers_go_as_whole_words():
    f = ("um", "uh")
    assert without("so um I think uh yes", f) == "so I think yes"
    # Not inside other words.
    assert without("the umbrella is huh", f) == "the umbrella is huh"
    # A short word in capitals is an abbreviation (ER), not a sound.
    assert without("UM so", f) == "UM so"
    assert without("Um so", f) == "So"


def test_punctuation_and_capitals_are_repaired():
    f = ("um", "uh")
    assert without("Um, hello world", f) == "Hello world"
    assert without("I was, um, thinking", f) == "I was, thinking"
    assert without("That is it, uh. Next one", f) == "That is it. Next one"
    assert without("Done. Uh, next one", f) == "Done. Next one"
    assert without("um", f) == ""
    assert cleaned("Um, uh.") == ""


def test_word_sequences_and_any_case_or_punctuation_of_a_filler():
    f = ("you know", "like")
    assert without("it was, you know, like really good", f) == "it was, really good"
    assert without("you are right", f) == "you are right"
    assert without("um yes, you know, it works", ("UM,", "You Know")) == "yes, it works"
    # The longest filler that matches is the one removed.
    assert without("you know it", ("you", "you know")) == "it"
    # Empty fillers match nothing.
    assert without("um yes", ()) == "um yes"
    assert without("um yes", ("", "  ")) == "um yes"


@pytest.mark.parametrize(
    "said, written",
    [
        ("Um, so I think we should, um, go.", "So I think we should, go."),
        ("So uh I was thinking uh about it.", "So I was thinking about it."),
        ("Ummm, I don't know.", "I don't know."),
        ("Hmmm, let me see.", "Let me see."),
        ("Uh... I forgot.", "I forgot."),
        ("Er, the meeting is at ten.", "The meeting is at ten."),
        ("Ah, okay, eh, I see.", "Okay, I see."),
        ("Uh-huh, that's right.", "Uh-huh, that's right."),
        ("Mm-hmm, yes.", "Mm-hmm, yes."),
        ("I was um- thinking about it.", "I was thinking about it."),
        ("I I I think the the problem is here.", "I think the problem is here."),
        ("We we need to to fix this.", "We need to fix this."),
        ("I, I, I think so.", "I think so."),
        ("Um. Um. Okay.", "Okay."),
        ("I like it.", "I like it."),
        ("Do you know the way?", "Do you know the way?"),
        (
            "Yes, we we only had uh breakfast. Uh then we uh um painted uh the fence.",
            "Yes, we only had breakfast. Then we painted the fence.",
        ),
    ],
)
def test_handy_comparison(said, written):
    assert cleaned(said) == written


@pytest.mark.parametrize("filler", ["Ummm", "Uum", "UMMMM", "Hmmmm", "Hhm", "Mmmm", "Uhhh", "Ehhm"])
def test_held_sounds_are_their_filler(filler):
    assert cleaned(f"{filler}, let me see.") == "Let me see."


def test_real_words_are_not_held_sounds():
    # Only vowels, h and m stretch: "err" is a word, "er" a filler.
    for text in [
        "To err is human.",
        "It is 5 mm wide.",
        "Summer is here.",
        "The hum of the fridge.",
        "Hummus and ham.",
        "Ohm's law.",
        "Ahead, the man.",
    ]:
        assert cleaned(text) == text
    # Letters an entry already doubles may be held longer, not shorter.
    assert without("mm mmmm err errrr ok", ("mmm", "errr")) == "mm err ok"


def test_hyphenated_interjections_stay_whole():
    for text in ["Uh-huh, right.", "Mm-hmm, yes.", "Uh-uh, no."]:
        assert cleaned(text) == text
    # Listed, they go as one word.
    listed = (*FILLERS, "uh-huh", "mm-hmm")
    assert cleaned("Uh-huh, right.", listed) == "Right."
    assert cleaned("So, mm-hmm, yes.", listed) == "So, yes."


def test_abbreviations_and_units_are_not_fillers():
    for text in ["We went to the ER last night.", "A 100 Ah battery.", "A 5 um gap.", "The HM Treasury report."]:
        assert cleaned(text) == text
    assert cleaned("The, UMMMM, report.") == "The, report."
    assert cleaned("At 10, um, noon.") == "At 10, noon."
    assert cleaned("It costs 50 uh dollars.") == "It costs 50 dollars."


@pytest.mark.parametrize(
    "said, written",
    [
        ("I I I think so.", "I think so."),
        ("I, I, I think so.", "I think so."),
        ("the the problem", "the problem"),
        ("We we need to to fix this.", "We need to fix this."),
        ("It was was.", "It was."),
        ("Go to to, the end", "Go to, the end"),
        ("(the the) end", "(the) end"),
        ("don't don't do it", "don't do it"),
        # A filler between repeats goes first.
        ("I um I uh I think", "I think"),
    ],
)
def test_repeated_words_collapse(said, written):
    assert cleaned(said) == written


@pytest.mark.parametrize(
    "text",
    [
        "Stop. Stop.",
        "Yes! yes",
        "Room 10 10.",
        "the, (the end)",
        "Uh-huh uh-huh",
        "one two one two",
        # Doubles that are correct speech.
        "He had had enough.",
        "I know that that is true.",
        "What it is is a mess.",
        "Turn it on on Monday.",
        "Hand it in in time.",
        # Doubles joined by a comma.
        "When I got there, there was nobody.",
        "I told you, you should go.",
        "If you can, can you send it?",
        "I, I think so.",
        # Spelled-out numbers.
        "Call nine one one.",
        "Call nine one one one.",
    ],
)
def test_what_stays_as_it_was_said(text):
    assert cleaned(text) == text


def test_three_of_a_kept_double_or_joined_by_commas_collapse():
    assert cleaned("He had had had enough.") == "He had enough."
    assert cleaned("I I, I think so.") == "I think so."


def test_the_repeat_threshold():
    assert cleaned("the the end", repeat_min=3) == "the the end"
    assert cleaned("I I I think", repeat_min=3) == "I think"
    assert cleaned("He had had had it", repeat_min=3) == "He had it"
    # Another keep list replaces the doubles kept.
    assert cleaned("very very good", keep=("very",)) == "very very good"
    assert cleaned("he had had it", keep=("very",)) == "he had it"


def test_each_kept_word_is_one_of_the_words_said():
    words = "That is it, uh. Um, so I I, I think.".split()
    assert clean(words, FILLERS, 2, KEEP) == [(0, "That"), (1, "is"), (2, "it."), (5, "So"), (6, "I"), (9, "think.")]
    # The first of a run is the word kept, with the last one's punctuation.
    assert collapse_repeats(["the", "the,", "end"], 2, KEEP) == [(0, "the,"), (2, "end")]
