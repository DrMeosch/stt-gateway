from itertools import pairwise

from stt_gateway.pieces import Cuts, Pause, Word, own_words, pauses, plan, window

from .conftest import s

# Values of the tests' own, not the configured ones.
CUTS = Cuts(target=s(10), max=s(16), min=s(3))


def pause(at: float, length: float) -> Pause:
    return Pause(at=s(at), length=s(length))


def secs(pieces: list[tuple[float, float]]) -> list[tuple[int, int]]:
    return [(s(a), s(b)) for a, b in pieces]


def test_pauses_lie_between_segments():
    assert pauses([(0, 100), (300, 500), (500, 600), (650, 700)]) == [
        Pause(at=200, length=200),
        Pause(at=625, length=50),
    ]
    assert pauses([]) == []
    assert pauses([(10, 20)]) == []


def test_audio_up_to_the_target_is_one_piece():
    found = [pause(4, 1), pause(9, 1)]
    assert plan(s(10), found, CUTS) == secs([(0, 10)])
    assert plan(s(2), [], CUTS) == secs([(0, 2)])
    assert plan(0, found, CUTS) == []
    assert len(plan(s(10) + 1, found, CUTS)) == 2


def test_cuts_at_the_pause_nearest_the_target():
    # From 0 the target is 10 s: 9 s is as near as 11 s, and stopping short costs less than running over.
    found = [pause(9, 0.5), pause(11, 0.5), pause(21, 0.5), pause(33, 0.5)]
    assert plan(s(40), found, CUTS) == secs([(0, 9), (9, 21), (21, 33), (33, 40)])


def test_a_long_pause_beats_a_short_one_nearer_the_target():
    found = [pause(9, 0.3), pause(12, 1.5), pause(13, 0.3)]
    assert plan(s(20), found, CUTS) == secs([(0, 12), (12, 20)])
    # Up to a second; beyond it only the distance counts.
    found = [pause(11, 1), pause(12, 9)]
    assert plan(s(20), found, CUTS) == secs([(0, 11), (11, 20)])


def test_hard_cut_at_the_maximum_without_a_pause():
    assert plan(s(40), [], CUTS) == secs([(0, 16), (16, 32), (32, 40)])
    # Pauses too early, too late or leaving too little at the end are not used.
    found = [pause(2, 1), pause(17, 1), pause(18.5, 1)]
    assert plan(s(20), found, CUTS) == secs([(0, 16), (16, 20)])


def test_a_hard_cut_leaving_too_little_goes_halfway():
    # After 16 s, 14 s remain: a cut at the maximum would leave nothing.
    assert plan(s(30), [], CUTS) == secs([(0, 16), (16, 23), (23, 30)])
    assert plan(s(14), [], CUTS) == secs([(0, 7), (7, 14)])


def test_pieces_cover_everything_within_the_limits():
    found = []
    x = 0.7
    while x < 200:
        found.append(pause(x, (x * 7) % 1.3))
        x += 0.4 + (x * 13) % 9
    for total in [10.5, 14, 16.5, 19, 26, 31.9, 47, 99, 200]:
        for some in [found, [], found[:3]]:
            pieces = plan(s(total), some, CUTS)
            assert pieces[0][0] == 0
            assert pieces[-1][1] == s(total)
            assert all(a[1] == b[0] for a, b in pairwise(pieces))
            assert all(CUTS.min <= end - start <= CUTS.max for start, end in pieces), (total, pieces)


def test_the_window_stays_within_the_audio():
    assert window((10, 20), 100, 5) == (5, 25)
    assert window((3, 20), 100, 5) == (0, 25)
    assert window((80, 98), 100, 5) == (75, 100)
    assert window((0, 100), 100, 5) == (0, 100)


def test_a_piece_keeps_the_words_centred_in_its_own_part_with_shifted_times():
    # Own part 10-20 s of 40 s, sent from 8 s to 22 s.
    heard = [
        Word("before", 0.5, 1.0),
        Word("straddles-start", 1.7, 2.2),
        Word("first", 1.8, 2.4),
        Word("last", 11.5, 12.1),
        Word("straddles-end", 11.8, 12.4),
        Word("after", 13.0, 13.5),
    ]
    kept = own_words(heard, s(8), (s(10), s(20)), s(40))
    assert [w.text for w in kept] == ["first", "last"]
    assert [(w.start, w.end) for w in kept] == [(9.8, 10.4), (19.5, 20.1)]
    # The first and the last piece keep what sticks out at the outer edge.
    edge = [Word("start", 0.0, 0.1), Word("end", 14.0, 14.5)]
    assert [w.text for w in own_words(edge, 0, (0, s(10)), s(10))] == ["start", "end"]


def test_words_heard_twice_in_the_context_are_kept_once():
    # One word every 0.7 s, each 0.5 s long, over 60 s, heard by every piece whose window it overlaps.
    total = s(60)
    every = [Word(f"w{i}", i * 0.7, i * 0.7 + 0.5) for i in range(85)]
    pieces = plan(total, [pause(9.6, 0.4), pause(22.1, 0.6), pause(37, 0.5)], CUTS)
    assert len(pieces) > 2
    joined = []
    for piece in pieces:
        start, end = window(piece, total, s(2))
        offset = start / s(1)
        heard = [
            Word(w.text, max(0.0, w.start - offset), w.end - offset)
            for w in every
            if s(w.end) > start and s(w.start) < end
        ]
        joined += [w.text for w in own_words(heard, start, piece, total)]
    assert joined == [w.text for w in every]
