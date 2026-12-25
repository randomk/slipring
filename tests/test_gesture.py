import numpy as np
import pytest

from slipring.gesture import Box, Event, HoldDetector, is_pose, pick_face

FACE = Box(800, 300, 200, 200)


def run(segments, rate=30, **kw):
    """segments: (pose, seconds) pairs. Returns the events and their times."""
    d, t, out = HoldDetector(**kw), 0.0, []
    for pose, seconds in segments:
        for _ in range(round(seconds * rate)):
            e = d.update(pose, t)
            if e:
                out.append((e, round(t, 2)))
            t += 1 / rate
    return out


def names(events):
    return [e for e, _ in events]


def test_fires_once_per_hold():
    assert names(run([(False, 1), (True, 2)])) == [Event.HOLD_START, Event.FIRE]


def test_short_hold_abandons():
    assert names(run([(True, 0.3), (False, 1)])) == [Event.HOLD_START, Event.ABANDON]


def test_rearms_only_after_half_second_away():
    assert names(run([(True, 1), (False, 0.4), (True, 1)])).count(Event.FIRE) == 1
    assert names(run([(True, 1), (False, 0.7), (True, 1)])).count(Event.FIRE) == 2


@pytest.mark.parametrize("rate", [10, 30])
def test_hold_uses_time_not_frames(rate):
    fired = [t for e, t in run([(True, 1)], rate=rate) if e is Event.FIRE]
    assert fired == [pytest.approx(0.4, abs=0.04)]


def test_one_dropped_detection_does_not_abandon():
    assert names(run([(True, 0.2), (False, 1 / 30), (True, 0.5)])) == [Event.HOLD_START, Event.FIRE]


def hand(tip, spread=10):
    """An upright hand: wrist below, index and middle fingertips together at `tip`."""
    p = np.zeros((21, 2))
    p[:] = (tip[0], tip[1] + 120)
    p[0], p[9] = (tip[0], tip[1] + 200), (tip[0], tip[1] + 100)
    p[8], p[12] = (tip[0] - spread / 2, tip[1]), (tip[0] + spread / 2, tip[1])
    return p


def test_pose_at_forehead():
    assert is_pose(hand((850, 320)), FACE)


def test_pose_needs_tips_near_this_face():
    assert not is_pose(hand((850, 320)), Box(100, 700, 200, 200))


def test_spread_fingers_are_not_the_pose():
    assert not is_pose(hand((850, 320), spread=90), FACE)


def test_hand_at_chin_is_not_the_pose():
    assert not is_pose(hand((900, 480)), FACE)


def test_pointing_down_is_not_the_pose():
    h = hand((850, 320))
    h[:, 1] = 640 - h[:, 1]
    assert not is_pose(h, FACE)


def test_follows_the_same_person_not_a_passer_by():
    me, visitor = Box(800, 300, 200, 200), Box(200, 700, 260, 260)
    assert pick_face([visitor, me], previous=Box(810, 305, 200, 200)) == me


def test_first_face_is_the_largest():
    assert pick_face([Box(0, 0, 50, 50), FACE], previous=None) == FACE


def test_no_faces():
    assert pick_face([], previous=FACE) is None


def test_holding_glasses_is_not_the_pose():
    h = hand((850, 320))
    h[4] = h[8] + (20, 10)  # thumb pinches the index finger
    assert not is_pose(h, FACE)


def test_open_hand_is_not_the_pose():
    h = hand((850, 320))
    h[16], h[20] = h[12] + (20, 5), h[12] + (40, 15)  # ring and little fingers raised too
    assert not is_pose(h, FACE)


def test_a_gap_without_pictures_restarts_the_hold():
    d = HoldDetector()
    assert d.update(True, 0.0) is Event.HOLD_START
    assert d.update(True, 5.0) is None  # nothing is known about the time between
    assert d.update(True, 5.3) is None
    assert d.update(True, 5.4) is Event.FIRE


def test_slow_tracking_still_fires():
    d = HoldDetector()
    assert [d.update(True, t) for t in (0, 0.33, 0.66)] == [Event.HOLD_START, None, Event.FIRE]


@pytest.mark.parametrize("x, seen", [(755, True), (1045, True), (740, False), (1060, False)])
def test_both_sides_of_the_face_count_the_same(x, seen):
    assert is_pose(hand((x, 320)), FACE) is seen


def test_a_hand_seen_from_its_edge_is_still_the_pose():
    h = hand((850, 320))
    h[4] = h[8] + (0, 42)  # from there the thumb seems close to the fingers, though it does not touch them
    assert is_pose(h, FACE)


def test_a_tiny_hand_is_imagined():
    h = hand((850, 320))
    assert not is_pose(h[8] + (h - h[8]) * 0.3, FACE)


ME, LAMP = Box(800, 280, 264, 264, 0.85), Box(420, 180, 190, 190, 0.5)


def test_coming_back_wins_over_a_lamp_that_looked_like_a_face():
    """While the user is out for the room photo, a lamp may be all there is to follow."""
    assert pick_face([LAMP], previous=None) == LAMP
    assert pick_face([LAMP, ME], previous=LAMP) == ME


def test_a_hidden_face_is_waited_for():
    colleague = Box(1300, 300, 250, 250, 0.85)
    assert pick_face([LAMP, colleague], previous=ME) is None


def test_a_face_that_moved_while_it_was_hidden_is_found_again():
    moved = ME._replace(x=ME.x + 300)
    assert pick_face([LAMP, moved], previous=ME, unseen=0.03) is None  # nobody is that fast
    assert pick_face([LAMP, moved], previous=ME, unseen=0.3) == moved


def test_a_lamp_beside_the_user_is_not_the_user():
    assert pick_face([LAMP, ME], previous=ME) == ME


def pattern(shown, seconds, rate=30):
    """Repeats e.g. "x.x" for some seconds: x is a picture with the pose."""
    return [(shown[i % len(shown)] == "x", 1 / rate) for i in range(round(seconds * rate))]


def test_a_flickering_detection_still_fires():
    assert names(run(pattern("xxxx.", 1))) == [Event.HOLD_START, Event.FIRE]


def test_a_pose_that_is_mostly_missing_never_fires():
    assert Event.FIRE not in names(run(pattern("x..", 3)))


def test_a_shaky_start_does_not_delay_a_steady_hold():
    fired = [t for e, t in run([*pattern("x..", 1), (True, 1)]) if e is Event.FIRE]
    assert fired == [pytest.approx(1.3, abs=0.1)]


def test_a_long_meeting_does_not_fill_the_memory():
    d = HoldDetector()
    for i in range(30 * 600):
        d.update(False, i / 30)
    assert len(d._recent) < 20
