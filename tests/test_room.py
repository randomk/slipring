import numpy as np
import pytest

from slipring.room import ChangeWatch, RoomCapture, RoomMatch, match_gain

SHAPE = (1080, 1920, 3)
NOBODY = np.zeros((540, 960), np.float32)
SCENE = np.random.default_rng(2).integers(40, 180, (27, 48, 3), np.uint8).repeat(40, 0).repeat(40, 1)


def person(x0, x1, y0=100):
    m = NOBODY.copy()
    m[y0:, x0:x1] = 1
    return m


def noisy(seed):
    return np.clip(SCENE + np.random.default_rng(seed).integers(-6, 7, (1080, 1920, 1)), 0, 255).astype(np.uint8)


FRAMES = [noisy(i) for i in range(3)]


def feed(capture, matte, seconds, start=0.0, frame=lambda i: FRAMES[i % 3]):
    """Run at 10 frames a second. Returns (time, photo) of the first photo, or None."""
    for i in range(round(seconds * 10)):
        photo = capture.update(frame(i), matte, start + i / 10)
        if photo is not None:
            return start + i / 10, photo


def test_waits_one_second_still_and_empty():
    at, photo = feed(RoomCapture(), NOBODY, 3)
    assert at == pytest.approx(1.0, abs=0.11)
    assert abs(photo.astype(int) - SCENE).mean() < abs(FRAMES[0].astype(int) - SCENE).mean()  # noise averaged down


def test_person_blocks_capture():
    capture = RoomCapture()
    assert feed(capture, person(400, 600), 3) is None
    assert feed(capture, NOBODY, 0.9, start=3.0) is None
    assert feed(capture, NOBODY, 1.0, start=3.9) is not None


def test_person_at_frame_edge_blocks_capture():
    assert feed(RoomCapture(), person(945, 960, 400), 3) is None


def test_a_few_stray_outline_pixels_do_not_block():
    m = NOBODY.copy()
    m[300:306, 500:506] = 1
    assert feed(RoomCapture(), m, 3) is not None


def test_moving_scene_blocks_capture():
    def swinging(i):
        f = FRAMES[0].copy()
        f[400:600, 300 + 40 * (i % 5):420 + 40 * (i % 5)] = 250  # a chair still turning
        return f
    assert feed(RoomCapture(), NOBODY, 3, frame=swinging) is None


def test_lights_moving_outside_a_window_do_not_block_and_are_removed():
    def passing_car(i):
        f = FRAMES[i % 3].copy()
        f[480:520, 40 * (i % 9):40 * (i % 9) + 60] = 255
        return f
    _, photo = feed(RoomCapture(), NOBODY, 3, frame=passing_car)
    assert abs(photo.astype(int) - SCENE).max() < 30


def test_gain_matches_the_light():
    live = np.clip(SCENE * np.array([1.1, 1.05, 0.9]), 0, 255).astype(np.uint8)
    assert match_gain(live, SCENE, NOBODY) == pytest.approx([1.1, 1.05, 0.9], abs=0.02)


def test_gain_ignores_person_and_blown_highlights():
    live = np.clip(SCENE * 1.1, 0, 255).astype(np.uint8)
    live[200:, 600:1300] = 5            # the person
    room = SCENE.copy()
    room[:500, :500] = live[:500, :500] = 255  # a lamp
    assert match_gain(live, room, person(300, 650)) == pytest.approx([1.1] * 3, abs=0.02)


def test_gain_is_clamped():
    assert (match_gain(SCENE, SCENE // 4, NOBODY) == 1.25).all()
    assert match_gain(SCENE // 4, SCENE, NOBODY) == pytest.approx([0.8] * 3)


def test_gain_without_anything_to_compare_is_neutral():
    assert (match_gain(SCENE, SCENE, np.ones_like(NOBODY)) == 1).all()


def test_matched_room_drifts_without_popping():
    match = RoomMatch(SCENE)
    brighter = np.clip(SCENE * 1.2, 0, 255).astype(np.uint8)
    match.update(SCENE, NOBODY, 0.0)
    assert (match.photo() == SCENE).all()
    levels = [match.photo().mean()]
    for i in range(1, 80):
        match.update(brighter, NOBODY, i / 10)
        levels.append(match.photo().mean())
    steps = np.diff(levels) / levels[0]
    assert steps.max() < 0.02
    assert levels[-1] == pytest.approx(brighter.mean(), rel=0.02)


def test_first_match_is_immediate():
    match = RoomMatch(SCENE)
    match.update(np.clip(SCENE * 1.1, 0, 255).astype(np.uint8), NOBODY, 5.0)
    assert match.photo().mean() == pytest.approx(SCENE.mean() * 1.1, rel=0.02)


def test_change_warning_needs_three_seconds():
    watch = ChangeWatch()
    moved = np.clip(SCENE.astype(int) + 40, 0, 255).astype(np.uint8)
    assert not any(watch.update(SCENE, SCENE, NOBODY, i / 10) for i in range(50))
    results = [watch.update(moved, SCENE, NOBODY, 5 + i / 10) for i in range(40)]
    assert results.index(True) in (30, 31)
    assert not watch.update(SCENE, SCENE, NOBODY, 9.1)


def test_change_warning_ignores_the_person():
    live = SCENE.copy()
    live[200:, 600:1300] = 255
    watch = ChangeWatch()
    assert not any(watch.update(live, SCENE, person(300, 650), i / 10) for i in range(50))


def test_says_where_it_still_sees_someone():
    capture = RoomCapture()
    feed(capture, person(0, 60, 440), 1)
    assert "someone" in capture.blocked and "bottom left" in capture.blocked


def test_says_where_something_moves():
    def curtain(i):
        f = FRAMES[0].copy()
        f[0:300, 1600 + 40 * (i % 4):1720 + 40 * (i % 4)] = 250
        return f
    capture = RoomCapture()
    feed(capture, NOBODY, 1, frame=curtain)
    assert "moving" in capture.blocked and "top right" in capture.blocked


def test_says_when_the_whole_picture_changes():
    capture = RoomCapture()
    feed(capture, NOBODY, 1, frame=lambda i: np.full(SHAPE, 60 + 20 * (i % 3), np.uint8))
    assert "whole picture" in capture.blocked


def test_nothing_blocks_an_empty_still_room():
    capture = RoomCapture()
    feed(capture, NOBODY, 0.5)
    assert capture.blocked == ""


@pytest.mark.parametrize("face, seconds, taken", [(False, 4.8, None), (False, 6, 5.0), (True, 12, None)])
def test_a_chair_shaped_like_a_person_only_delays_the_photo(face, seconds, taken):
    chair, capture = person(400, 600), RoomCapture()
    at = next((i / 10 for i in range(round(seconds * 10)) if capture.update(FRAMES[i % 3], chair, i / 10, face) is not None), None)
    assert at == (taken if taken is None else pytest.approx(taken, abs=0.11))


def test_someone_who_turned_away_is_not_furniture():
    def swaying(i):
        f = FRAMES[i % 3].copy()
        f[200:, 800 + 12 * (i % 4):1200 + 12 * (i % 4)] = 20
        return f
    capture = RoomCapture()
    assert not any(capture.update(swaying(i), person(400, 600), i / 10, False) is not None for i in range(120))
