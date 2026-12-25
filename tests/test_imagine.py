"""The empty room from an image model, with a pretend OpenRouter on this computer. Nothing here costs anything."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from slipring import imagine
from slipring.imagine import CUT, Imagine, NoRoom, ask, cut_out, distance, fit

KEY = "sk-or-test-not-a-real-key"
ROOM = cv2.GaussianBlur(np.random.default_rng(4).integers(30, 170, (27, 48, 3), np.uint8).repeat(40, 0).repeat(40, 1), (0, 0), 6)
Y, X = np.mgrid[:1080, :1920]
BODY = ((X - 960) / 300) ** 2 + ((Y - 900) / 600) ** 2 < 1
SEATED = np.where(BODY[..., None], (255, 0, 255), ROOM).astype(np.uint8)
OUTLINE = cv2.resize(cv2.erode(BODY.astype(np.uint8), np.ones((21, 21), np.uint8)), (960, 540)).astype(np.float32)  # misses the edges
AWAY = distance([OUTLINE])


def person_in(picture):
    b, g, r = (picture[..., i].astype(int) for i in range(3))
    return bool(((b > 180) & (r > 180) & (g < 90)).any())


@pytest.fixture
def router():
    """Answers with the true room, or with whatever .answer is set to. Keeps what it was sent."""
    class Router(BaseHTTPRequestHandler):
        def do_POST(self):
            server.sent.append((dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            status, body = server.answer
            self.send_response(status), self.end_headers(), self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Router)
    server.sent, server.answer = [], (200, picture_of(ROOM) | {"usage": {"cost": 0.06}})
    server.url = f"http://127.0.0.1:{server.server_port}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown(), server.server_close()


def picture_of(picture):
    return {"data": [{"b64_json": base64.b64encode(cv2.imencode(".png", picture)[1]).decode()}]}


def decoded(url):
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8), cv2.IMREAD_COLOR)


def test_what_is_sent_does_not_depend_on_the_person_at_all():
    someone_else = np.where(BODY[..., None], (0, 255, 0), ROOM).astype(np.uint8)
    assert (cut_out(SEATED, AWAY) == cut_out(someone_else, AWAY)).all()


def test_nothing_of_the_person_is_ever_sent(router):
    assert person_in(SEATED) and not person_in(ROOM)
    ask(cut_out(SEATED, AWAY), AWAY, KEY, url=router.url)
    (headers, body), = router.sent
    sent = [decoded(r["image_url"]["url"]) for r in body["input_references"]]
    assert len(sent) == 1 and not person_in(sent[0])
    beside = AWAY > CUT + 8
    assert abs(sent[0].astype(int) - SEATED)[beside].mean() < 2  # the room beside them is what the model has to go by


def test_the_request_asks_for_privacy_and_says_nothing_about_the_user(router):
    ask(cut_out(SEATED, AWAY), AWAY, KEY, url=router.url)
    headers, body = router.sent[0]
    assert body["provider"] == {"data_collection": "deny", "zdr": True}
    assert set(headers) <= {"Accept-Encoding", "Host", "Authorization", "Content-Type", "User-Agent", "Content-Length", "Connection"}
    assert headers["User-Agent"] == "python" and KEY not in json.dumps(body)


def test_flux_gets_a_mask_white_where_it_may_draw(router):
    ask(cut_out(SEATED, AWAY), AWAY, KEY, "black-forest-labs/flux-3-1-image", router.url)
    mask = decoded(router.sent[0][1]["provider"]["options"]["black-forest-labs"]["mask"])
    assert (mask[BODY] == 255).all() and (mask[AWAY > CUT + 1] == 0).all()


def test_only_the_place_of_the_person_is_taken_from_the_answer():
    photo = fit(cv2.resize(ROOM, (2720, 1530)), SEATED, AWAY)
    assert not person_in(photo) and (photo[AWAY > CUT] == SEATED[AWAY > CUT]).all()
    assert abs(photo.astype(int) - ROOM)[BODY].mean() < 3


def test_a_moved_and_tinted_answer_is_put_right():
    crooked = cv2.warpAffine(ROOM, np.float32([[1.01, 0, -12], [0, 1.01, 8]]), (1920, 1080), borderMode=cv2.BORDER_REPLICATE)
    crooked = np.clip(crooked * np.array([1.08, 0.95, 1.05]), 0, 255).astype(np.uint8)
    error = lambda p: abs(p.astype(int) - ROOM)[BODY].mean()
    assert error(fit(crooked, SEATED, AWAY)) < 0.35 * error(crooked)


def test_another_room_is_refused():
    with pytest.raises(NoRoom, match="different room"):
        fit(255 - ROOM, SEATED, AWAY)


def make(answers, someone=lambda p: False, key=lambda: KEY):
    asked = iter(answers)
    return Imagine("a/model", someone, key, lambda picture, away, key, model: (next(asked), 0.06))


def test_a_drawn_person_is_not_accepted():
    seen = iter([True, False])
    maker = make([ROOM, ROOM], someone=lambda p: next(seen))
    assert not person_in(maker([SEATED] * 5, [OUTLINE] * 5)) and maker.cost == pytest.approx(0.12)
    with pytest.raises(NoRoom, match="person"):
        make([ROOM, ROOM], someone=lambda p: True)([SEATED] * 5, [OUTLINE] * 5)


def test_a_portrait_on_the_wall_is_not_looked_at():
    looked = []
    make([ROOM], someone=lambda p: looked.append(p))([SEATED] * 5, [OUTLINE] * 5)
    assert (looked[0][AWAY > CUT] == 0).all() and looked[0][BODY].any()


@pytest.mark.parametrize("answer, says", [
    ((401, {"error": {"message": "User not found."}}), "did not accept the key"),
    ((402, {"error": {"message": "Insufficient credits"}}), "not enough credit"),
    ((404, {"error": {"message": "No endpoints found"}}), "404: No endpoints found"),
    ((200, {"data": []}), "no picture"), ((200, {"data": [{"b64_json": "aGVsbG8="}]}), "not a picture"),
])
def test_trouble_is_told_in_plain_words_without_the_key(router, answer, says):
    router.answer = answer
    with pytest.raises(NoRoom, match=says) as e:
        ask(cut_out(SEATED, AWAY), AWAY, KEY, url=router.url)
    assert KEY not in str(e.value)


def test_no_connection_is_told():
    with pytest.raises(NoRoom, match="could not be reached"):
        ask(SEATED, AWAY, KEY, url="http://127.0.0.1:9/")


def test_the_key_comes_from_the_environment_or_is_asked_for(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", f" {KEY}\n")
    assert imagine.api_key() == KEY
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(imagine, "KEYCHAIN", "slipring-test-no-such-key")
    with pytest.raises(NoRoom, match="no OpenRouter key"):
        imagine.api_key()


def test_nobody_in_the_picture_is_told():
    with pytest.raises(NoRoom, match="Nobody"):
        make([ROOM])([ROOM] * 5, [np.zeros((540, 960), np.float32)] * 5)
