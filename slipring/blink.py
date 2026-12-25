"""Draws the effect on the GPU. Pictures are 1080p BGR throughout, first row at the top.

An instance belongs to the thread that created it.
"""
import sys

import cv2
import moderngl
import numpy as np

from .state import FADE_FRAMES, Kind, Shot

W, H = 1920, 1080
PINCH = (0.34, 0.86)        # width and height of the pinched silhouette
CENTRE = 0.42               # where the glint sits, from the top of the head to the bottom of the picture

_GLSL = "330 core" if sys.platform == "darwin" else "330"
SHADER = "#version " + _GLSL + """
uniform sampler2D room, live, person, glow;   // glow: r = tight halo, g = wide bloom
uniform int kind, stage;
uniform vec2 centre, pinch;
uniform float share, k;
out vec3 colour;
const vec2 SIZE = vec2(1920, 1080);
const vec3 CORAL = vec3(.55, .5, 1), WHITE = vec3(.97, .98, 1);   // blue, green, red

void main() {
    vec2 p = gl_FragCoord.xy, uv = p / SIZE;
    if (kind == 2) {                                               // shudder
        float e = exp(-k / 2.6) * cos(k * 1.5);
        vec2 q = centre + (p - centre) * (1 + .011 * e) + vec2(0, 3 * e);
        colour = texture(room, q / SIZE).rgb;
    } else if (kind == 1) {                                        // fade
        colour = mix(texture(live, uv).rgb, texture(room, uv).rgb, share);
    } else if (stage == 0) {                                       // body lights up
        float a = texture(person, uv).r, halo = max(texture(glow, uv).r - a, 0);
        colour = mix(texture(live, uv).rgb, WHITE, a * .55) + halo * CORAL * 1.3;
    } else if (stage == 3) {                                       // glint
        vec2 d = abs(p - centre);
        float star = exp(-d.x / 5 - d.y / 170) + exp(-d.y / 4 - d.x / 90) + exp(-dot(d, d) / 900);
        colour = texture(room, uv).rgb + max(star - .004, 0) * (WHITE * .8 + CORAL * .3);
    } else {                                                       // white silhouette, then pinched
        vec2 q = uv;
        if (stage == 2) q = vec2(centre.x + (p.x - centre.x) / pinch.x, SIZE.y + (p.y - SIZE.y) / pinch.y) / SIZE;
        bool inside = q == clamp(q, 0, 1);
        float a = inside ? smoothstep(.1, .85, texture(person, q).r) : 0;
        float bloom = inside ? texture(glow, q).g : 0;
        colour = mix(texture(room, uv).rgb, WHITE, a) + bloom * CORAL * (stage == 1 ? .66 : .825);
    }
}
"""


class Blink:
    def __init__(self):
        if sys.platform == "darwin":
            self._gl = moderngl.create_standalone_context(require=330)
        else:
            self._gl = moderngl.create_standalone_context(backend="egl")
        quad = f"#version {_GLSL}\nvoid main() {{ gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }}"
        self._program = self._gl.program(vertex_shader=quad, fragment_shader=SHADER)
        self._draw = self._gl.vertex_array(self._program, [])
        self._textures = {"room": self._gl.texture((W, H), 3), "live": self._gl.texture((W, H), 3),
                          "person": self._gl.texture((W // 2, H // 2), 1), "glow": self._gl.texture((W // 4, H // 4), 2)}
        for unit, (name, texture) in enumerate(self._textures.items()):
            texture.repeat_x = texture.repeat_y = False
            texture.use(unit)
            self._program[name] = unit
        self._target = self._gl.framebuffer([self._gl.texture((W, H), 3)])
        self._target.use()
        self._centre = (W / 2, H * CENTRE)

    def _set(self, **values):
        for name, value in values.items():
            self._program[name] = value

    def _load_person(self, matte):
        person = cv2.convertScaleAbs(matte, alpha=255)
        small = cv2.resize(person, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        tiny = cv2.resize(small, (W // 8, H // 8), interpolation=cv2.INTER_AREA)  # the wide bloom needs no detail
        wide = cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 7), (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
        self._textures["person"].write(person)
        self._textures["glow"].write(cv2.merge([cv2.GaussianBlur(small, (0, 0), 5.5), wide]))
        body = (small > 127).astype(np.uint8)
        rows = np.flatnonzero(cv2.reduce(body, 1, cv2.REDUCE_MAX))
        if rows.size:
            top = 4 * int(rows[0])
            across = cv2.reduce(body[:H // 8], 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)[0]  # upper half: the head decides, not an arm
            x = 4 * float(np.average(np.arange(W // 4), weights=across)) + 2 if across.any() else W / 2
            self._centre = (x, top + (H - top) * CENTRE)

    def render(self, shot: Shot, room: np.ndarray, live: np.ndarray | None = None, matte: np.ndarray | None = None) -> np.ndarray:
        """One output picture. Refuses live pixels for any shot that must not contain them."""
        if (live is not None) != shot.needs_live:
            raise ValueError(f"{shot} {'needs' if shot.needs_live else 'must not be given'} a live picture")
        if shot.kind is Kind.LIVE:
            return live
        if shot.kind is Kind.ROOM:
            return room
        if matte is not None:
            self._load_person(matte)
        self._textures["room"].write(np.ascontiguousarray(room))
        if live is not None:
            self._textures["live"].write(np.ascontiguousarray(live))
        self._set(kind={Kind.BLINK: 0, Kind.FADE: 1, Kind.SHUDDER: 2}[shot.kind], stage=shot.step, k=float(shot.step),
                  share=(shot.step + 1) / (FADE_FRAMES + 1), centre=self._centre, pinch=PINCH)
        self._draw.render(moderngl.TRIANGLES, vertices=3)
        out = np.empty((H, W, 3), np.uint8)
        self._target.read_into(out, components=3, alignment=1)
        return out

    def close(self):
        self._gl.release()
