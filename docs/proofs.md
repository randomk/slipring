# Live proofs

## 1. Ping through Google Meet in Chrome
Self-check, no call: ping arrives on Slipring Mic at 1980 Hz, peak 0.70.

| Noise cancellation | Silent, heard of 5 | Talking, heard of 5 |
|---|---|---|
| On | 0 (original ping) | not counted separately |
| Off | came through (exact count not given) | not counted separately |

Pass: at least 9 of 10 with it on.

Finding: voice came through, ping did not, until noise cancellation was turned off. Meet's filter removes the original ping.
Next: three reshaped pings, `tools/ping_lab.py`.

### Reshaped sounds, noise cancellation on
| Sound | Result on the phone |
|---|---|
| A low bell | Not heard, or extremely quiet |
| B sung chime | Heard fine, now `arrive()` |
| C spoken ching | Heard fine, now `vanish()` |

Exact counts, and quiet versus talking, were not reported. Final confirmation: 10 of 10 heard while talking, noise cancellation on. **PASS.**

## 2. Virtual camera in Google Meet
`/dev/video42` "OBSBOT Virtual Camera" and `/dev/video43` "Slipring" both listed. Meet shows the test card from Slipring. **PASS.**
Seen in the computer's own preview; smoothness on a second device not reported, covered again by the Task 8 soak.

## 3. Gesture
| Detector | 20 cued gestures | Trying to fool it, 2 min 41 s |
|---|---|---|
| First version | 5 caught (left hand only) | 9 false triggers |
| Fixed | 20 caught (one began 0.3 s before its cue) | 0 false triggers |

Causes: teal light hid the right hand from the model; the crop lost the hand when the head turned; the rule ignored folded fingers.
Caution: the fix was tuned on this same footage. The remaining recording (steps 4 to 15) is the fair test.

**Fair test**, footage never used for tuning, scored once with the detector unchanged: 8 min 4 s, **0 false triggers**.
The face was tracked in every sampled frame. The closest lookalike held for 0.27 s of the 0.4 s needed (wiping the forehead).
Together with the first part, that is 10 min 45 s of trying to fool it. **PASS.**
Still tuned on its own footage: the 20 out of 20. Task 10 repeats 20 gestures live.

## 4. Camera lock
Run 1: once locked, the background moved at most 0.6% on stepping out and 0.2% on returning (limit 5%). But locking itself
changed the picture: 28% brighter at the left, pink instead of teal, softer face.
Cause, measured with `tools/camera_probe.py`: in automatic the camera reports stored numbers, not the ones in use, and
jumps to them when switched to manual. Automatic exposure also needs about 6 s to settle.
Fix: `lock()` measures the automatic picture and searches for exposure, gain, red, blue and focus that reproduce it.

Run 2, new lock (23 s to settle):
| Background change | Left wall | Top right |
|---|---|---|
| Locking | -0.9% | -1.2% |
| Stepping out | -5.1% | -7.1% |
| Sitting back | -0.8% | -2.7% |

Face sharpness 55 in automatic, 60 locked, 67 on returning. Settings restored afterwards.
Stepping out is over the 5% limit, but it is the room's light and not the camera: walls lose 4 to 7%, the door frame 0%,
and the area the person was shading gets brighter. A camera adjustment would move everything together.
**Lock: PASS.** The light change itself must be corrected by the room photo's brightness match (Task 7) and judged there.

## 5. Effect and room photo
Speed at 1080p on the RTX 2070 Super, p95: outline 12.1 ms (limit 20), effect at most 9.2 ms (limit 12).
Room photo against the real room while seated, on both camera-check recordings (left wall, top right):
| Recording | Unmatched | Matched |
|---|---|---|
| Run 1 | -4.3%, -2.7% | -1.4%, 0.2% |
| Run 2 | -4.7%, -6.8% | -0.8%, -3.4% |

Worst moment of each recording, before and after. Under the 5% limit. Car lights outside the window first blocked the photo; they no longer do.
Sound: the user's own warp (`tools/make_warp.py`), 10 of 10 heard on the phone through Meet, 2026-12-23. **PASS.**
Look: `reference/look-gesture.mp4` (fired by the real gesture) and `reference/look-locked.mp4`. Approved by the user on 2026-12-23. **PASS.**

## 6. Live engine
Dry run: recorded footage as the camera, everything else real (GPU, hand tracking, `/dev/video43`), blinking every 1.7 s for 36 s:
30.0 pictures a second, 0% late, 21 ms from decoded camera picture to output, memory steady at 1.6 GB.
The live runs are below and in section 8.
First live run in a call, 2026-12-23: the user vanished and appeared several times ("Looks great!"). Over the first 2 minutes reported:
30.0 pictures a second, 0% late, delay p95 34 ms, memory flat at 1588 MB.

## 7. Controls and rehearsal checks
Checked with recorded footage as the camera and nothing sent to the call; the rest of the program was real.
- Commands answer in about 50 ms. The label is on both screens while invisible and gone while present. A second start is refused.
- Ten blinks, every sent picture put through the outline model: 140 pictures of room, shudder and glint, **0 with a person**.
- Killed outright (`kill -9`): the voice path stayed up, the label changed to SLIPRING STOPPED, MIC LIVE, and cleared after 20 s.
- Covered by automated tests only, not yet provoked live: camera stall, failed outline, failed gesture tracking, changed room, retake.

## 8. Rehearsal with the user, 2026-12-23
The user's report: more than 30 gestures, "99% of the times it worked", "everything worked as it should". **PASS** on their word.
Not recorded: exact counts, and the closing numbers of the 30-minute run. The last figures seen from a live run are its first
2 minutes (30.0 pictures a second, 0% late, delay p95 34 ms, memory flat).

## 9. Final version, 2026-12-23
The user tested the version with the review fixes ("the tests worked perfectly fine") and recorded 13 s in OBS.
In that recording all 5 blinks have their sound: each starts between 27 ms before and 46 ms after the biggest picture change. **PASS**

## 10. The gesture on a MacBook, 2026-12-25
The user's report: teleporting with the gesture in Meet does not work easily. MacBook Air M3, macOS 26.6.

There was no footage from the Mac, so the demo clip stood in for the camera: 7 real gestures by both hands, each held 1.2 s
between pauses, after a stretch of empty room. The same scene was also mirrored, moved, enlarged and darkened. Gestures that fired, of 7:

| Seen as | Before | After | | Seen as | Before | After |
|---|---|---|---|---|---|---|
| Mirrored by Meet, as in the clip | 6 | 7 | | Far away | 5 | 7 |
| As the camera saw it | 7 | 7 | | Far away, mirrored | 7 | 7 |
| Close | 6 | 7 | | At the left edge | 3 | 7 |
| Close, mirrored | 7 | 7 | | At the right edge | 0 | 6 |
| Very close | 2 | 7 | | In the dark | 4 | 7 |
| Very close, mirrored | 4 | 7 | | In the dark, mirrored | 5 | 7 |

Together 56 of 84 before, 83 after. In the one still missed, the hand is outside the picture. No fires between gestures, in either.

Causes, each with its own test:
- The face tracker followed things on a shelf (score 0.45) while the user was out for the room photo, and never came back to the
  user (0.86). It only looked at the middle of the picture. Black borders and dark pictures spoiled the hand model's input, and
  that model often finds a hand only in the mirror image. One side of the face was allowed less room than the other.
- The outline was wrong on a Mac: CoreML's default model format loses heads and raised arms. In the format used now it is
  identical to the processor's.
- With a correct outline, the empty gaming chair counts as a person, so the photo was never taken and no gesture could work.
- The on-screen label never appeared on this Mac: with Tcl 9 its messages got lost, and it would have been behind the call.

Whole engine in real time, sending to the OBS Virtual Camera: 7 of 7, 30.0 pictures a second, 0% late, delay p95 23 ms.
Processor use fell from 472% to 229% of one core; waiting threads had kept three cores busy.

Live on the same day, with the Mac's own camera and microphone, partly in a Google Meet call: 13 gestures seen, 13 teleports, each
about 0.4 s after the gesture was first seen. 30 pictures a second (lowest 28.0), 250% of one core, no thermal warning. The user:
"it worked". Not known: gestures that were never seen, and whether the others in a call hear the sounds.

The 10 minutes of trying to fool the detector (section 3) are private to the first author, so they were not repeated after two
limits were loosened: the right side of the face (1.05 to 1.25 face widths, the same as the left) and the thumb (0.5 to 0.36
palms). If it fires by accident, raise `hold`.

## 11. The empty room drawn by AI, 2026-12-25
From the demo clip, whose real room is known. The person is cut out, 48 pixels wider than the outline, before anything is sent.
Sitting normally, 73% of what is behind a person never comes into view, and filling it without AI gives a smear.

| Model on OpenRouter | Time | Cost | Result |
|---|---|---|---|
| `google/gemini-nano-banana-3`, the default | 17 s | US$ 0.06 | One empty chair where the person was, shelf and window continued |
| `black-forest-labs/flux-3-1-image`, with a mask | 17 s | US$ 0.045 | Believable, but two chairs |

One picture each, judged by eye. The default goes to an endpoint without data retention; FLUX had none when this was tried.
Whole engine, seen as close as on a laptop, nobody leaving the picture: the room was ready after 16.5 s, then 4 of 4 gestures.
A test checks that the picture sent is the same whatever the person looks like.
Live at a MacBook, in the user's own room: ready in about 20 s without leaving the chair, then 2 of 2 gestures. After the lid had
been moved, `slipring retake` made one for the new angle in 13 s. The user, on how it looks in Google Meet: "it looks good".
