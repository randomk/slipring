"""Try the ping in a real call.   up | pings [count] | selfcheck | down"""
import subprocess
import sys
import tempfile
import time

import numpy as np

from slipring.audio import MIC, BUS, Player, VirtualMic
from slipring.config import load
from slipring.sounds import RATE

settings = load()  # whichever sounds are configured
mic = VirtualMic(settings.mic)
action = sys.argv[1] if len(sys.argv) > 1 else "pings"

if action == "down":
    mic.down()
    print("Slipring Mic removed.")
    sys.exit()
mic.up()
if action == "up":
    print("Slipring Mic is ready.")
elif action == "pings":
    count, player = int(sys.argv[2]) if len(sys.argv) > 2 else 10, Player()
    time.sleep(1)
    for i in range(count):
        print(f"{i + 1} of {count}: {'arrive' if i % 2 else 'vanish'}", flush=True)
        player.play(settings.arrive if i % 2 else settings.vanish)
        time.sleep(3)
    player.close()
elif action == "selfcheck":  # voice muted throughout; the capture is deleted on exit
    mic.mute_voice(True)
    captured = tempfile.TemporaryFile()  # a pipe would fill up and stall the recording
    try:
        player = Player(targets=(BUS,))
        if sys.platform == "darwin":
            import sounddevice as sd
            heard_blocks = []

            def grab(indata, frames, time_info, status):
                heard_blocks.append(indata[:, 0].copy())

            rec = sd.InputStream(device=MIC, channels=1, samplerate=RATE, dtype="float32", callback=grab)
            rec.start()
            time.sleep(1.5)
            player.play(settings.vanish)
            time.sleep(1.5)
            rec.stop()
            rec.close()
            heard = np.concatenate(heard_blocks) if heard_blocks else np.zeros(0, np.float32)
        else:
            rec = subprocess.Popen(["pw-cat", "--record", "--raw", "--format=f32", "--channels=1", f"--rate={RATE}",
                                    "--latency=10ms", f"--target={MIC}", "-"], stdout=captured)
            time.sleep(1.5)
            player.play(settings.vanish)
            time.sleep(1.5)
            rec.terminate()
            rec.wait()
            captured.seek(0)
            heard = np.frombuffer(captured.read(), np.float32)
        player.close()
    finally:
        mic.mute_voice(False)
    peak = np.abs(heard).max() if len(heard) else 0
    at = int(np.abs(heard).argmax()) if len(heard) else 0
    part = heard[at:at + RATE // 4]
    hz = np.fft.rfftfreq(len(part), 1 / RATE)[np.abs(np.fft.rfft(part)).argmax()] if len(part) else 0
    print(f"heard {len(heard) / RATE:.2f}s, peak {peak:.2f}, main tone {hz:.0f} Hz")
