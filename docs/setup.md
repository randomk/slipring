# System setup

Linux only. For a MacBook, follow [setup-macos.md](setup-macos.md).

## Virtual camera
Close any program using a camera, then, from this folder:

    sudo install -m 644 system/slipring-camera.conf /etc/modprobe.d/slipring-camera.conf
    echo v4l2loopback | sudo tee /etc/modules-load.d/slipring-camera.conf
    sudo modprobe -r v4l2loopback; sudo modprobe v4l2loopback

Check with `v4l2-ctl --list-devices`: "Slipring" should be `/dev/video43`.

**Already using v4l2loopback**, for OBS or your camera's own software? Do not install that file: look for an existing one in
`/etc/modprobe.d/` or `/usr/lib/modprobe.d/`, and add 43 and Slipring to its lists instead.
[system/obsbot-virtual-camera.conf](../system/obsbot-virtual-camera.conf) shows this for the OBSBOT software.

If `modprobe -r` says the module is in use, find the program with `fuser -v /dev/video43`, close it, and retry.

To undo:

    sudo rm /etc/modprobe.d/slipring-camera.conf /etc/modules-load.d/slipring-camera.conf
    sudo modprobe -r v4l2loopback

## The slipring command
Lets you run `slipring` from anywhere, if `~/.local/bin` is on your PATH:

    mkdir -p ~/.local/bin && ln -s "$PWD/.venv/bin/slipring" ~/.local/bin/slipring

## Hotkeys
Bind three free keys to these commands in your desktop's settings. Use full paths: hotkeys often do not see your PATH.

    ~/.local/bin/slipring toggle
    ~/.local/bin/slipring retake
    ~/.local/bin/slipring mute

In `~/.config/hypr/hyprland.conf`, for example:

    bind = SUPER, X, exec, ~/.local/bin/slipring toggle
    bind = SUPER SHIFT, X, exec, ~/.local/bin/slipring retake
    bind = SUPER, M, exec, ~/.local/bin/slipring mute

## Removing the virtual mic
Slipring-Mic stays after quitting, so a call keeps its voice. It goes away at the next login, or with:

    uv run python tools/ping_test.py down
