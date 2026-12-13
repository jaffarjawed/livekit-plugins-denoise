---
title: livekit-plugins-denoise
---

# livekit-plugins-denoise

Self-hosted noise suppression and acoustic echo cancellation for
[LiveKit](https://livekit.io) SIP voice agents. MIT licensed.

- Removes background noise with DeepFilterNet3 or low-latency WebRTC noise
  suppression.
- Removes the agent's own voice when it comes back through the caller's handset
  or the carrier path, so the agent isn't interrupted by itself.
- Runs inside your agent process: no per-minute denoising fee.

[Source on GitHub](https://github.com/jaffarjawed/livekit-plugins-denoise) ·
[PyPI](https://pypi.org/project/livekit-plugins-denoise/) ·
[Technical notes](technical-notes.html)

## Install

```bash
pip install livekit-plugins-denoise
```

## Use

Create one `TelephonyDenoiser` per call and attach `EchoReferenceTap` after
`session.start()`, so the denoiser hears what the caller hears:

```python
from livekit.agents import room_io
from livekit.plugins import telephony_denoise

denoiser = telephony_denoise.TelephonyDenoiser(
    telephony_denoise.DenoiseOptions(
        echo_cancellation=True,
        noise_suppression=True,
        enhancer="deepfilter",  # use "webrtc" for lower latency
        stream_delay_ms=120,
    )
)

await session.start(
    agent=agent,
    room=room,
    room_options=room_io.RoomOptions(
        audio_input=room_io.AudioInputOptions(
            noise_cancellation=denoiser,
            auto_gain_control=False,  # do not stack AGC
        ),
    ),
)

session.output.audio = telephony_denoise.EchoReferenceTap(
    denoiser, next_in_chain=session.output.audio
)
```

Call `telephony_denoise.prewarm()` at worker startup to download the
DeepFilterNet3 model before the first call.

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `echo_cancellation` | `True` | Cancels the agent's returned audio; requires `EchoReferenceTap`. |
| `noise_suppression` | `True` | Removes background noise. |
| `enhancer` | `"deepfilter"` | Use `"webrtc"` when latency matters more. |
| `high_pass_filter` | `True` | Reduces low-frequency rumble and hum. |
| `auto_gain_control` | `True` | Keeps quiet callers audible. |
| `stream_delay_ms` | `120` | Starting delay estimate for SIP echo paths. |

## Who uses it

The plugin was built for and runs in production at
[Botcadence](https://botcadence.com), where
[AI voice agents](https://botcadence.com/products/voice-agents) answer phone
calls for small businesses. Issues and pull requests are welcome on
[GitHub](https://github.com/jaffarjawed/livekit-plugins-denoise/issues).

This is an independent, community-maintained package and is not affiliated
with or endorsed by LiveKit, Inc.
