# TakeAlign

Two people record the same thing. You line up a clap at the start, play both tracks,
and a few minutes later you hear everything twice.

I wanted to know how much of that echo you could fix just by changing the clock.
TakeAlign estimates the initial delay and the difference in clock speeds from the
sound the recordings have in common. It can also write a corrected WAV file.

![The delay rises from 1,375 ms to about 1,394 ms over 45 seconds. The estimate follows it across five seconds of noise.](examples/drift.png)

## Try it with a known answer

From a clone, with Python 3.11 or newer in a virtual environment, run

```sh
python -m pip install .
python examples/make_demo.py
takealign out/desk.wav out/phone.wav --write out/aligned.wav
```

The demo generates irregular bursts of noise, a faint echo and five seconds where
one mic gets drowned out. I set the second clock to run **420 parts per million
fast** and put the first matching sound **1.375 seconds** later in that file.
Here's one run on the generated pair.

```text
Offset at start    +1.374997 s
Clock drift        +420.10 ppm
Offset at end      +1.393901 s
Matched windows    37/44 (37 used)
Timing residual    0.030 ms RMS
```

The interesting number for editing is the **19 ms** you lose by the end if you only
line up the start. The small residual measures how well the matched windows fit
a straight line. It doesn't tell you how well the same settings will work in a noisy room.

## With your recordings

```sh
takealign camera.wav recorder.wav --search 60 --json > fit.json
takealign camera.wav recorder.wav --search 60 --write synced.wav
```

The first file sets the timeline. A positive offset means the same sound happens
later in the second file. For example, a sound at 10 s in the first demo track is
near 11.3792 s in the second.

```text
second_time = offset_s + first_time * (1 + drift_ppm / 1_000_000)
```

`--search` bounds the initial offset in either direction (15 seconds by default).
The output is a 32-bit float WAV with the first file's length and sample rate and
the second file's channels. Missing audio becomes silence. Existing output files
are left alone. Put the result alongside your reference in an editor to listen.

## What I match

1. [Find the right neighborhood](src/takealign/align.py). Compare two-second
   windows of log energy every 10 ms. Skip windows with competing peaks.
2. Refine each match on a short stretch of the waveform. Keeping this part short
   helps when the clocks disagree. Taking the absolute correlation also handles
   a microphone with reversed polarity.
3. Use pairs of matches to propose straight lines, count matches within 2.5 ms,
   then refit by least squares. The JSON lists each match and whether it survived.
4. [Render](src/takealign/audio.py) with polyphase sample rate conversion
   followed by cubic interpolation on the corrected timeline.

This assumes a constant clock difference and a fairly stable distance between
the microphones. A moving sound source can also change the delay. Cuts, long
silences and a repeating loop can make the answer ambiguous. Try a shorter
unedited section if the fit fails. Both files need at least eight seconds,
and the program loads them into memory. For long recordings, check a short
excerpt near each end by ear.

## What if the noise sounds like the signal?

I tried the same 24 synthetic pairs at 19 noise levels. I added either white
noise or a separate sequence of random impacts to the second mic. At −6 dB
the extra sound has about twice the RMS amplitude of the original track.
TakeAlign found a match for **24 of 24** pairs with white noise and just
**7 of 24** with the extra impacts.

![Number of clock estimates returned at each noise level. Competing impacts make matching much harder.](examples/noise_sweep.png)

Of [912 trials](examples/noise_sweep.csv), 573 returned an estimate and 339
declined. For each estimate I compared the fitted clock against the known
one at both ends of the overlap. The largest error was 0.072 ms. The two
clocks are linear in this experiment, so the worst error has to be at an end.

Those numbers describe 24-second clips of sharp, isolated sounds. I wouldn't
expect the same results with speech in a room full of people.

## Development

```sh
uv sync --locked
uv run pytest
uv run ruff check
uv run python examples/plot.py
```

The last command rebuilds the figure after you've made the demo WAVs.
For the second figure, run `uv run python examples/noise_sweep.py sweep.csv`
with a new filename. [The plot script](examples/plot_sweep.py) reads the
checked-in copy at `examples/noise_sweep.csv`.

The [tests](tests/test_alignment.py) include a clock running slow, unequal
sample rates, opposite stereo channels, a cut halfway through and unrelated noise.
