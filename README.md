# Basketball Foul Detection

CS 566 Computer Vision, UW-Madison, Fall 2026. Jeremy Xiang, Arsalan Ahmad, Pranit Reddy, Aaron Yan.

![A real play redrawn from pose data. The league ruled it a flop by the shooter.](docs/replay.gif)

Did he get knocked down, or did he fall down? From one broadcast clip of a contact play, this pipeline measures who closed the gap, when the fallen player's motion changed relative to first touch, and whether that change matches the hit.

Project page: https://jeremy-xiang.github.io/basketball-foul-detection/

## Result

The measuring works. The idea didn't hold up on real footage.

| | |
|---|---|
| Reaction-timing error on simulated collisions, 30 fps | 8.6 ms |
| NBA teaching clips processed | 200 |
| Clips where a contact was found | 139 |
| Clips that passed the quality gate | 61 |
| Offensive foul vs defensive foul, balanced accuracy | 51% (chance is 50%) |
| Foul vs legal contact, measured clips only | 65%, interval 51% to 80%, not claimed |
| Foul vs legal contact, all 129 clips with a contact, four features | 63%, interval 52% to 73% |
| Same clips, classifier trained on raw pose sequences | 47% (chance) |
| Finds the foul with the freeze frame hidden | 20% (a random contact: 21%) |

One feature leans the right way: whether the player moved in the direction he was pushed. He moved against the push in 19% of fouls, 50% of legal contacts and 4 of 5 flops. That's one of 13 features at p = 0.04 uncorrected, found after looking, so it's a lead to test on new clips and not a finding.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests

# every real-footage number, from the stored poses. No video, no GPU, about a minute
python -m foulvision.cli features
python -m foulvision.cli report
python -m foulvision.cli experiments
python scripts/page_charts.py

# stick-figure replay of any clip in data/poses
python -m foulvision.cli replay flopping-violation-committed-by-offensive-shooter-2 replay.mp4

# simulated collisions with known answers
python -m foulvision.cli demo
python -m foulvision.cli validate
```

Starting from video needs the clips and a GPU. `colab_pipeline.ipynb` does it on a free Colab T4 in about five hours.

```bash
pip install rtmlib onnxruntime-gpu
python scripts/rulebook_crawl.py     # index the NBA Video Rulebook
python scripts/rulebook_fix.py       # label, keep the 200 contact plays, download them
python -m foulvision.cli extract     # pose, camera stabilisation, tracking
python -m foulvision.cli retrack     # second tracking pass
python -m foulvision.cli pack        # writes data/poses
```

## How it works

1. `pose.py` runs RTMO for 17 keypoints per player per frame.
2. `stabilize.py` cancels the camera's pan and zoom from background optical flow.
3. `track.py` and `retrack.py` link players across frames. The second pass uses jersey colour to stop tracks swapping players inside a contact.
4. `edited.py` handles the league's editing: it removes freeze frames, rejoins tracks across them, and uses the freeze as a pointer to the play.
5. `contact.py` finds the first frame two opponents come within 0.15 body heights.
6. `features.py` fits each torso path with constant velocity plus one change. The change time is the reaction. It also decides when a play can't be measured.
7. `model.py` runs the evaluation. `synth.py` and `validate.py` are the simulator and its tests.

Nothing is in metres. One camera can't give you that (3D pose lifters are per-person and scale-free, and court registration is off by over a metre), so lengths are in body heights and everything else is a time, a ratio or an angle.

## What's in here

```
foulvision/        the package
scripts/           Video Rulebook crawler, labeller, page charts
tests/             11 tests
data/poses/        2D poses around the contact for 199 clips (16 MB)
data/study_set.csv the 200 clips with the league's ruling and source address
data/rulebook.csv  all 466 clips indexed
results/           metrics, figures, replays
index.html         the project page
```

No NBA video is in this repository. Clip addresses are in `data/study_set.csv`.

`foulvision/l2m.py` and `colab_l2m.ipynb` are an unfinished extension to raw broadcast clips from the NBA's Last Two Minute reports (257 incorrect foul calls across six seasons). Pose works on them. Choosing the right two players doesn't yet.

## Limits

The pipeline needs to be told where the foul is. With the editors' freeze frame hidden it picks the right moment 20% of the time.


Only 61 of 200 clips could be measured, mostly because the two players in a foul hide each other. The features don't know who has the ball. The reaction model assumes a player moves at constant velocity until he's hit, and basketball players don't. The simulator assumes the same model the features do, so its 99.9% accuracy says the arithmetic is right and nothing about basketball.

## Sources

NBA Video Rulebook (videorulebook.nba.com). RTMO, Lu et al., CVPR 2024, via rtmlib. NBA Last Two Minute reports as tidied by github.com/atlhawksfanatic/L2M. VARS, Held et al., CVPR Workshops 2023.
