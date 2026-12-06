# Pitchside Lab

Football video analysis that runs entirely in the browser. Upload your own clips (or use a camera) and get touch counts, player tracking, stats and broadcast-style telestration. No frames leave the device: models run locally through MediaPipe Tasks (WebGPU/WebGL, CPU fallback).

## Setup: football models

The football models (about 180 MB) are not in the repo. Build them once with
[`models/convert.py`](models/convert.py), which downloads the original weights from Hugging Face
([player](https://huggingface.co/martinjolif/yolo-football-player-detection),
[ball](https://huggingface.co/martinjolif/yolo-football-ball-detection),
[pitch](https://huggingface.co/martinjolif/yolo-football-pitch-detection)) and converts them to
the ONNX files the app loads (`models/football-player.onnx`, `football-ball.onnx`,
`football-pitch.onnx`). Needs Python 3.9+ and about 1 GB of downloads (PyTorch); takes a few minutes.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics onnx onnxslim onnxconverter-common huggingface_hub
python models/convert.py
```

The models are AGPL-3.0 (see `models/NOTICE.md`). Without them the app still runs and falls back
to the general MediaPipe detector (no ball model or pitch landmarks, so tracking is much weaker).

## Run

```bash
python3 serve.py
```

Open http://localhost:5173. (`serve.py` turns off browser caching so updates show on a normal reload; if you use another static server and don't see new features, hard-refresh with Cmd+Shift+R.) Camera access needs `localhost` or HTTPS. First use downloads the models (~10–25 MB) from Google's MediaPipe model storage; after that the browser caches them.

## Features

### Drill Counter
- Live camera or uploaded video, with pose skeleton and ball overlay
- 6 drills plus free mode: Juggle, Toe taps, Back vee, Tic toc, Sole rolls, Inside-outside
- Touch detection combines pose landmarks (feet, knees/thighs) with ball position and velocity. Each drill has its own triggers: rebound off a body part, contact entry, or a lateral direction change near the foot. Per-drill refractory times stop double counts
- Live counter, pace (touches/min over 30 s), left/right/thigh split, best juggling streak, touches per 5 s chart
- Sensitivity slider, manual ±1 correction, fast/accurate model choice
- Saves sessions to the **Progress** tab (daily totals chart + history table, kept in this browser)

### Match Studio
- **Tracking:** samples the clip (5/10/15 fps) and detects people on overlapping tiles (wide shots). People whose feet are not on grass, or who have ad boards right beside them (crowd, bench, stewards), are ignored. An IoU/motion tracker that also compares shirt colours and cancels the camera's pan gives each player a stable ID. After the analysis, pieces of one player's track within a shot (lost for up to 3 s behind another player) are joined when the new piece starts where he could have run to, in the same kit, and IDs are renumbered 1, 2, 3… Across cuts nothing is joined: in highlights the next shot is another moment of the match, and players cannot be recognised without reading shirt numbers, so each clip brings new IDs
- **Wide shots only:** a frame is analysed only when at least 40% of it is grass (HSV) and it shows many small players: at least 6 detected (4 to stay in a wide shot already running) with a median height ≤ 16% of the frame. Close-ups, celebrations, line-ups, coaches, crowd and bench shots are skipped and do not count towards stats. (A close-up is mostly grass too, and the detector only boxes a few legs and boots in it, so the player count is what gives it away.) Replays filmed from another wide camera are kept
- **Ball:** a dedicated ball model runs on every wide frame (plus the player model's ball class). After the whole clip is seen, `js/ball.js` cleans the candidates: far too big, fixed on screen while the camera pans (score bug, logos), or a pitch mark (penalty spot, centre spot) that stays at one place on the pitch with nobody near it most of the time. A still candidate in the learned ball colour (see below) is never taken for a mark: it is the ball waiting for a corner or free kick. A Viterbi path search then picks one state per frame: a detection, "at this player's feet" (the ball is often hidden by the dribbler's legs, and white boots look like balls, so detections on a boot only count when nothing better fits), or unseen after a shot (for at most 1.5 s). The ball can stay hidden at someone's feet for up to 2.5 s after it was last clearly seen; after that "no ball" is cheaper, so a ball the detector cannot see (on the centre spot before kick-off, say) is left empty rather than pinned to a random player. Costs combine detector confidence, the ball's own motion in camera-pan-free pixels scaled by player height (so it follows zoom), and an explain-away term: a confident detection in open grass that the path ignores costs as much as its confidence. Short impossible excursions are pruned and gaps of up to 1 s inside one shot are filled. **Coloured balls:** the ball's colour is learned from the clip (the commonest colour of confident detections in open grass). If it is clearly not white and not grass (a yellow winter ball, an orange snow ball), detections of that colour count for more, others (white penalty spots, socks, boots) for less, and once learned, compact blobs of that colour in the grass become extra candidates for when the detector misses the ball (unless they sit under a kit of the same colour, like a yellow keeper's socks, or stay put for a second, like a steward's hi-vis vest). With a white ball this does nothing. While analysing, the ball shown is a preview tracked over the last 3 s only; the final path, which also uses what happens next, replaces it when analysis finishes. No ball trail is drawn. On a labelled broadcast goal clip (640×360) the ball is within 15 px in 96% of checked frames at 10 fps (93% at 5 fps, 95% at 15 fps); on a 720p clip 93% within 20 px. On a 1080p Premier League highlights package with a yellow ball (13 min, many cuts) 57% of frames are kept as wide play (all 16 sampled kept frames were real play; line-ups, close-ups, referees, bench and crowd were skipped), and 22 of 24 evenly sampled ball positions are on the ball or at the feet of the player who has it; misses are mostly crossfades between shots and loose balls in a crowd of legs
- **Teams:** chest colour per player (grass and skin pixels ignored), split into two teams with a trimmed 2-means that is not pulled by referees or goalkeepers. Players far from both team colours become "Referee / other". Override any player by hand, or merge IDs when tracking swaps
- **Camera tracking:** the camera's pan between frames and hard cuts (replays, close-ups) are measured during analysis, so positions can be expressed relative to the pitch even while a broadcast camera follows play
- **Pitch calibration:** click 4 known points (full pitch, either penalty box, either half, or a custom rectangle). A homography maps pixels to metres and follows the camera pan, so one calibration covers the whole camera shot until the next cut. Calibrate again after a cut if the clip has several shots. Once calibrated, people standing off the pitch (crowd, bench) are dropped
- **Tactical board:** Video / Board / Split view (V). A top-down pitch with player chips in team colours, and the ball, synced to the video. Click a chip to open that player's card. Without calibration the board uses an approximate layout estimated from perspective (how player size changes with depth)
- **Match events:** tag goals, shots, saves, corners, free kicks, fouls, offsides and cards at the current time (buttons or shortcuts). Auto-detection suggests events you can keep (✓) or remove (✕):
  - on calibrated shots: **shots** (ball ≥ 50 km/h heading at goal from within 40 m), **shots on target**, and **goals** (ball arrives in the goal mouth at pace, then stays there or disappears)
  - on any footage: **possible goal / big chance** when play near a goal is followed by a camera cut to close-ups or replays
  - on broadcast footage with a score bug: the **on-screen score** decides the goals. Once a second the top of the picture is kept; afterwards the scoreboard is found as the part that stays the same whatever the camera shows, and a goal is a digit in it that changes and stays changed (the clock, which changes all the time, is ignored). Each change becomes one goal for the team on that side of the scoreboard, placed at the last goal, shot on target or near-goal moment in the minute before it. Goals found from the ball without a score change (offside, foul) are shown as possible goals instead. Nothing is read as text, so any broadcaster's design works; footage without a scoreboard falls back to the ball. On the 13-minute highlights package all three goals were found at the right moments and two disallowed or misread "goals" were demoted
- **Match stats + scoreboard:** score, shots, on target, possession, passes, set pieces, fouls, cards, sprints and distance per team, counted up to the current moment. A score bug and a GOAL banner are drawn on the video (and burned into exports) and on the board
- **Telestration:** arrow, line, cross arc (rises in real metres), freehand, text, ring that follows a player, zone shaded on the grass in correct perspective. Arrows and crosses show their ground distance in metres (estimated from player height when not calibrated). Each drawing lasts 3/5/10 s or the whole clip
- **Overlays:** player IDs/names, ball, team shape (convex hulls), offside line at the second-deepest defender of the defending team, predict pass (top 3 teammates scored by distance and how clear the lane is of opponents), minipitch with dots, hulls, lanes and mirrored arrows
- **Player spotlight:** 1.5× camera follow, dimmed background, pulsing ring at the feet
- **Player card:** distance, top speed, sprints (≥25 km/h for ≥1 s), high-intensity distance, touches, pass accuracy, passes received, balls won, pressing time, rating, 6-axis radar, heatmap and a written summary
- **Team summary:** possession %, passes, distance, sprints, top speed
- **Clips:** markers with notes (M), drawing list
- **Export:** MP4 (or WebM) with overlays burned in. Original, 9:16 or 1:1 framing; the crop follows the spotlight player or the ball. Also exports player stats as CSV and the full project as JSON (send it with the video to another coach and they can import it)

### Shortcuts (Match Studio)
`Space` play/pause · `,` `.` frame step · `M` marker · `V` video/board/split · `S A L C F T R Z` tools · `G` goal · `H` shot · `J` on target · `K` corner · `U` foul (Shift = other team) · `Ctrl/Cmd+Z` undo · `Esc` cancel calibration

## Football models (default)
Match analysis uses three football-trained YOLO models in `models/` (see `models/NOTICE.md`, AGPL-3.0):
players / goalkeepers / referees, the ball, and 32 pitch landmarks. They run locally with
onnxruntime-web: detection on the GPU (WebGPU), the pitch model on multi-threaded WebAssembly
(its graph does not run correctly on WebGPU). The pitch landmarks calibrate each shot
automatically at the start of each shot, after big pans or zooms and at least every 4 s (bad fits are rejected), so the board, distances and auto events use real pitch positions
without clicking **Calibrate pitch**. Referees are kept out of the teams. Choose **General** in the
model menu to use the older MediaPipe detector instead. `serve.py` sends cross-origin isolation
headers so WebAssembly can use several threads; other static servers will be slower.

## Limitations
- Without calibration the board places players with a fitted camera model (tilt and zoom from player sizes, pans from camera tracking). Distances between players are reasonable, but the model assumes each shot starts looking at the centre of the pitch, so the whole picture can be shifted along the pitch. Use **Calibrate pitch** once per shot for exact positions
- Calibration follows camera **pan**, but not **zoom**: if the broadcast zooms in or out a lot, calibrate again at that point. Cuts start a new shot that needs its own calibration
- Automatic pitch fits: between two fits of a shot the board uses whichever of the nearby fits (or their blend) keeps the tracked players on the pitch at a normal size; a fit whose players come out far too tall or short is dropped. On close views of a goal area the landmark model sometimes labels the goal area as the penalty area (and the "D" as the centre circle); that fit is consistent but about three times too big, and is dropped, so such a view falls back to the nearest good fit of the shot and can be several metres off. Behind-the-goal and other non-main cameras are not mapped
- Auto goal/shot detection depends on ball tracking, which is hard in wide shots (the ball is a few pixels). Treat auto events as suggestions and confirm them. Without calibration only “possible goal” moments are suggested, and those need a camera cut after the chance (a clip that ends right after the goal gets a “shot” suggestion at most)
- Full matches: at 10 fps analysis takes about 3 s of compute per second of video on an M-series Mac; 5 fps is about 40% faster with slightly lower ball accuracy (about 93% vs 96% on the goal test clip). 15 fps does not improve ball tracking and is slower. A 90-minute match at 5 fps takes a few hours, so leave the tab in front (the screen is kept awake while analysing) or analyse halves separately
- Without calibration, distances and speeds are estimates based on player bounding-box height
- Analysis speed depends on the GPU: roughly 1–3 s of compute per sampled frame with tiling on "Accurate". Use 5 fps or "Fast" for long clips
- Possession: a player gains the ball when it stays within about half a player height of their feet for 0.3 s; the team keeps possession until an opponent gains it, and the clock stops after 3 s with nobody in control. Passes and possession are only as good as ball tracking and team colours, so treat them as indicative
- Ball tracking needs a wide shot. In crowded goalmouth scrambles, crosses and long high balls the detector often does not see the ball at all (small, blurred, against the crowd), so it can be lost for more than 1 s; those frames stay empty rather than guessed
- Goalkeepers are marked "other" because their kit differs from the outfield players. Assign them to their team in the player card if you want them in team stats
- Real-time multi-coach editing is not included. Projects are shared as files instead
- The touch counter was checked against synthetic motion. Tune sensitivity on real reps for each drill and camera angle

## Structure
```
index.html, css/styles.css
js/main.js        tab routing
js/vision.js      MediaPipe loading, ball detection with crop fallback
js/drills.js      drill definitions + TouchCounter state machine
js/drillMode.js   drill counter UI
js/history.js     saved drill sessions + progress chart
js/tracker.js     multi-object tracker
js/analysis.js    clip sampling, wide-shot filter, detection, auto pitch fits, jersey colours, team clustering
js/ball.js        whole-clip ball tracking: candidate clean-up, Viterbi path, pruning, gap filling
js/camera.js      camera pan + cut detection between sampled frames
js/scoreboard.js  score changes from the broadcaster's on-screen scoreboard
js/relink.js      joins broken tracks within a shot, short player IDs
js/pitchmap.js    image ↔ pitch mapping per shot (pan-aware calibration, fitted camera-model fallback)
js/yolo.js        football models: onnxruntime-web loading, letterbox, decoding, pitch landmark layout
js/smoothing.js   per-track clean-up: robust height, feet position, smoothing in the pan-free frame
js/board.js       tactical board view
js/events.js      auto event detection, merging with tagged events, counters
js/homography.js  4-point homography + calibration presets
js/stats.js       metres, speeds, sprints, possession, passes, ratings, written summary
js/render.js      broadcast view, telestration, offside, predict pass, minipitch
js/matchMode.js   Match Studio UI, calibration, tools, export, project I/O
```
