# Pitchside Lab

Football video analysis that runs entirely in the browser. Upload your own clips (or use a camera) and get touch counts, player tracking, stats and broadcast-style telestration. No frames leave the device: models run locally through MediaPipe Tasks (WebGPU/WebGL, CPU fallback).

## Run

```bash
python3 -m http.server 5173 --bind 127.0.0.1
```

Open http://localhost:5173. Camera access needs `localhost` or HTTPS. First use downloads the models (~10–25 MB) from Google's MediaPipe model storage; after that the browser caches them.

## Features

### Drill Counter
- Live camera or uploaded video, with pose skeleton and ball overlay
- 6 drills plus free mode: Juggle, Toe taps, Back vee, Tic toc, Sole rolls, Inside-outside
- Touch detection combines pose landmarks (feet, knees/thighs) with ball position and velocity. Each drill has its own triggers: rebound off a body part, contact entry, or a lateral direction change near the foot. Per-drill refractory times stop double counts
- Live counter, pace (touches/min over 30 s), left/right/thigh split, best juggling streak, touches per 5 s chart
- Sensitivity slider, manual ±1 correction, fast/accurate model choice
- Saves sessions to the **Progress** tab (daily totals chart + history table, kept in this browser)

### Match Studio
- **Tracking:** samples the clip (5/10/15 fps) and detects people on overlapping tiles (wide shots). People whose feet are not on grass, or who have ad boards right beside them (crowd, bench, stewards), are ignored. An IoU/motion tracker that also compares shirt colours gives each player a stable ID
- **Ball:** in wide broadcast shots the ball is only a few pixels, so it is found as a small, bright, compact blob on grass (pitch lines, boots, socks and ad-board edges are rejected), boosted where the neural detector agrees. A whole-clip path search then picks the most confident route the ball could physically travel and skips one-frame false hits
- **Teams:** chest colour per player (grass and skin pixels ignored), split into two teams with a trimmed 2-means that is not pulled by referees or goalkeepers. Players far from both team colours become "Referee / other". Override any player by hand, or merge IDs when tracking swaps
- **Pitch calibration:** click 4 known points (full pitch, either penalty box, either half, or a custom rectangle). A homography maps pixels to metres. Once calibrated, people standing off the pitch (crowd, bench) are dropped
- **Telestration:** arrow, line, cross arc (rises in real metres), freehand, text, ring that follows a player, zone shaded on the grass in correct perspective. Arrows and crosses show their ground distance in metres (estimated from player height when not calibrated). Each drawing lasts 3/5/10 s or the whole clip
- **Overlays:** player IDs/names, ball trail, team shape (convex hulls), offside line at the second-deepest defender of the defending team, predict pass (top 3 teammates scored by distance and how clear the lane is of opponents), minipitch with dots, hulls, lanes and mirrored arrows
- **Player spotlight:** 1.5× camera follow, dimmed background, pulsing ring at the feet
- **Player card:** distance, top speed, sprints (≥25 km/h for ≥1 s), high-intensity distance, touches, pass accuracy, passes received, balls won, pressing time, rating, 6-axis radar, heatmap and a written summary
- **Team summary:** possession %, passes, distance, sprints, top speed
- **Clips:** markers with notes (M), drawing list
- **Export:** MP4 (or WebM) with overlays burned in. Original, 9:16 or 1:1 framing; the crop follows the spotlight player or the ball. Also exports player stats as CSV and the full project as JSON (send it with the video to another coach and they can import it)

### Shortcuts (Match Studio)
`Space` play/pause · `,` `.` frame step · `M` marker · `S A L C F T R Z` tools · `Ctrl/Cmd+Z` undo · `Esc` cancel calibration

## Limitations
- Calibration assumes a **fixed camera**. Panning or zooming broadcast footage breaks metric accuracy (overlays still draw in screen space). Per-frame auto-calibration is not implemented
- Without calibration, distances and speeds are estimates based on player bounding-box height
- Analysis speed depends on the GPU: roughly 1–3 s of compute per sampled frame with tiling on "Accurate". Use 5 fps or "Fast" for long clips
- Possession and passes are inferred from which player is nearest the ball, so they are only as good as ball detection. Treat them as indicative
- Ball tracking assumes a mostly white ball and a wide shot. In crowded goalmouth scrambles, or when the ball sits on a pitch line, it is often lost for a few frames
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
js/analysis.js    clip sampling, tiled detection, jersey colours, team clustering
js/homography.js  4-point homography + calibration presets
js/stats.js       metres, speeds, sprints, possession, passes, ratings, written summary
js/render.js      broadcast view, telestration, offside, predict pass, minipitch
js/matchMode.js   Match Studio UI, calibration, tools, export, project I/O
```
