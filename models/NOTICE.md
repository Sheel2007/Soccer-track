# Football models

Converted to ONNX (half precision) from these Hugging Face models by martinjolif:

| File | Source | Architecture | Classes |
|---|---|---|---|
| `football-player.onnx` | https://huggingface.co/martinjolif/yolo-football-player-detection | YOLO11m, 1280×736 | ball, goalkeeper, player, referee |
| `football-ball.onnx` | https://huggingface.co/martinjolif/yolo-football-ball-detection | YOLO11n, 1280×736 | ball |
| `football-pitch.onnx` | https://huggingface.co/martinjolif/yolo-football-pitch-detection | YOLOv8x-pose, 640×384 | 32 pitch landmarks |

**Licence: AGPL-3.0** (the models are fine-tuned from Ultralytics YOLO). Training data:
martinjolif/football-*-detection datasets, CC-BY-4.0.

Using them locally is fine. If you distribute or host this app with these models, the AGPL
requires offering the app's complete source under the AGPL. Delete this folder to fall back to
the general (MediaPipe) detector.

Conversion: the original `.pt` files were checked to contain only PyTorch / Ultralytics classes
before loading, exported with `ultralytics` 8.4 (`format=onnx, opset=17`), then converted to
float16 with `onnxconverter-common` (Resize kept in float32).
