"""Download the football YOLO models from Hugging Face and convert them for the browser.

Writes models/football-player.onnx, football-ball.onnx and football-pitch.onnx
(ONNX, opset 17, float16 weights with float32 inputs/outputs). See NOTICE.md for
sources and licence (AGPL-3.0).

    python3 -m venv .venv && . .venv/bin/activate
    pip install ultralytics onnx onnxslim onnxconverter-common huggingface_hub
    python models/convert.py
"""
import shutil
import sys
from pathlib import Path

import onnx
from huggingface_hub import hf_hub_download
from onnxconverter_common import float16
from ultralytics import YOLO

OUT = Path(__file__).resolve().parent
# name -> export size (height, width)
MODELS = {'player': (736, 1280), 'ball': (736, 1280), 'pitch': (384, 640)}

for name, size in MODELS.items():
    dest = OUT / f'football-{name}.onnx'
    if dest.exists() and '--force' not in sys.argv:
        print(f'{dest.name} already exists, skipping (use --force to rebuild)')
        continue
    repo = f'martinjolif/yolo-football-{name}-detection'
    print(f'Downloading {repo} ...')
    pt = hf_hub_download(repo, f'yolo-football-{name}-detection.pt')
    # Copy so the export lands in a temp folder, not the Hugging Face cache.
    work = OUT / f'_build_{name}'
    work.mkdir(exist_ok=True)
    local_pt = work / Path(pt).name
    shutil.copy(pt, local_pt)

    print(f'Exporting {name} to ONNX at {size[1]}x{size[0]} ...')
    onnx_path = YOLO(str(local_pt)).export(
        format='onnx', imgsz=size, opset=17, simplify=True, dynamic=False, nms=False)

    print(f'Converting {name} to float16 ...')
    m = onnx.load(onnx_path)
    m.graph.ClearField('value_info')  # stale fp32 shape/type hints confuse the converter
    m16 = float16.convert_float_to_float16(
        m, keep_io_types=True,
        op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + ['Resize'])  # fp16 Resize breaks outputs
    onnx.save(m16, str(dest))
    shutil.rmtree(work)
    print(f'Wrote {dest} ({dest.stat().st_size / 1e6:.0f} MB)')

print('Done. Start the app with: python3 serve.py')
