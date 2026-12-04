# Third-Party Notices & Model Licenses

`tkf-price` source code in this repository is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).  
At runtime, `tkf-price` uses or optionally downloads the following third-party data and pretrained ONNX models, each governed by its own license:

| Component | Source / Upstream | License | Usage in `tkf-price` |
| :--- | :--- | :--- | :--- |
| **tarkov.dev Static CDN & Icons** | [tarkov.dev](https://tarkov.dev/) (`json.tarkov.dev`, `assets.tarkov.dev`) | Community open data | Runtime market prices, item metadata, weapon mod compatibility graph, and icon assets. |
| **Tarkov Chinese Maps Collection (`maps/`)** | [takefu.cn](https://takefu.cn/) & original community mapmakers (`RE3MR`, `jindouz`, `Lorathor`, `FatalBulletHit`, `MR茼蒿`, `逃离塔科夫百科`, etc.) | Third-party community maps (non-commercial reference only; excluded from repo MIT license) | Optional offline Chinese map & task reference sheets bundled under `maps/`. |
| **DINOv2-Small (INT8 ONNX)** | Meta AI / `onnx-community/dinov2-small-ONNX` | **Apache-2.0** | Downloaded by `tkf-sync` (SHA-256 verified) for visual instance retrieval. |
| **RapidOCR & PP-OCRv4 / PP-OCRv6** | RapidAI / PaddlePaddle | **Apache-2.0** | Local ONNX text detection (`PP-OCRv4 Mobile Det`) and recognition (`PP-OCRv6 Small Rec`). |
| **RTMDet-tiny Tarkov 4-Class (`rtmdet_tiny_tarkov_4cls.onnx`)** | Fine-tuned in pure PyTorch (`scripts/rtmdet_arch.py`, `scripts/train_rtmdet_4cls.py`) on zero-leakage synthetic Tarkov UI data from OpenMMLab `RTMDet-tiny` COCO checkpoint (`rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth`, `download.openmmlab.com/mmdetection/v3.0/rtmdet/`). Exported as scrubbed **FP32** ONNX (`1024×640` BGR `[0,1]`, single `(1, 8, 13440)` head tensor, SHA-256 `6ff193154e23767df6ed9a7a075be8fdf8b2a0481a5a044d7056d3afdc47ff02`). | **Apache-2.0** | Primary pure-ONNX CPU 4-class detector (`item_box`, `popup_window`, `inspect_window`, `shortname_text`) downloaded by `tkf-sync` (SHA-256 verified). Replaces legacy AGPL-3.0 `YOLO11n` in Phase 4B-5. |
| **YOLO11n Tarkov Grid (Deprecated Legacy Asset `models-v1`)** | Fine-tuned from Ultralytics `YOLO11n` base weights | **AGPL-3.0** (Ultralytics upstream weights) | **Deprecated** legacy fallback only if manually retained by existing users; no longer downloaded by default in `tkf-sync` or `tkf-price`. |
| **PySide6-Essentials** | The Qt Company | **LGPL-3.0** | Dynamically linked transparent overlay and system tray UI. |
| **ONNX Runtime / OpenCV / RapidFuzz / httpx** | Microsoft / OpenCV / RapidFuzz / Encode | **MIT / Apache-2.0 / BSD** | Local CPU inference, image processing, fuzzy matching, and HTTP client. |
