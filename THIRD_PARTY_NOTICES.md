# Third-Party Notices & Model Licenses

`tkf-price` source code in this repository is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).  
At runtime, `tkf-price` uses or optionally downloads the following third-party data and pretrained ONNX models, each governed by its own license:

| Component | Source / Upstream | License | Usage in `tkf-price` |
| :--- | :--- | :--- | :--- |
| **tarkov.dev Static CDN & Icons** | [tarkov.dev](https://tarkov.dev/) (`json.tarkov.dev`, `assets.tarkov.dev`) | Community open data | Runtime market prices, item metadata, weapon mod compatibility graph, and icon assets. |
| **DINOv2-Small (INT8 ONNX)** | Meta AI / `onnx-community/dinov2-small-ONNX` | **Apache-2.0** | Downloaded by `tkf-sync` (SHA-256 verified) for visual instance retrieval. |
| **RapidOCR & PP-OCRv4 / PP-OCRv6** | RapidAI / PaddlePaddle | **Apache-2.0** | Local ONNX text detection (`PP-OCRv4 Mobile Det`) and recognition (`PP-OCRv6 Small Rec`). |
| **YOLO11n Tarkov Grid (Optional Release Asset `models-v1`)** | Fine-tuned on synthetic Tarkov UI data from Ultralytics `YOLO11n` base weights | **AGPL-3.0** (Ultralytics upstream weights) | **Optional** separate Release download (`yolo11n_tarkov_grid.onnx`). Not bundled in this Git repository; `tkf-price` runs standalone with its built-in MIT classical grid detector when absent. Scheduled to be replaced by an **Apache-2.0** detector (`RTMDet-tiny` or `D-FINE-N` COCO-only weights) in **Phase 4B-5** (see `docs/ROADMAP.md`). |
| **PySide6-Essentials** | The Qt Company | **LGPL-3.0** | Dynamically linked transparent overlay and system tray UI. |
| **ONNX Runtime / OpenCV / RapidFuzz / httpx** | Microsoft / OpenCV / RapidFuzz / Encode | **MIT / Apache-2.0 / BSD** | Local CPU inference, image processing, fuzzy matching, and HTTP client. |
