# deepstream-rtsp-pipeline

**Three camera streams run at the same time on one 6 GB consumer GPU. The pipeline detects, tracks, and blurs people in real time, and it matches the same person across cameras. A script in this repository backs every figure below.**

The pipeline uses NVIDIA DeepStream and runs on a GTX 1660 Ti. Its full TDD test suite runs without a GPU.

![Three camera views side by side, each with detected pedestrians boxed, labelled, and blurred](docs/assets/pipeline-demo.gif)

*`nvdsosd` draws every box, blur, and ID label inside the running pipeline. The only later additions are the `CAM 0N` corner captions, added when the three views are tiled. Each label reads `ID <tracker id> | G<global id>`. When the same `G` number appears in two tiles, it is the same person matched across cameras. **This is representative footage, not a benchmark run.** The capture had anonymisation, on-screen labels, and cross-camera fusion all enabled. The 29.7 FPS stability run below used none of them. The clip is a 12 s excerpt at 3 × 294 px. [docs/assets/README.md](docs/assets/README.md) gives its provenance and a licence caveat.*

## Results at a glance

| Result | Measured | Source |
|---|---|---|
| Live 3-stream throughput | **29.7 FPS/stream** sustained over 30 min (25 FPS real-time floor), 1,632 MB peak VRAM, no leak (RSS fell 260 MB) | MOT17 clips over RTSP |
| Full-graph ceiling | **129.4 FPS/stream** unthrottled, 8% overhead over the 140.9 FPS bare TRT kernel | MOT17-04 ×3, file source |
| FP16 vs FP32 | **1.52× faster** at 0.994 mean box IoU and a 99.0% match rate | MOT17-04-SDP, 1,050 frames |
| Streams per node | batch=**15** at 30.8 ms p99, inside the 40 ms / 25 FPS budget | `trtexec`, synthetic input |
| Cross-camera identity | pooled IDF1 **0.198 → 0.245**, 29.8 FPS/source on a 300 s live soak | WildTrack C1, C2, C3 |
| Test suite | **412** CPU-safe unit tests, no GPU required | n/a |

The backing artefacts are `metrics/results/{stability_live,throughput_unthrottled,accuracy,batch_15,mtmc_comparison}.json`. [Benchmark results](#benchmark-results) gives the full table for each row.

> **Benchmark source.** These numbers come from four different setups. Each table names its setup:
> - Live throughput and 30-minute stability: MOT17-04/13/02 clips, looped over RTSP by mediamtx.
> - Unthrottled ceiling: MOT17-04, fed three times from a local file with no real-time cap.
> - Accuracy validation and single-camera tracker MOTA/IDF1: MOT17-04-SDP. It has the dense per-frame ground truth that IoU and MOTA scoring need.
> - Cross-camera MTMC results and the demo footage above: WildTrack Cam1 to Cam3.
>
> The batch sweep is `trtexec` on synthetic tensors, so it does not depend on a dataset. `configs/mediamtx.yml` now serves the WildTrack clips, so a new run of `metrics/stability_run.sh` would measure WildTrack. The committed stability and ceiling numbers predate that switch and come from MOT17.

![Three plots: total throughput and per-stream FPS against batch size, and VRAM with GPU utilisation against batch size](metrics/results/multi_stream_throughput.png)

*These plots show how far one GPU scales. `trtexec` swept the batch size on synthetic input, so they measure inference only, not end-to-end pipeline throughput. Total throughput climbs to roughly 504 FPS at batch 15 and then flattens. Past that point, more streams on the node add no capacity. Per-stream FPS is the constraint that matters. It crosses the 25 FPS real-time floor at around batch 20, which is why the recommended ceiling is 15 streams/node. VRAM stays under 1.5 GB until batch 100. GPU utilisation stays near 100% throughout, so the GPU is compute-bound, not memory-bound.*

---

## What this demonstrates

- Three RTSP sources are batched through one `nvstreammux`, then demuxed per source for independent OSD and restream output.
- YOLO26n FP16 runs end-to-end, built as `.pt → ONNX (dynamic batch) → TRT FP16` with `trtexec`. Python decodes the detections and attaches them to DeepStream's per-object metadata, so there is no compiled C parser to build.
- A custom CUDA kernel, compiled as a TensorRT plugin and appended to the network, moves the detection coordinate transform onto the GPU and out of the Python loop. `metrics/profile_decode.py` isolates its per-layer cost.
- 412 CPU-safe unit tests were written before the implementation (red→green). The test suite needs no GPU.
- Gaussian blur covers every detected bbox region before `nvdsosd` renders and before any output leaves the pipeline.
- FP32, FP16, and FP16 with the decode plugin are compared on latency, VRAM, engine size, and fleet OTA cost. A batch sweep from 1 to 100 runs against a 25 fps real-time budget, with fleet-sizing projections (`metrics/decode_comparison.ipynb`).
- A per-frame CSV sink records every detection. mediamtx serves WildTrack Cam1 to Cam3 (5-min 1080p60 clips, TCP RTSP) as the live source. MOT17-04 plays through a file-source branch for GT-aligned MOTA/IDF1 tracker evaluation.
- Optional cross-camera MTMC identity fusion uses uncertainty-aware ground-plane geometry, generation-qualified tracker IDs, an optional DeepStream ReID SGIE, and a final authoritative assignment map for evaluation.
- Structured JSON-line logging (`pipelines/structured_log.py`) puts a per-stream `source_id` on every record. A per-sensor health monitor (`metrics/health_monitor.py`) tracks liveness, rolling FPS against the expected rate, and time since the last detection. A GLib periodic callback emits a `health_tick` log line and `WARNING source_stalled` alerts.
- The image uses NGC DeepStream 9.0, with pyds compiled from source. `docker compose up` does the model export and conversion on the first run.

---

## Pipeline architecture

```
mediamtx (RTSP server)
  ├─ stream0 (Wildtrack cam1)  ──┐
  ├─ stream1 (Wildtrack cam2)  ──┤
  └─ stream2 (Wildtrack cam3)  ──┘

Per-source source bins (× 3):
  rtspsrc → rtph264depay → nvv4l2decoder → queue ──→ nvstreammux.sink_{i}

Shared inference chain (batched, N=3):
  nvstreammux → nvinfer (YOLO26n FP16 + yolo26_decode plugin, network-type=100, output-tensor-meta=1)
             ← [nvinfer SRC probe: reads xywh tensor → NvDsObjectMeta (80 COCO classes)]
             → nvtracker (NvMultiObjectTracker)
             → optional nvinfer SGIE (ReIdentificationNet, sparse tensor metadata)
             ← [MTMC probe: atomic mux batch → ground plane → immutable global-ID map]
             → nvstreamdemux

Per-source output branches (× 3):
  demux.src_{i} → queue → nvvideoconvert (RGBA, unified mem)
               → nvdsosd ← [Python probe: blur + CSV write]
               → nvrtspoutsinkbin (ports 8556/8557/8558)
```

A single `nvdsosd` on the batched buffer draws only on source 0, so each branch needs its own. This placement mirrors NVIDIA's `deepstream-demux-multi-in-multi-out` reference topology.

---

## Quick start

Prerequisites:

- NVIDIA driver ≥ 590.48
- `nvidia-container-toolkit`
- `mediamtx` on the host
- WildTrack cam1, cam2, and cam3 5-min clips as MP4 in `data/`, for live streaming
- MOT17-04 as MP4 in `data/`, for GT-aligned tracker evaluation (`metrics/evaluate_tracker.py`)

```bash
# Start RTSP source streams
mediamtx configs/mediamtx.yml &

# Build image (first run only — pyds compiled from source, ~5 min)
docker compose build

# Run pipeline
# First run: auto-exports YOLO26n → ONNX (dynamic batch) → FP32 + FP16 TRT engines (max_batch=3), then starts
# Warm restart: skips all model steps and launches immediately
docker compose up

# Verify output
wc -l output_stream{0,1,2}.csv
ffplay rtsp://localhost:8556/stream0_out   # YOLO26n boxes on stream0
ffplay rtsp://localhost:8557/stream1_out   # YOLO26n boxes on stream1
ffplay rtsp://localhost:8558/stream2_out   # YOLO26n boxes on stream2

# Tune detection confidence (default 0.18 — F1-optimal on WildTrack)
# Add --conf-threshold 0.5 to the compose command: or run directly:
# docker run ... ds-pipeline python3 pipelines/multi_stream.py --uri ... --conf-threshold 0.4
```

### Cross-camera identity fusion

MTMC is opt-in, so the per-camera tracker baseline does not change. The deterministic file-input path below writes four fields to each CSV: frame-bound `global_id`, reconnect `generation`, accepted batch identity, and acceptance status. It also writes a whole-run authoritative map to `mtmc.json`. Legacy CSVs default to generation 0 and use the aligned `frame_num` as their accepted batch identity.

```bash
mkdir -p /tmp/mtmc-run
docker compose run --rm -v /tmp/mtmc-run:/tmp/mtmc-run pipeline \
  python3 pipelines/multi_stream.py \
  --uri file:///workspace/data/wildtrack_c1_gt.mp4 \
  --uri file:///workspace/data/wildtrack_c2_gt.mp4 \
  --uri file:///workspace/data/wildtrack_c3_gt.mp4 \
  --output-dir /tmp/mtmc-run --no-sync --mtmc \
  --homography 0=configs/homography_C1.json \
  --homography 1=configs/homography_C2.json \
  --homography 2=configs/homography_C3.json \
  --mtmc-min-affinity 0.3 --mtmc-json /tmp/mtmc-run/mtmc.json

.venv/bin/python -m metrics.evaluate_mtmc \
  --wildtrack-root /path/to/WildTrack/labelled_ds \
  --pred /tmp/mtmc-run/output_stream{0,1,2}.csv \
  --camera 0=C1 1=C2 2=C3 \
  --homography 0=configs/homography_C1.json \
               1=configs/homography_C2.json \
               2=configs/homography_C3.json \
  --fuse-offline --final-map /tmp/mtmc-run/mtmc.json \
  --min-affinity 0.3
```

Add `--mtmc-appearance` to enable the sparse ReID SGIE. The pipeline provisions the bundled model on demand. If the model is unavailable, startup falls back explicitly to geometry-only fusion. For RTSP, DeepStream derives `NvDsFrameMeta.ntp_timestamp` from RTCP sender reports. Fusion waits until every source clock is ready, and it treats each complete mux batch atomically. It refuses incomplete batches and any timestamp skew above the default 100 ms gate.

---

## Tests

```bash
pip install pytest
pytest tests/unit/ -v      # 412 tests, CPU-only, no GPU required
```

| Module | Tests | What they cover |
|--------|-------|-----------------|
| `metadata_parser` | 8 | `Detection` dataclass, identity defaults, source propagation, and fake pyds structs |
| `csv_sink` | 8 | Header, field values, identity generations, flush-on-write, and multi-detection roundtrip |
| `anonymisation` | 6 | Blur applied, pixels outside bbox unchanged, out-of-bounds clip |
| `frame_accessor` | 4 | NVMM surface accessor with injectable `_get_surface` |
| `rtsp_pipeline` | 17 | Config defaults, arg parsing, source props, restream URI parsing |
| `multi_stream` | 62 | Multi-URI parsing, CSV path routing, tracker/perf flags, file and RTSP clocks, RTCP clock acquisition/loss/recovery, frame-bound receipt handoff, ReID placement, reconnects, recording tails, and OSD labels |
| `convert` | 17 | `engine_path` naming, `build_trtexec_cmd` flags, dynamic-batch shape profile, `parse_args` |
| `export_yolo26` | 3 | `parse_args` for weights path and output-dir |
| `init_models` | 15 | Skip/run logic for all cold-start and warm-start combinations, decode-engine skip/build paths |
| `output_parser` | 7 | Threshold filtering, xyxy→xywh conversion, class_id extraction, batch-dim squeeze |
| `decode_engine` | 5 | `decode_engine_path` naming, `parse_args` defaults and flags |
| `validate_accuracy` | 20 | `box_iou`, greedy IoU matching, per-engine comparison, per-coord decode delta, `preprocess_frame` shape/dtype/range |
| `profile_decode` | 10 | `_parse_tail_latencies` (min/median/p99/max from trtexec output), `budget_check` (mean+p99 vs frame budget), `_SimpleProfiler.to_dict` tail fields |
| `evaluate_tracker` | 19 | GT loading (visibility filter), prediction loading (frame-offset), `MOTAccumulator` build, MOTA/MOTP/IDF1 compute, unique-track count |
| `sweep_conf_threshold` | 11 | Precision/recall/F1 at a threshold, threshold sweep and best-F1 selection, average precision. This offline sweep sets the default `--conf-threshold 0.18` |
| `perf_monitor` | 21 | `compute_interval_fps`, `PerfMonitor.record/summary` (FPS, VRAM, RSS, leak heuristic), `to_dict`/`write_json` round-trip, `sample_rss_mb`, `sample_vram_mb` |
| `model_gate` | 19 | `match_rate ≥ 0.95` AND `mean_iou ≥ 0.95` gate checks, signed manifest (SHA-256 + timestamp), exit 0/1 for CI |
| `structured_log` | 8 | JSON formatter, required fields (`ts`/`logger`/`level`/`event`), optional `source_id`, arbitrary extra fields, idempotent `configure_pipeline_logging` |
| `health_monitor` | 12 | Per-source liveness window, `is_live` flag, rolling FPS, `fps_vs_expected` ratio, `time_since_last_detection_s`, system dict, never-seen-source defaults |
| WildTrack / ground plane / homography | 37 | GT identity loading, frame-aligned clip validation, foot-point reliability and uncertainty, projection Jacobians, held-out homography fitting, and calibration quality gates |
| MTMC / runtime / evaluator | 82 | Synchronised association, constrained clustering, reconnect generations, frame-bound runtime/CSV receipts, TTL/liveness eviction, authoritative history, rejected-evidence filtering, batch-parity agreement, and image/cross-camera/ground metrics |
| ReID | 13 | Tensor-contract validation, L2-normalised embedding extraction, SGIE configuration, sparse feature caching, and geometry-only fallback |
| `make_readme_demo` | 8 | Tiling/trim/`drawtext` argument construction and GIF export budget checks, driven against a fake ffmpeg |

Run the GPU smoke tests in `tests/smoke/` with `pytest --gpu`. They need a GPU runner, and CI skips them automatically.

---

## Benchmark results

### Engine timings

These are standalone TRT engine timings on the GTX 1660 Ti (640×640, `trtexec`, 50 iterations). `metrics/decode_comparison.ipynb` has the full analysis and charts.

| Engine | Inference | Throughput | VRAM | Engine size |
|--------|-----------|-----------|------|-------------|
| FP32 base | 4.96 ms | 202 FPS | 357 MB | 11.0 MB |
| FP16 base | 3.26 ms | 307 FPS | 358 MB | 6.3 MB |
| FP16 + decode plugin | 3.35 ms | 298 FPS | 402 MB | 6.3 MB |

- FP16 is 1.52× faster than FP32, not the often-quoted 2×. The 1660 Ti (Turing, SM 75) has no Tensor Cores, so the gain comes from halved memory bandwidth, not faster compute.
- FP16 saves no inference VRAM (358 vs 357 MB). Weights are a small part of the runtime working set, and activations dominate. The engine on disk is 43% smaller. That matters for OTA fleet updates (≈23 GB saved per 5,000-sensor rollout), not for runtime headroom.
- The decode plugin adds ~0.1 ms, almost all of it kernel-launch overhead rather than compute. YOLO26n is NMS-free and emits only 300 pre-decoded boxes, so the kernel has little to do. M2.6 adds a YOLOv8n plugin (8400 candidates + DFL + NMS) to show where this pattern pays off.

### Accuracy validation

`metrics/validate_accuracy.py` measured this across 1,050 frames of MOT17-04-SDP.

| Comparison | Matched boxes | Mean IoU | Match rate | Max conf delta |
|---|---|---|---|---|
| FP16 vs FP32 | 11,690 / 11,804 | **0.9937** | 99.0% | 0.44 |

The 1.52× speedup costs almost no detection accuracy. 99% of FP32 boxes have a match at IoU > 0.5, and the mean overlap is 0.994. The unmatched 1% are low-confidence borderline detections, where FP16 rounding pushes a box just below the confidence threshold.

### Decode plugin coordinate check

This check compares the decode engine with the Python baseline over 11,693 matched pairs.

| Stat | Value |
|---|---|
| Mean coord delta | **0.041 px** |
| p99 coord delta | **0.5 px** |
| Max coord delta | 14.0 px (single outlier from different TRT graph fusions) |

The mean and p99 confirm that the CUDA kernel is correct. The 14 px max is a single outlier, not a kernel arithmetic error. The two separately compiled TRT engines chose different kernel fusions for the same backbone layer.

### Multi-stream batch sweep

FP16, single `nvstreammux` batch:

- batch=15 is the practical ceiling for live RTSP under sustained load. It runs at 29.8 ms mean and 30.8 ms p99, which leaves 9 ms of headroom inside the 40 ms / 25 fps budget. batch=20 (40.2 ms mean, 42.0 ms p99) goes over the budget at the tail. The earlier cold-run figure of batch=25 at 36.2 ms reflects a warmed-up GPU. p99 measurements under sustained sequential load give the number that holds in operation.
- Moving to 15 streams/node cuts a 5,000-camera fleet from 5,000 nodes to 334, a 15× reduction.
- batch=100 (208 ms) is for offline reprocessing only.

### End-to-end pipeline FPS (M3.3)

These runs use the full DeepStream graph (nvinfer → nvtracker → nvdsosd → nvrtspoutsinkbin) on the same GTX 1660 Ti. Both runs predate the switch of `configs/mediamtx.yml` to WildTrack, so the source is MOT17. The unthrottled row feeds `mot17_04.mp4` three times from file. The live row loops `mot17_04/13/02.mp4` over RTSP.

| Scenario | FPS / stream | Notes |
|---|---|---|
| `trtexec` batch=3 (bare TRT kernel) | **140.9** | Pure inference, no graph overhead |
| Unthrottled 3× file source | **129.4** | Full graph, `sync=false`, 8% overhead over the bare kernel |
| Live 3-stream RTSP (30 min, `-re` cap) | **29.7** | Above the 25 fps floor, with 4.4× headroom to the ceiling |

Full-graph overhead over the bare TRT kernel is **8%** (129.4 vs 140.9 fps/stream). At this batch size the IOU tracker, OSD, and Python probe cost little. GStreamer scheduling is the main cost. The live pipeline stays above 25 fps on all 3 streams for 30 minutes, with a peak VRAM of **1,632 MB** (IOU tracker). RSS *fell* by 260 MB over the run as DeepStream released initialisation caches, so there is no memory leak. `metrics/stability.ipynb` has the full analysis and stability charts.

### Tracker comparison (M3.2)

Three `nvtracker` algorithms were evaluated with `py-motmetrics` on MOT17-04 ground truth (47,557 GT boxes). All three see the same YOLO26n detection stream, so the differences come from the tracker, not the detector. `metrics/tracker_comparison.ipynb` has the full analysis.

| Tracker | MOTA ↑ | IDF1 ↑ | ID-switches ↓ | Fragments ↓ | VRAM |
|---|---|---|---|---|---|
| IOU (baseline) | 0.118 | 0.127 | 252 | 637 | lowest |
| NvDCF | **0.138** | **0.257** | 70 | 641 | ~+200 MB (DCF feature maps) |
| ByteTrack / NvSORT | 0.104 | 0.187 | **37** | **188** | same as IOU |

- NvDCF wins on identity, with twice the IDF1 of IOU. Its DCF appearance model re-acquires targets through the brief occlusions that are common in crowded scenes. Use it where track continuity matters, such as re-identification or counting across zones.
- ByteTrack/NvSORT has the fewest ID switches and by far the fewest fragmentations. Its two-stage cascaded association recovers low-confidence detections, so tracks break much less often. It gives the best stability for its compute cost, with no appearance model.
- IOU is the fastest and cheapest baseline. It has no motion or appearance model, so identities churn when boxes stop overlapping from frame to frame.
- Low absolute MOTA (~0.10 to 0.14) is expected. YOLO26n-nano recovers only ~11k of 47,557 GT boxes, so missed detections (recall) dominate MOTA, not tracker quality. The relative ranking is still meaningful, because all trackers see the same detection stream.

### Cross-camera identity fusion (M3.8)

These results come from the three 401-frame, GT-aligned WildTrack clips. The tracker and detector stay per-camera. Only the identity layer changes.

| Identity mode | Pooled IDF1 ↑ | Cross-camera P / R / F1 ↑ | Ground MODA / MODP @ 0.5 m ↑ | FPS / source | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Per-camera IDs (no MTMC) | 0.197702 | 0 / 0 / 0 | -0.320235 / 0.556104 | 56.59 | 951 MB |
| Geometry MTMC, `min_affinity=0.3` | **0.244635** | **0.669591 / 0.281068 / 0.395937** | **-0.245535 / 0.557548** | **52.48** | **945 MB** |
| Geometry + sparse ReID, `w_app=0.5` | 0.241628 | 0.651049 / 0.286550 / **0.397948** | -0.254465 / 0.554020 | 37.79 | 1,085 MB |

Geometry is the selected default. Sparse ReID raises cross-camera F1 by only 0.002011 absolute. It also lowers pooled IDF1 and the ground-plane scores, cuts throughput by 28%, and adds 140 MB of peak VRAM. The optional path stays available for camera networks where appearance is more discriminative. After a one-to-one ID permutation, the geometry online shutdown map agrees with offline fusion on **10,608 / 10,608 post-warm-up rows (100%)**.

The live RTSP path completed a 300-second, three-source appearance soak at 29.80 FPS/source and 1,173 MB peak VRAM. Accepted association batches had zero missing-source desyncs and zero skew refusals. DeepStream emitted eight isolated invalid-NTP mux attempts. Each was rejected before fusion and recovered within 31.7 ms. One qualitative live ID (`1751`) appeared in all three camera CSVs for 1,679 rows over a 28.0-second span. The M3.8 comparison artifact records the exact commands, hashes, clock transitions, bounded-state proof, and cleanup audit.

---

## Roadmap

**M1: Pipeline plumbing** ✓ *(complete)*
Three-stream concurrent pipeline, TrafficCamNet ResNet-18 FP32 placeholder, per-source CSV, anonymisation probe, RTSP restream, and 47 unit tests.

**M2: Custom model and C++ decode plugin** ✓ *(mostly complete)*
YOLO26n FP16 runs end-to-end through DeepStream with a C++ TRT decode plugin. The `IPluginV2DynamicExt` CUDA kernel does the xyxy→xywh coordinate transform on the GPU inside TRT. `models/decode_engine.py` builds the plugin-appended engine with the TRT Python API. The precision comparison, multi-stream batch sweep (up to 100 streams), accuracy validation against an FP32 baseline, and latency-tail analysis (p99, jitter) are all complete. Deferred: the M2.6 YOLOv8n heavy-decode plugin, which has lower priority than M3. It would show where the DFL+NMS kernel pays off, compared with YOLO26n's ~0.1 ms overhead.

**M3: Tracker comparison and hardening** *(in progress)*

- ✓ **M3.1**: Three tracker configs (IOU, NvDCF, ByteTrack), a `--tracker` CLI flag, `probationAge` tuning, and tracker CSVs in `metrics/tracker_results/`.
- ✓ **M3.2**: MOTA/MOTP/IDF1 evaluation with `py-motmetrics` on MOT17-04 GT, `metrics/evaluate_tracker.py`, and `metrics/tracker_comparison.ipynb` with a summary table and bar charts. Fixed the `bInferDone` and `detector_bbox_info` probe bugs. Added a file-input source branch for GT-aligned evaluation.
- ✓ **M3.3**: Live end-to-end FPS (129.4 fps unthrottled, 29.7 fps live) and a 30-min stability run. Added `metrics/perf_monitor.py` (21 CPU-safe tests), the `--perf-json`, `--duration`, and `--no-sync` flags, and `metrics/stability.ipynb`.
- ✓ **M3.4**: GPU smoke tests (`tests/smoke/`), a motmetrics integration test, a GitHub Actions unit-test workflow, and a model-promotion gate (`metrics/model_gate.py`, 19 CPU-safe tests) with a SHA-256 signed manifest and CI exit 0/1.
- ✓ **M3.5**: `docs/jetson-upgrade.md`, `docs/isp-and-camera-input.md`, `docs/system-design.md`, and a README completeness pass.
- ✓ **M3.8**: WildTrack calibration and GT-aligned clips, the CPU MTMC core and evaluator, online atomic mux-batch fusion, optional sparse ReID, 100% online/offline final-map agreement, a 300-second RTSP soak, and `metrics/mtmc_comparison.ipynb`.
- *(in progress)* **M3.6**: Observability and reactive debugging.
  - ✓ Structured JSON logging (`pipelines/structured_log.py`) with `configure_pipeline_logging`, `get_pipeline_logger`, and `log_event`. Levelled JSON-line records (DEBUG/INFO/WARNING/ERROR) to stderr replace all pipeline `print()` calls. 8 CPU-safe tests.
  - ✓ Per-sensor health metrics (`metrics/health_monitor.py`): per-source liveness (configurable window), rolling FPS against the expected rate, and time since the last detection. The `_health_tick` GLib callback emits a `health_tick` JSON line every interval and a `WARNING source_stalled` for any dead stream. 12 CPU-safe tests.
  - ✓ Failure-mode playbook (`docs/failure-mode-playbook.md`). It shows how to diagnose a stuck stream, a silently degraded detector, an OOM, and a sensor that reconnects but produces no metadata. The degraded-detector case (FPS fine but detections wrong) uses the real M3.2 `nvtracker` association bug as a worked example. The playbook uses the actual `event` names and fields that the pipeline emits.
  - ☐ End-to-end debugging walkthrough: inject a fault and show how logs and metrics surface it.

---

## Key design decisions

**`network-type=100` + Python tensor-meta probe for YOLO26n.** nvinfer's built-in bbox parsers expect anchor-based or NMS-post-processed output in a specific layout. YOLO26n's one-to-one matching head emits `[batch, 300, 6]`, with end-to-end NMS baked in. We did not compile a C `.so` custom parser. Instead we use `network-type=100` (custom) with `output-tensor-meta=1`. nvinfer exposes the raw tensor in `NvDsInferTensorMeta`, and a Python probe on the nvinfer SRC pad calls `parse_yolo26_output()` and fills `NvDsObjectMeta` directly. The decode logic stayed in pure Python and was fully unit-testable without a GPU. M2.3 and M2.4 replaced this with the `IPluginV2DynamicExt` CUDA kernel. The Python probe now only reads the already-decoded xywh tensor from `NvDsInferTensorMeta` and fills `NvDsObjectMeta`.

**Dynamic-batch ONNX export.** Exporting with `dynamic=True` makes the batch dimension flexible. `trtexec` then runs with `--minShapes=images:1x3x640x640 --optShapes=images:3x3x640x640 --maxShapes=images:3x3x640x640`. This produces one engine file (`yolo26n_fp16_b3.engine`) that nvinfer can use for any batch size from 1 to 3. Single-stream testing and 3-stream production use the same engine.

**C++ `IPluginV2DynamicExt` decode plugin for xyxy→xywh on the GPU.** The M2.2 Python probe looped over 300 detections on the CPU to convert xyxy to xywh. M2.3 and M2.4 replace this with a CUDA kernel (`plugins/yolo26_decode/yolo26_decode_kernel.cu`) compiled as a TRT `IPluginV2DynamicExt` plugin. `models/decode_engine.py` uses the TRT Python API to parse the ONNX, unmark the YOLO output, append the plugin as a custom layer, and rebuild the engine. The resulting `yolo26n_fp16_b3_decode.engine` emits xywh directly from TRT. The probe reads the transformed coordinates with no Python for-loop. `metrics/profile_decode.py` uses the TRT `IProfiler` to print per-layer latency and isolate the `yolo26_decode` kernel time.

**`_make_nvinfer_config` for TRT batch size (legacy engines).** `nvinfer.set_property("batch-size", n)` overrides the config but does not trigger an engine rebuild. A cached batch-1 engine then gives undefined behaviour at batch 3. The fix rewrites both `batch-size` and the engine file path in a temp config. For YOLO26n the engine already covers batch 1 to 3, so the fix rewrites only `batch-size` and leaves the path unchanged.

**Per-branch `nvdsosd` after demux.** A single batched OSD composites only onto the first frame in the batch (source 0). Each branch gets its own `nvvideoconvert(unified) → nvdsosd`, so boxes render correctly on every stream.

**`nvbuf-memory-type=3` on `nvvideoconvert`.** Default NVMM memory is device-only, and `pyds.get_nvds_buf_surface` segfaults when a Python probe calls it on that memory. CUDA unified memory (`type=3`) keeps the `NvBufSurface` accessible from the CPU without an explicit `cudaMemcpy`.

**mediamtx instead of real IP cameras.** mediamtx gives a source that is reproducible, loopable, and committable. WildTrack Cam1 to Cam3 give realistic, sustained multi-stream RTSP load for the live pipeline. WildTrack does have per-frame pedestrian GT (JSON, sampled every 5th frame). But `metrics/evaluate_tracker.py` currently parses only MOT17's dense per-frame CSV layout. So M3.2 used MOT17-04 separately for quantitative tracker evaluation, through a file-source branch that bypasses RTSP.

**Global identity above `nvtracker`, not inside it.** `nvtracker` stays the per-camera motion and appearance tracker, and nothing overwrites its `object_id`. The MTMC layer qualifies that local ID with the source and the reconnect generation. It projects reliable person foot points through per-camera homographies. It associates only complete mux batches whose true source timestamps pass the skew gate. On the live path, its published map is immutable and TTL-bounded. Compact whole-run support and co-occurrence statistics produce the authoritative shutdown map, without keeping every historical detection.

**Appearance is optional and sparse.** The bundled ReIdentificationNet SGIE runs in classifier scheduling mode, with tensor metadata enabled and a reinference interval of 14. The MTMC core caches the last valid L2-normalised embedding for each generation-qualified tracklet. A missing embedding counts as neutral, not as a perfect match. If model provisioning fails, the pipeline explicitly selects geometry-only fusion.

---

## Known gaps

| Gap | Reason | Mitigation |
|-----|--------|------------|
| Jetson / nvargus | No Jetson hardware available | `docs/jetson-upgrade.md`: component diff table (x86 dGPU → JetPack), nvargus CSI path, INT8 on Jetson, TDP modes |
| INT8 quantisation | The GTX 1660 Ti has no Tensor Cores, so INT8 gives no hardware speedup | Documented in `models/convert.py`. INT8 would be enabled on a Jetson AGX Orin or an RTX-class GPU |
| GPU smoke tests | They need a GPU runner, and they were written last to avoid slow CI | Planned M3.4 via `pytest --gpu` and `tests/smoke/` |
| Decode plugin shows little gain on YOLO26n | YOLO26n is NMS-free (300 pre-decoded boxes), so the kernel does ~0.006 ms of work. The accuracy comparison is between two separately compiled TRT graphs, not a controlled kernel isolation | M2.6: a YOLOv8n plugin (8,400 candidates + DFL + NMS) shows where the pattern pays off |
| DeepSORT tracker | Its Re-ID model exceeds the 6 GB VRAM ceiling | Documented in the M3 tracker comparison rationale. ByteTrack is recommended instead |
| RTSP NTP discontinuities | DeepStream can emit an isolated zero-NTP frame after clock acquisition | Fusion fails closed, advances liveness without evidence, rate-limits the transition, and resumes only after a valid timestamp |
| Whole-run MTMC history | The authoritative final map needs compact support and co-occurrence statistics that grow with the number of unique tracklets | Live observations and published IDs stay TTL-bounded. Rotate or finalise very long capture sessions |
| MTMC worker overload | The worker queue is unbounded. The 52.48 fps/source file run and the 29.80 fps/source soak showed headroom and no build-up, but nothing controls admission for higher-rate inputs | Add queue-depth telemetry. Then reserve capacity before the submission lock, and emit rejected-frame receipts on saturation |

---

## Privacy by design

The pipeline blurs every detected bounding-box region before frames reach any output sink. A GStreamer buffer probe on each per-source `nvdsosd_{i}` sink pad calls `blur_bboxes()` (`pipelines/anonymisation.py`) on the raw `NvBufSurface`-backed numpy array of each frame.

Blurring runs *before* `nvdsosd` renders the overlay boxes. The probe writes the anonymised pixels back into the GPU surface, so any downstream consumer (display or encode) sees the blurred content. The CSV metadata sink stores only bounding-box coordinates, class labels, object IDs, and confidence scores. It stores no raw face or licence-plate pixels.

`blur_bboxes()` clips coordinates to the frame boundary and skips zero-area regions, so out-of-range detections do not crash the pipeline.
