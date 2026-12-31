# Serving: the model, its API and their limits

`steeldefect_serving` exports the loop's perception model to ONNX and serves it with ONNX
Runtime, without torch: a local inference API (FastAPI), a batch mode and a container. The
served model is DINOv2 ViT-S/14 with the head that a run of the loop's experiment,
[H6](results-neu.md#h6-typiclust-against-uniform-draws-in-the-loop) ("TypiClust, seed 0"), left at
`@champion` (version 2, 17 labels). `experiments/neu/run_serving_neu.py` does not copy that head: it runs the
loop again without reading the test, and checks that the run is H6's (training images,
decisions, and the 45 files of H6's code and gate configuration) and that its head equals
H6's registered one exactly. The parity
criteria and the latency protocol were committed and pushed before the runs
(`docs/protocols/serving.md`); the model card is
[model-card.md](model-card.md). The model folder comes from the full rebuild at the serving run's commit,
`361d9bd` (`python run_serving_neu.py` there, 7 minutes with the DINOv2 cache); the paragraph after
the commands says why later commits cannot run it.

```bash
python experiments/neu/run_serving_neu.py --check   # its inputs' checks only
python -m steeldefect_serving serve --model steeldefect_serving/outputs/neu/model
curl -F "files=@image.jpg" http://127.0.0.1:8000/predict
python -m steeldefect_serving predict --model steeldefect_serving/outputs/neu/model \
    --input IMAGES --output predictions.csv
docker build -t steeldefect-serving .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
    -v "$PWD/steeldefect_serving/outputs/neu/model:/model:ro" -p 127.0.0.1:8000:8000 \
    steeldefect-serving
```

The rebuild cannot be run again on a commit that tracks its summary: it refuses an existing
summary and needs a clean, pushed tree. Before rerunning the loop, it also checks that every
module H6's process loaded is unchanged. The drift check's pull request changed five of them in
`steeldefect_platform`, so on later commits that check stops it as well; and since the NEU-DET
files moved out of the root, H6's record names its runners where they no longer are.

**Parity** on the 1,080 pool images (no test image read): every criterion passed.

| Check | Criterion | Measured |
|---|---|---|
| Embeddings, ONNX Runtime against PyTorch | largest difference < 1e-4 | 1.5e-6 (mean 1.2e-7) |
| The head's graph against `predict_proba` | largest difference < 1e-6 | 1.0e-15 |
| Classes end to end | differ only at near ties | agree on 1,080 of 1,080 |
| The served path against the DINOv2 cache the head was trained on | largest difference < 1e-4, same class | 1.5e-6, 1,080 of 1,080 |

PyTorch's embeddings computed in this run equal the cache's rows bit for bit.

**The head served.** In H6's single test read it scores a macro-F1 of 0.9724, 13th of the 20
TypiClust runs' last champions. The three challengers its gate kept out scored higher on the same
test (0.9806 to 0.9888), as H6 found of the gate. None was served instead: choosing by these
numbers would select on the test set.

**Latency**, on the laptop (Snapdragon X1E80100, 12 cores, on mains power), with a native ARM64
Python, ONNX Runtime 1.32, 12 intra-op threads and no spin-waiting
(`results/neu/outputs_serving_latency_win-arm64.json`):

| Cell | Median | 90th percentile |
|---|---|---|
| One image, backbone and head | 41 ms | 49 ms |
| 32 images | 1.25 s (25.6 images/s) | 1.34 s |
| Decoding and preprocessing, NEU-DET JPEG (200 x 200) | 1.0 ms | 1.5 ms |
| HTTP over loopback, 1 client, one image per request | 65 ms (15.1 images/s) | 89 ms |
| HTTP over loopback, 4 clients | 178 ms (22.3 images/s) | 195 ms |
| Cold start (digests, sessions, reference images) | 0.61 s | |

**The container** is built and checked by the CI job `docker`. The image is 307 MB without the
model, and its 21 packages are all at the lock's versions. It runs as uid 10001, read-only and
without capabilities. Under `--cpus 2` it uses two threads. With the CI's stand-in model, it
reproduces that model's packaged reference probabilities within 7.3e-7. It is never pushed to a
registry.

The model has no out-of-distribution detection: a non-steel image still gets a class. It was
validated on NEU-DET only, and it is not meant for inspection at line rate.

## The API's limits and the other timings

The latency above was measured in the service's default configuration: one request scored at a time,
one intra-op thread per available core (12 here) and no spin-waiting.

`/predict` takes up to 32 BMP, PNG or JPEG files of 1 MiB each. The body is limited while it
streams. Decoding refuses more than 2048 x 2048 pixels (read from the header), several frames,
and 16-bit or float images, which the training path would have clipped. Each answer carries the
model's content-addressed id and which classes the head's labels showed. One request is scored at
a time, a queue waits behind it, and a 503 comes beyond the queue. `/health`
is not refused for that, but once 64 connections are open (`--limit-concurrency`) uvicorn answers 503
to every request, the health checks included.
Each request logs one JSON line, without file names. The model folder is checked when it loads:
the files' digests, the backbone the head reads, the class names, and four reference images
scored with PyTorch at packaging, which must be reproduced where the model runs.

The server's peak working set was 357 MB. In the design review that preceded the
protocol, on synthetic inputs, one image took 650 to 870 ms on this laptop with ONNX Runtime's default
spin-waiting, and 110 to 150 ms without it. The protocol does not say in which environment; the
published medians, without spin-waiting, are 41 ms native and 109 ms emulated.

In the lock's x64 environment, emulated on this ARM64 processor, ONNX Runtime and PyTorch were timed
in alternation (`results/neu/outputs_serving_latency_win-amd64.json`). For one image, ONNX Runtime took 109 ms
and PyTorch 113 ms; for 32 images, 1.80 s and 1.60 s. These are emulated numbers.

Serving one request per core, with one thread each, was not stable: its one-client HTTP median was
185 ms in a first run and 331 ms in a second, while the machine's measured load rose (the files do not
isolate the cause). The service's default configuration kept its one-image median (41 ms) and its one-client HTTP
median (65 ms) in both runs. [The serving protocol's notes](protocols/serving.md#notes-after-the-run) give both
runs.
