# Serving: the API's limits and the other timings

The [README](../README.md#serving) gives the served model, its parity, the head served, its latency,
the container and its limits; the [model card](model-card.md) gives its evaluation. The README's
latency was measured on the development laptop (Snapdragon X1E80100, an ARM64 processor, 12 cores,
on mains power) with a native ARM64 Python and ONNX Runtime 1.32, in the service's default
configuration: one request scored at a time, one intra-op thread per available core (12 here) and no
spin-waiting. This file holds
the rest.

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
