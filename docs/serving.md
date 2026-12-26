# Serving: the API's limits and the other timings

The README gives the served model, its parity, the head served, its latency on the laptop, the
container and its limits; the [model card](model-card.md) gives its evaluation. This file holds the
rest.

`/predict` takes up to 32 BMP, PNG or JPEG files of 1 MiB each. The body is limited while it
streams. Decoding refuses more than 2048 x 2048 pixels (read from the header), several frames,
and 16-bit or float images, which the training path would have clipped. Each answer carries the
model's content-addressed id and which classes the head's labels showed. One request is scored at
a time, a queue waits behind it, and a 503 comes beyond the queue; `/health` is never refused.
Each request logs one JSON line, without file names. The model folder is checked when it loads:
the files' digests, the backbone the head reads, the class names, and four reference images
scored with PyTorch at packaging, which must be reproduced where the model runs.

The server's peak working set was 357 MB. With ONNX Runtime's default spin-waiting, the design
review had measured one image 5 to 6 times slower on this laptop.

In the lock's x64 environment, emulated on this processor, ONNX Runtime and PyTorch were timed
in alternation (`results/neu/outputs_serving_latency_win-amd64.json`). For one image, ONNX Runtime took 109 ms
and PyTorch 113 ms; for 32 images, 1.80 s and 1.60 s. These are emulated numbers.

Serving one request per core, with one thread each, was not stable: its HTTP median was 185 ms in
a first run and 331 ms in a second, while the machine's measured load rose (the files do not
isolate the cause). The default kept 41 ms and 65 ms in both runs. The protocol's notes give both
runs.
