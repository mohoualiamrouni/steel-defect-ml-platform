# The local inference API of steeldefect_serving: ONNX Runtime, Pillow and FastAPI, no torch.
#
#   python -m steeldefect_serving package-ci --output model     # or the model packaged from NEU-DET
#   docker build -t steeldefect-serving .
#   docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
#       -v "$PWD/model:/model:ro" -p 127.0.0.1:8000:8000 steeldefect-serving
#
# The model folder is mounted read-only, never copied into the image: the head changes at each
# cycle of the loop, and an image that held a head trained on NEU-DET's labels, or the backbone
# derived from the DINOv2 weights, would be one `docker push` away from redistributing them.
# Publish the port on 127.0.0.1: Docker's published ports bypass the host's firewall.
#
# The base is the official Python image at the lock's Python (3.12.16), pinned by digest, from
# Amazon's public mirror of the Docker Official Images (Docker Hub limits anonymous pulls from
# the CI's shared addresses); the digest is the one Docker Hub serves for the same tag.
FROM public.ecr.aws/docker/library/python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements-lock.txt steeldefect_serving/requirements-image.txt /tmp/requirements/
RUN python -m pip install -r /tmp/requirements/requirements-image.txt \
        -c /tmp/requirements/requirements-lock.txt \
    && rm -r /tmp/requirements

# The code belongs to root and is read-only for the service's user.
COPY steeldefect_serving /app/steeldefect_serving
WORKDIR /app
USER 10001:10001
ENV STEELDEFECT_MODEL_DIR=/model
EXPOSE 8000

# The start period covers the SHA-256 of the 87 MB backbone, the sessions and the reference
# images; the slim image has no curl.
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

# 0.0.0.0 inside the container's own network namespace; the host publishes it (see above).
CMD ["python", "-m", "steeldefect_serving", "serve", "--host", "0.0.0.0", "--port", "8000"]
