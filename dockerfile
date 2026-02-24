# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl \
    python3 python3-pip python3-dev \
    build-essential cmake ninja-build pkg-config \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 --version
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# CUDA toolkit variables (needed for compiling the op)
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# Cache for compiled torch extensions (optional)
ENV TORCH_EXTENSIONS_DIR=/opt/torch_extensions
RUN mkdir -p ${TORCH_EXTENSIONS_DIR}

# CUDA-enabled PyTorch without pinning versions (forced to cu121 wheels)
RUN python3 -m pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Other deps
RUN python3 -m pip install --no-cache-dir \
    numpy \
    matplotlib \
    einops \
    scikit-image \
    opencv-python-headless \
    laspy \
    lazrs


WORKDIR /opt/BWformer
COPY . .

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
