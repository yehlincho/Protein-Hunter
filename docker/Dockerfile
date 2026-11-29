FROM nvidia/cuda:12.5.1-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

# System dependencies + Python 3.11 (Ubuntu 22.04 ships 3.10)
RUN apt-get update && apt-get install -y \
    software-properties-common \
    git wget curl make \
    gcc g++ gfortran \
    libgfortran5 \
    hmmer \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y \
        python3.11 \
        python3.11-dev \
        python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default and get pip
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python  python  /usr/bin/python3.11 1 \
    && wget -qO /tmp/get-pip.py https://bootstrap.pypa.io/get-pip.py \
    && python /tmp/get-pip.py \
    && rm /tmp/get-pip.py

WORKDIR /app

# ── Boltz (has its own pyproject.toml) ────────────────────────────────────────
COPY boltz_ph /app/boltz_ph
RUN pip install --no-cache-dir -e boltz_ph/

# ── LigandMPNN requirements ───────────────────────────────────────────────────
COPY LigandMPNN/requirements.txt /app/LigandMPNN/requirements.txt
RUN pip install --no-cache-dir -r LigandMPNN/requirements.txt

# ── Common scientific dependencies ────────────────────────────────────────────
RUN pip install --no-cache-dir \
    matplotlib seaborn prody tqdm PyYAML requests pypdb \
    "py3Dmol" "py2Dmol" "logmd==0.1.45" \
    ml_collections pandas "biopython==1.84" scipy anarci
# blinker 1.4 is distutils-installed by Ubuntu and pip can't remove it cleanly;
# force-reinstall it so flask's newer dependency resolves correctly.
RUN pip install --no-cache-dir --ignore-installed blinker && \
    pip install --no-cache-dir flask

# ── PyRosetta (research license — non-fatal; only needed for interface scoring) ─
RUN pip install --no-cache-dir pyrosettacolabsetup pyrosetta-installer \
    && python -c 'import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()' \
    || echo "WARNING: PyRosetta install failed — pipeline_advanced rosetta scoring unavailable"

# ── HBDesigner (optional H-bond network refinement — requires PyRosetta) ───────
RUN pip install --no-cache-dir "git+https://github.com/RosettaCommons/HBDesigner.git" \
    || echo "WARNING: HBDesigner install failed — --use_hbdesigner will be unavailable"

# ── Chai Lab (--no-deps to avoid version conflicts) ───────────────────────────
RUN pip install --no-cache-dir --no-deps \
    "git+https://github.com/sokrypton/chai-lab.git" \
    "gemmi~=0.6.3" \
    "jaxtyping>=0.2.25" \
    "pandera>=0.24" \
    "antipickle==0.2.0" \
    "rdkit~=2024.9.5" \
    "modelcif>=1.0" \
    typing_inspect beartype typeguard ihm mypy_extensions \
    equinox wadler_lindig

# ── Copy rest of the repo and install local packages ─────────────────────────
COPY . /app
RUN chmod +x /app/utils/DAlphaBall.gcc

# Install af3_ph, chai_ph, utils, validation, LigandMPNN as editable packages
RUN pip install --no-cache-dir -e .

# ── Runtime environment ───────────────────────────────────────────────────────
ENV PYTHONPATH=/app
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Model weights are large — keep them outside the image and mount as volumes.
# Run  `bash LigandMPNN/get_model_params.sh ./LigandMPNN/model_params`  on the host
# and mount the result (see docker-compose.yml).
VOLUME ["/app/LigandMPNN/model_params"]

CMD ["python", "-c", "import boltz; import chai_lab; print('ProteinHunter ready!')"]
