# AlphaFold3 Installation

> **Academic / non-commercial use only.** AF3 weights must be requested from Google DeepMind. AF3 must always be run natively — Docker is not supported.

## 1. Clone AF3

```bash
git clone https://github.com/google-deepmind/alphafold3.git af3_ph/alphafold3
```

## 2. Create the conda env

The env **must** live at `.conda/envs/af3` inside the repo root.

```bash
conda create -p .conda/envs/af3 python=3.11 -y
conda activate .conda/envs/af3
cd af3_ph/alphafold3
```

## 3. Install dependencies

```bash
conda install -c bioconda zlib gcc_linux-64 gxx_linux-64 requests hmmer -y
conda install -c nvidia cuda-toolkit=12.6 -y
pip install -r dev-requirements.txt
pip install --no-deps .
build_data
```

## 4. Fetch sequence databases (~600 GB)

```bash
./fetch_databases.sh
```

## 5. Install PyTorch + PyRosetta

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install pandas biopython prody ml_collections pyrosettacolabsetup pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
```

## 6. Get AF3 weights

Apply at the [AF3 model page](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters). Once approved, place weights under `~/alphafold3/models/`:

```
~/alphafold3/
└── models/
    └── af3.bin.zst
```
