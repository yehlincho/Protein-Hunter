# Use existing image
FROM alphafold3_yc:edited

# Python deps
# Optimized to install in one layer
RUN pip install --no-cache-dir \
    pandas torch biopython prody ml_collections \
    pyrosettacolabsetup pyrosetta-installer

# Install PyRosetta
RUN python3 -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"