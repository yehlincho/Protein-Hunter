"""
ProteinHunter Visualizer - Interactive 3D Protein Structure Viewer

A web-based tool for exploring protein designs from the ProteinHunter pipeline.

Usage (command line):
    python -m visualizer.app --port 8050 --results_dir ./af3_ph_results

Usage (Python):
    from visualizer import run_visualizer
    run_visualizer(port=8050, results_dir='./af3_ph_results')

Usage (Jupyter):
    from visualizer import show_protein, show_trajectory
    show_protein('path/to/structure.pdb')
    show_trajectory('./af3_ph_results/project_name', iteration=0)

Requirements:
    pip install flask pandas py3Dmol
"""

__all__ = ['run_visualizer', 'show_protein', 'show_trajectory', 'ProteinHunterViewer']

# Lazy imports to avoid import errors when dependencies are missing
def run_visualizer(*args, **kwargs):
    """Launch the web-based visualizer server."""
    from .app import main
    return main(*args, **kwargs)

def show_protein(*args, **kwargs):
    """Display a protein structure in Jupyter notebook."""
    from .jupyter import show_protein as _show_protein
    return _show_protein(*args, **kwargs)

def show_trajectory(*args, **kwargs):
    """Display a design trajectory animation in Jupyter notebook."""
    from .jupyter import show_trajectory as _show_trajectory
    return _show_trajectory(*args, **kwargs)

def ProteinHunterViewer(*args, **kwargs):
    """Create an interactive viewer instance."""
    from .jupyter import ProteinHunterViewer as _ProteinHunterViewer
    return _ProteinHunterViewer(*args, **kwargs)
