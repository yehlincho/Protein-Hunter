"""
Jupyter notebook integration for ProteinHunter Visualizer.

Provides interactive 3D protein visualization directly in Jupyter notebooks
using py2Dmol (lightweight wrapper by Sergey Ovchinnikov) or py3Dmol as fallback.

Usage:
    from visualizer.jupyter import show_protein, show_trajectory, ProteinHunterViewer
    
    # Show a single structure
    show_protein('path/to/structure.pdb')
    
    # Show trajectory across design cycles
    show_trajectory('./af3_ph_results/project_name', iteration=0)
    
    # Use the full viewer class
    viewer = ProteinHunterViewer()
    viewer.load_project('./af3_ph_results/project_name')
    viewer.show_iteration(0)
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Union
import glob

# Try py2Dmol first (faster), fall back to py3Dmol
try:
    import py2Dmol
    PY2DMOL_AVAILABLE = True
except ImportError:
    PY2DMOL_AVAILABLE = False

try:
    import py3Dmol
    PY3DMOL_AVAILABLE = True
except ImportError:
    PY3DMOL_AVAILABLE = False

if not PY2DMOL_AVAILABLE and not PY3DMOL_AVAILABLE:
    print("Warning: Neither py2Dmol nor py3Dmol installed. Install with: pip install py2Dmol")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from IPython.display import display, HTML
    import ipywidgets as widgets
    WIDGETS_AVAILABLE = True
except ImportError:
    WIDGETS_AVAILABLE = False


# AlphaFold pLDDT color scheme
PLDDT_COLORS = {
    'very_high': '#0053D6',    # Dark blue (>90) - very high confidence
    'confident': '#65CBF3',    # Light blue (70-90) - confident
    'low': '#FFDB13',          # Yellow (50-70) - low confidence
    'very_low': '#FF7D45',     # Orange (<50) - very low confidence
}

CHAIN_COLORS = [
    '#58a6ff',  # cyan - binder
    '#f778ba',  # pink - target
    '#a371f7',  # purple
    '#3fb950',  # green
    '#d29922',  # orange
    '#f85149',  # red
]


def _check_viewer():
    """Check if a viewer library is available."""
    if not PY2DMOL_AVAILABLE and not PY3DMOL_AVAILABLE:
        raise ImportError(
            "py2Dmol or py3Dmol is required for visualization. Install with: pip install py2Dmol"
        )


def read_structure(path: str) -> tuple:
    """Read a structure file and return content and format."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Structure file not found: {path}")
    
    content = path.read_text()
    fmt = 'cif' if path.suffix.lower() == '.cif' else 'pdb'
    return content, fmt


def show_protein(
    structure: Union[str, Path],
    style: str = 'cartoon',
    color_by: str = 'plddt',
    width: int = 600,
    height: int = 400,
    background_color: str = '#0d1117',
    spin: bool = False,
):
    """
    Display a protein structure in a Jupyter notebook.
    
    Uses py2Dmol (faster) when available, falls back to py3Dmol.
    
    Args:
        structure: Path to PDB/CIF file or string content
        style: Visualization style ('cartoon', 'stick', 'sphere', 'surface')
        color_by: Coloring scheme ('plddt', 'chain', 'ss', 'spectrum')
        width: Viewer width in pixels
        height: Viewer height in pixels
        background_color: Background color (hex)
        spin: Enable rotation animation
        
    Returns:
        Viewer object
    """
    _check_viewer()
    
    # Load structure
    if isinstance(structure, (str, Path)) and Path(structure).exists():
        content, fmt = read_structure(structure)
    else:
        # Assume it's content string
        content = structure
        fmt = 'pdb'
    
    # Use py2Dmol if available (faster)
    if PY2DMOL_AVAILABLE:
        return _show_protein_py2dmol(content, style, color_by, width, height, spin)
    else:
        return _show_protein_py3dmol(content, fmt, style, color_by, width, height, background_color, spin)


def _show_protein_py2dmol(content, style, color_by, width, height, spin):
    """Display using py2Dmol (faster, optimized for proteins)."""
    # py2Dmol color options: 'pLDDT', 'rainbow', 'chain', 'ss', 'bfactor'
    color_map = {
        'plddt': 'pLDDT',
        'chain': 'chain', 
        'ss': 'ss',
        'spectrum': 'rainbow',
        'rainbow': 'rainbow',
    }
    color = color_map.get(color_by.lower(), 'pLDDT')
    
    # py2Dmol style options
    style_map = {
        'cartoon': 'cartoon',
        'stick': 'stick',
        'sphere': 'sphere',
        'line': 'line',
        'surface': 'cartoon',  # py2Dmol handles surface differently
    }
    show_style = style_map.get(style.lower(), 'cartoon')
    
    return py2Dmol.view(
        content,
        style=show_style,
        color=color,
        width=width,
        height=height,
        animate=spin,
    )


def _show_protein_py3dmol(content, fmt, style, color_by, width, height, background_color, spin):
    """Display using py3Dmol (fallback)."""
    view = py3Dmol.view(width=width, height=height)
    view.setBackgroundColor(background_color)
    view.addModel(content, fmt)
    
    # Build style spec
    style_spec = {}
    
    # Color scheme
    color_by = color_by.lower()
    if color_by == 'plddt':
        # Use AlphaFold pLDDT color scheme via custom function
        # This is injected via JavaScript in 3Dmol
        style_spec['colorfunc'] = {
            'prop': 'b',
            'map': {
                0: PLDDT_COLORS['very_low'],    # Orange
                50: PLDDT_COLORS['low'],         # Yellow
                70: PLDDT_COLORS['confident'],   # Light blue
                90: PLDDT_COLORS['very_high'],   # Dark blue
            }
        }
        # Fallback to gradient that approximates AlphaFold colors
        style_spec['colorscheme'] = {
            'prop': 'b',
            'gradient': 'roygb',
            'min': 50,
            'max': 90,
        }
    elif color_by == 'chain':
        style_spec['colorscheme'] = 'chain'
    elif color_by == 'ss':
        style_spec['colorscheme'] = 'ssPyMOL'
    elif color_by == 'spectrum':
        style_spec['colorscheme'] = 'spectrum'
    
    # Apply style
    style = style.lower()
    if style == 'cartoon':
        view.setStyle({}, {'cartoon': style_spec})
    elif style == 'stick':
        view.setStyle({}, {'stick': {**style_spec, 'radius': 0.15}})
    elif style == 'sphere':
        view.setStyle({}, {'sphere': {**style_spec, 'radius': 0.5}})
    elif style == 'surface':
        view.setStyle({}, {'cartoon': style_spec})
        view.addSurface(py3Dmol.VDW, {'opacity': 0.7})
    
    # Style ligands/heteroatoms
    view.setStyle({'hetflag': True}, {'stick': {'radius': 0.2}})
    
    view.zoomTo()
    
    if spin:
        view.spin(True)
    
    return view.show()


def show_comparison(
    structures: List[Union[str, Path]],
    labels: Optional[List[str]] = None,
    style: str = 'cartoon',
    color_by: str = 'chain',
    width: int = 800,
    height: int = 400,
):
    """
    Display multiple structures side-by-side for comparison.
    
    Args:
        structures: List of paths to PDB/CIF files
        labels: Optional labels for each structure
        style: Visualization style
        color_by: Coloring scheme
        width: Total viewer width
        height: Viewer height
        
    Returns:
        Viewer object
    """
    _check_viewer()
    
    n = len(structures)
    if n == 0:
        raise ValueError("No structures provided")
    
    if labels is None:
        labels = [Path(s).stem for s in structures]
    
    # py2Dmol doesn't support grid view, use py3Dmol for comparison
    if PY3DMOL_AVAILABLE:
        view = py3Dmol.view(width=width, height=height, viewergrid=(1, n))
        view.setBackgroundColor('#0d1117')
        
        for i, (struct, label) in enumerate(zip(structures, labels)):
            content, fmt = read_structure(struct)
            view.addModel(content, fmt, viewer=(0, i))
            
            style_spec = {'colorscheme': 'chain' if color_by == 'chain' else 'sinebow'}
            
            if style == 'cartoon':
                view.setStyle({}, {'cartoon': style_spec}, viewer=(0, i))
            elif style == 'stick':
                view.setStyle({}, {'stick': style_spec}, viewer=(0, i))
            
            view.zoomTo(viewer=(0, i))
        
        return view.show()
    else:
        # Fallback: show structures sequentially with py2Dmol
        from IPython.display import display, HTML
        display(HTML(f"<p>Comparing {n} structures:</p>"))
        for struct, label in zip(structures, labels):
            display(HTML(f"<p><b>{label}</b></p>"))
            show_protein(struct, style=style, color_by=color_by, width=width//n, height=height)


def show_trajectory(
    project_path: Union[str, Path],
    iteration: int = 0,
    style: str = 'cartoon',
    color_by: str = 'plddt',
    width: int = 600,
    height: int = 400,
    animate: bool = True,
    loop: bool = True,
):
    """
    Display a design trajectory as an animation.
    
    Args:
        project_path: Path to project directory (e.g., './af3_ph_results/project_name')
        iteration: Design iteration number
        style: Visualization style
        color_by: Coloring scheme
        width: Viewer width
        height: Viewer height
        animate: Auto-play animation
        loop: Loop animation
        
    Returns:
        Viewer object with trajectory animation
    """
    _check_viewer()
    
    project_dir = Path(project_path)
    iter_dir = project_dir / f'design_iteration-{iteration}'
    
    if not iter_dir.exists():
        raise FileNotFoundError(f"Iteration directory not found: {iter_dir}")
    
    # Load all cycle structures
    pdb_files = sorted(iter_dir.glob('cycle-*.pdb'))
    
    if not pdb_files:
        raise FileNotFoundError(f"No PDB files found in {iter_dir}")
    
    # Concatenate all PDB files for trajectory
    all_content = ""
    for pdb_file in pdb_files:
        content = pdb_file.read_text()
        all_content += content + "\nENDMDL\n"
    
    # Use py2Dmol if available
    if PY2DMOL_AVAILABLE:
        color_map = {'plddt': 'pLDDT', 'chain': 'chain', 'ss': 'ss', 'spectrum': 'rainbow'}
        color = color_map.get(color_by.lower(), 'pLDDT')
        
        return py2Dmol.view(
            all_content,
            style=style,
            color=color,
            width=width,
            height=height,
            animate=animate,
        )
    else:
        # Fallback to py3Dmol
        view = py3Dmol.view(width=width, height=height)
        view.setBackgroundColor('#0d1117')
        
        # Add all models
        for pdb_file in pdb_files:
            content = pdb_file.read_text()
            view.addModel(content, 'pdb')
        
        # Style all models with AlphaFold pLDDT colors
        style_spec = {}
        if color_by == 'plddt':
            style_spec['colorscheme'] = {
                'prop': 'b',
                'gradient': 'roygb',  # Approximates AlphaFold colors
                'min': 50,
                'max': 90,
            }
        elif color_by == 'chain':
            style_spec['colorscheme'] = 'chain'
        
        view.setStyle({}, {'cartoon': style_spec})
        view.setStyle({'hetflag': True}, {'stick': {'radius': 0.2}})
        
        view.zoomTo()
        
        if animate:
            view.animate({'loop': 'forward' if loop else 'once', 'reps': 0})
        
        return view.show()


class ProteinHunterViewer:
    """
    Interactive viewer for ProteinHunter design results.
    
    Provides widgets for browsing projects, iterations, and cycles
    with metrics display.
    
    Usage:
        viewer = ProteinHunterViewer('./af3_ph_results')
        viewer.show()  # Display interactive widget
    """
    
    def __init__(self, results_dir: str = './af3_ph_results'):
        """Initialize the viewer with a results directory."""
        _check_viewer()
        
        self.results_dir = Path(results_dir)
        self.current_project = None
        self.current_iteration = None
        self.current_cycle = None
        self.metrics_df = None
        
        # Viewer settings
        self.width = 600
        self.height = 400
        self.style = 'cartoon'
        self.color_by = 'plddt'
        
    def list_projects(self) -> List[str]:
        """List available projects."""
        if not self.results_dir.exists():
            return []
        
        projects = []
        for d in sorted(self.results_dir.iterdir()):
            if d.is_dir() and list(d.glob('design_iteration-*')):
                projects.append(d.name)
        return projects
    
    def load_project(self, project_name: str):
        """Load a project and its metrics."""
        self.current_project = project_name
        project_dir = self.results_dir / project_name
        
        # Load metrics if available
        metrics_files = sorted(project_dir.glob('iteration-*design_metrics.csv'))
        if metrics_files and PANDAS_AVAILABLE:
            dfs = []
            for f in metrics_files:
                try:
                    dfs.append(pd.read_csv(f))
                except Exception:
                    pass
            if dfs:
                self.metrics_df = pd.concat(dfs, ignore_index=True)
            else:
                self.metrics_df = None
        else:
            self.metrics_df = None
    
    def list_iterations(self) -> List[int]:
        """List iterations for current project."""
        if not self.current_project:
            return []
        
        project_dir = self.results_dir / self.current_project
        iterations = []
        for d in sorted(project_dir.glob('design_iteration-*')):
            try:
                num = int(d.name.split('-')[-1])
                iterations.append(num)
            except ValueError:
                pass
        return iterations
    
    def list_cycles(self, iteration: int) -> List[int]:
        """List cycles for an iteration."""
        if not self.current_project:
            return []
        
        iter_dir = self.results_dir / self.current_project / f'design_iteration-{iteration}'
        cycles = []
        for f in sorted(iter_dir.glob('cycle-*.pdb')):
            try:
                num = int(f.stem.split('-')[-1])
                cycles.append(num)
            except ValueError:
                pass
        return cycles
    
    def get_structure_path(self, iteration: int, cycle: int) -> Optional[Path]:
        """Get path to a structure file."""
        if not self.current_project:
            return None
        
        iter_dir = self.results_dir / self.current_project / f'design_iteration-{iteration}'
        
        # Try PDB first, then CIF
        pdb_path = iter_dir / f'cycle-{cycle}.pdb'
        if pdb_path.exists():
            return pdb_path
        
        cif_path = iter_dir / f'cycle-{cycle}.cif'
        if cif_path.exists():
            return cif_path
        
        return None
    
    def get_metrics(self, iteration: int, cycle: int) -> Optional[Dict]:
        """Get metrics for a specific structure."""
        if self.metrics_df is None:
            return None
        
        mask = (self.metrics_df['iteration'] == iteration) & (self.metrics_df['cycle'] == cycle)
        rows = self.metrics_df[mask]
        
        if rows.empty:
            return None
        
        return rows.iloc[0].to_dict()
    
    def show_structure(
        self,
        iteration: int,
        cycle: int,
        style: Optional[str] = None,
        color_by: Optional[str] = None,
    ) -> 'py3Dmol.view':
        """
        Display a specific structure.
        
        Args:
            iteration: Design iteration number
            cycle: Cycle number
            style: Override default style
            color_by: Override default coloring
            
        Returns:
            py3Dmol viewer
        """
        path = self.get_structure_path(iteration, cycle)
        if path is None:
            raise FileNotFoundError(
                f"Structure not found: iteration {iteration}, cycle {cycle}"
            )
        
        self.current_iteration = iteration
        self.current_cycle = cycle
        
        return show_protein(
            path,
            style=style or self.style,
            color_by=color_by or self.color_by,
            width=self.width,
            height=self.height,
        )
    
    def show_trajectory(
        self,
        iteration: int,
        animate: bool = True,
    ) -> 'py3Dmol.view':
        """Display trajectory for an iteration."""
        if not self.current_project:
            raise ValueError("No project loaded")
        
        project_path = self.results_dir / self.current_project
        return show_trajectory(
            project_path,
            iteration=iteration,
            style=self.style,
            color_by=self.color_by,
            width=self.width,
            height=self.height,
            animate=animate,
        )
    
    def show_metrics_plot(self, iteration: int):
        """Display metrics plot for an iteration."""
        if self.metrics_df is None:
            print("No metrics available")
            return
        
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib required for plotting")
            return
        
        iter_metrics = self.metrics_df[
            self.metrics_df['iteration'] == iteration
        ].sort_values('cycle')
        
        if iter_metrics.empty:
            print(f"No metrics found for iteration {iteration}")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        
        # iPTM
        if 'iptm' in iter_metrics.columns:
            axes[0].plot(iter_metrics['cycle'], iter_metrics['iptm'], 'o-', color='#3fb950')
            axes[0].set_xlabel('Cycle')
            axes[0].set_ylabel('iPTM')
            axes[0].set_ylim(0, 1)
            axes[0].set_title('iPTM')
            axes[0].grid(True, alpha=0.3)
        
        # pLDDT
        if 'plddt' in iter_metrics.columns:
            axes[1].plot(iter_metrics['cycle'], iter_metrics['plddt'], 'o-', color='#f5576c')
            axes[1].set_xlabel('Cycle')
            axes[1].set_ylabel('pLDDT')
            axes[1].set_title('pLDDT')
            axes[1].grid(True, alpha=0.3)
        
        # ipSAE
        if 'ipsae_mean' in iter_metrics.columns:
            axes[2].plot(iter_metrics['cycle'], iter_metrics['ipsae_mean'], 'o-', color='#a371f7')
            axes[2].set_xlabel('Cycle')
            axes[2].set_ylabel('ipSAE')
            axes[2].set_title('ipSAE')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def summary(self):
        """Print summary of current project."""
        if not self.current_project:
            print("No project loaded")
            return
        
        iterations = self.list_iterations()
        print(f"Project: {self.current_project}")
        print(f"Iterations: {len(iterations)}")
        
        if self.metrics_df is not None:
            print(f"\nMetrics Summary:")
            print(f"  Total designs: {len(self.metrics_df)}")
            
            if 'iptm' in self.metrics_df.columns:
                print(f"  iPTM range: {self.metrics_df['iptm'].min():.3f} - {self.metrics_df['iptm'].max():.3f}")
            if 'plddt' in self.metrics_df.columns:
                print(f"  pLDDT range: {self.metrics_df['plddt'].min():.1f} - {self.metrics_df['plddt'].max():.1f}")


# Convenience function aliases
def view(structure, **kwargs):
    """Alias for show_protein."""
    return show_protein(structure, **kwargs)


def compare(structures, **kwargs):
    """Alias for show_comparison."""
    return show_comparison(structures, **kwargs)


def trajectory(project_path, iteration=0, **kwargs):
    """Alias for show_trajectory."""
    return show_trajectory(project_path, iteration, **kwargs)
