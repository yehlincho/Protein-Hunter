"""
ProteinHunter Visualizer - Interactive 3D Protein Structure Viewer

A web-based visualization tool for exploring protein designs from the
ProteinHunter pipeline. Supports viewing structures, comparing cycles,
and analyzing design metrics.

Usage:
    python visualizer/app.py --port 8050 --results_dir ./af3_ph_results
    
Then open http://localhost:8050 in your browser.
"""

import os
import sys
import json
import argparse
import glob
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, Response

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')

# Global configuration
CONFIG = {
    'results_dir': './af3_ph_results',
    'default_port': 8050,
}


@dataclass
class DesignInfo:
    """Information about a design iteration."""
    name: str
    path: str
    num_iterations: int
    num_cycles: int
    has_metrics: bool
    has_high_iptm: bool


@dataclass  
class StructureInfo:
    """Information about a structure file."""
    path: str
    filename: str
    iteration: int
    cycle: int
    format: str  # 'pdb' or 'cif'


def get_design_projects(results_dir: str) -> List[Dict]:
    """Scan results directory for design projects."""
    import re
    results_path = Path(results_dir)
    if not results_path.exists():
        return []
    
    projects = []
    for project_dir in sorted(results_path.iterdir()):
        if not project_dir.is_dir():
            continue
        
        # Count design iterations (only actual iteration dirs, not _mpnn_samples etc.)
        iterations = []
        for d in project_dir.glob('design_iteration-*'):
            if d.is_dir() and re.match(r'design_iteration-\d+$', d.name):
                iterations.append(d)
        
        if not iterations:
            continue
            
        # Count cycles in first iteration
        first_iter = sorted(iterations, key=lambda x: int(x.name.split('-')[-1]))[0] if iterations else None
        num_cycles = len(list(first_iter.glob('cycle-*.pdb'))) if first_iter else 0
        
        # Check for metrics files
        metrics_files = list(project_dir.glob('iteration-*design_metrics.csv'))
        
        # Check for high_iptm folder
        high_iptm_dir = project_dir / 'high_iptm_plddt_ipsae_pdb'
        
        projects.append({
            'name': project_dir.name,
            'path': str(project_dir),
            'num_iterations': len(iterations),
            'num_cycles': num_cycles,
            'has_metrics': len(metrics_files) > 0,
            'has_high_iptm': high_iptm_dir.exists() and any(high_iptm_dir.iterdir()) if high_iptm_dir.exists() else False,
        })
    
    return projects


def get_design_iterations(project_path: str) -> List[Dict]:
    """Get all design iterations for a project."""
    import re
    project_dir = Path(project_path)
    iterations = []
    
    for iter_dir in sorted(project_dir.glob('design_iteration-*')):
        # Extract iteration number using regex to handle cases like:
        # design_iteration-0, design_iteration-1_mpnn_samples, etc.
        match = re.match(r'design_iteration-(\d+)', iter_dir.name)
        if not match:
            continue
        iter_num = int(match.group(1))
        
        # Skip non-standard directories (e.g., mpnn_samples)
        if not iter_dir.is_dir() or '_mpnn_samples' in iter_dir.name:
            continue
        
        # Get structure files
        structures = []
        for pdb_file in sorted(iter_dir.glob('cycle-*.pdb')):
            cycle_num = int(pdb_file.stem.split('-')[-1])
            structures.append({
                'path': str(pdb_file),
                'filename': pdb_file.name,
                'iteration': iter_num,
                'cycle': cycle_num,
                'format': 'pdb',
            })
        
        # Also check for CIF files
        for cif_file in sorted(iter_dir.glob('cycle-*.cif')):
            cycle_num = int(cif_file.stem.split('-')[-1])
            # Only add if PDB doesn't exist
            if not any(s['cycle'] == cycle_num and s['format'] == 'pdb' for s in structures):
                structures.append({
                    'path': str(cif_file),
                    'filename': cif_file.name,
                    'iteration': iter_num,
                    'cycle': cycle_num,
                    'format': 'cif',
                })
        
        iterations.append({
            'iteration': iter_num,
            'path': str(iter_dir),
            'structures': sorted(structures, key=lambda x: x['cycle']),
            'num_cycles': len(structures),
        })
    
    return iterations


def get_project_metrics(project_path: str) -> pd.DataFrame:
    """Load and combine all metrics CSV files for a project."""
    project_dir = Path(project_path)
    metrics_files = sorted(project_dir.glob('iteration-*design_metrics.csv'))
    
    if not metrics_files:
        return pd.DataFrame()
    
    dfs = []
    for f in metrics_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    
    if not dfs:
        return pd.DataFrame()
    
    combined = pd.concat(dfs, ignore_index=True)
    return combined


def read_structure_file(file_path: str) -> str:
    """Read a structure file (PDB or CIF) and return its contents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Structure file not found: {file_path}")
    
    return path.read_text()


# ============== API Routes ==============

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/projects')
def api_projects():
    """Get list of design projects."""
    projects = get_design_projects(CONFIG['results_dir'])
    return jsonify(projects)


@app.route('/api/project/<path:project_name>/iterations')
def api_iterations(project_name: str):
    """Get iterations for a project."""
    project_path = Path(CONFIG['results_dir']) / project_name
    if not project_path.exists():
        return jsonify({'error': 'Project not found'}), 404
    
    iterations = get_design_iterations(str(project_path))
    return jsonify(iterations)


@app.route('/api/project/<path:project_name>/metrics')
def api_metrics(project_name: str):
    """Get metrics for a project."""
    project_path = Path(CONFIG['results_dir']) / project_name
    if not project_path.exists():
        return jsonify({'error': 'Project not found'}), 404
    
    df = get_project_metrics(str(project_path))
    if df.empty:
        return jsonify([])
    
    # Convert to records, handling NaN values
    df = df.fillna('')
    return jsonify(df.to_dict(orient='records'))


@app.route('/api/structure')
def api_structure():
    """Get structure file contents."""
    file_path = request.args.get('path')
    if not file_path:
        return jsonify({'error': 'No path provided'}), 400
    
    # Security check - ensure path is within results directory
    abs_path = Path(file_path).resolve()
    results_path = Path(CONFIG['results_dir']).resolve()
    
    # Also allow workspace root for flexibility
    workspace_root = Path(__file__).parent.parent.resolve()
    
    if not (str(abs_path).startswith(str(results_path)) or 
            str(abs_path).startswith(str(workspace_root))):
        return jsonify({'error': 'Invalid path'}), 403
    
    try:
        content = read_structure_file(file_path)
        file_format = 'cif' if file_path.endswith('.cif') else 'pdb'
        return jsonify({
            'content': content,
            'format': file_format,
            'filename': Path(file_path).name,
        })
    except FileNotFoundError:
        return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/trajectory')
def api_trajectory():
    """Get all structures for a design iteration (trajectory)."""
    project_name = request.args.get('project')
    iteration = request.args.get('iteration', type=int)
    
    if not project_name or iteration is None:
        return jsonify({'error': 'Missing project or iteration'}), 400
    
    project_path = Path(CONFIG['results_dir']) / project_name
    iter_path = project_path / f'design_iteration-{iteration}'
    
    if not iter_path.exists():
        return jsonify({'error': 'Iteration not found'}), 404
    
    structures = []
    for pdb_file in sorted(iter_path.glob('cycle-*.pdb')):
        cycle_num = int(pdb_file.stem.split('-')[-1])
        try:
            content = pdb_file.read_text()
            structures.append({
                'cycle': cycle_num,
                'content': content,
                'format': 'pdb',
            })
        except Exception as e:
            print(f"Error reading {pdb_file}: {e}")
    
    return jsonify(sorted(structures, key=lambda x: x['cycle']))


@app.route('/api/high_iptm/<path:project_name>')
def api_high_iptm(project_name: str):
    """Get high iPTM structures for a project."""
    project_path = Path(CONFIG['results_dir']) / project_name
    high_iptm_dir = project_path / 'high_iptm_plddt_ipsae_pdb'
    
    if not high_iptm_dir.exists():
        return jsonify([])
    
    structures = []
    for pdb_file in sorted(high_iptm_dir.glob('*.pdb')):
        structures.append({
            'path': str(pdb_file),
            'filename': pdb_file.name,
        })
    
    return jsonify(structures)


@app.route('/api/upload', methods=['POST'])
def api_upload():
    """Handle file upload for viewing arbitrary structures."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Read file content
    content = file.read().decode('utf-8')
    file_format = 'cif' if file.filename.endswith('.cif') else 'pdb'
    
    return jsonify({
        'content': content,
        'format': file_format,
        'filename': file.filename,
    })


@app.route('/download/<path:file_path>')
def download_file(file_path: str):
    """Download a structure file."""
    abs_path = Path(file_path).resolve()
    if abs_path.exists():
        return send_file(abs_path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404


# ============== Main ==============

def main():
    parser = argparse.ArgumentParser(description='ProteinHunter Visualizer')
    parser.add_argument('--port', type=int, default=8050, 
                        help='Port to run server on')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Host to bind to (use 0.0.0.0 for network access)')
    parser.add_argument('--results_dir', type=str, default='./af3_ph_results',
                        help='Path to results directory')
    parser.add_argument('--public', action='store_true',
                        help='Allow network access (binds to 0.0.0.0)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Update config
    CONFIG['results_dir'] = args.results_dir
    
    # Handle public access flag
    host = '0.0.0.0' if args.public else args.host
    
    # Ensure results directory exists
    results_path = Path(args.results_dir)
    if not results_path.exists():
        print(f"Warning: Results directory '{args.results_dir}' does not exist.")
        print("Creating directory...")
        results_path.mkdir(parents=True, exist_ok=True)
    
    access_mode = "🌐 PUBLIC (network accessible)" if args.public else "🔒 LOCAL ONLY"
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║             🧬 ProteinHunter Visualizer 🔬                   ║
╠══════════════════════════════════════════════════════════════╣
║  Interactive 3D viewer for protein design results            ║
║                                                              ║
║  Results directory: {str(args.results_dir):<38} ║
║  Server: http://{host}:{args.port:<42} ║
║  Access: {access_mode:<49} ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    if args.public:
        print("⚠️  WARNING: Server is accessible from the network. No authentication is enabled.")
        print("   Only use --public on trusted networks.\n")
    
    app.run(host=host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()
