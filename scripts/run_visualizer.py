#!/usr/bin/env python3
"""
Launch script for ProteinHunter Visualizer.

Usage:
    python run_visualizer.py [--port 8050] [--results_dir ./af3_ph_results]
    
This will start a local web server. Open the URL in your browser to 
explore your protein design results interactively.
"""

import sys
import os

# Add visualizer to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'visualizer'))

from visualizer.app import main

if __name__ == '__main__':
    main()
