import sys
import os
from fastapi import FastAPI
import gradio as gr

# Ensure python can import from the parent (root) directory where main.py resides
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main import create_bio_xplore_ui

# Initialize FastAPI app
app = FastAPI()

# Create the Gradio Block UI
demo = create_bio_xplore_ui()

# Mount the Gradio Block UI onto FastAPI at the root path "/"
app = gr.mount_gradio_app(app, demo, path="/")
