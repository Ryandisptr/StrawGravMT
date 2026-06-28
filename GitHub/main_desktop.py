import sys
import threading
import time
from pathlib import Path
import webview
import uvicorn

# Add Backend AW to path so imports work
backend_path = Path("Backend AW").resolve()
sys.path.append(str(backend_path))

from api import app, run_status, log_queue, run_inversion_task
import api as backend_api

class Api:
    def __init__(self):
        self.window = None

    def select_folder(self):
        """Open native folder dialog and return path."""
        if not self.window:
            return None
        result = self.window.create_file_dialog(webview.FOLDER_DIALOG)
        if result:
            return result[0]
        return None
        
    def select_file(self, file_type=None):
        """Open native file dialog and return path."""
        if not self.window:
            return None
        
        file_types = ()
        if file_type == "grav":
            file_types = ('Gravity Files (*.dat;*.csv;*.txt)', 'All Files (*.*)')
        elif file_type == "coord":
            file_types = ('Coordinate Files (*.txt;*.csv)', 'All Files (*.*)')
            
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, file_types=file_types)
        if result:
            return result[0]
        return None

    def select_edi(self):
        """Open native file dialog for EDI files and return parent directory."""
        if not self.window:
            return None
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=True, file_types=('EDI Files (*.edi)', 'All Files (*.*)'))
        if result:
            from pathlib import Path
            return str(Path(result[0]).parent)
        return None

    def close_app(self):
        """Close the pywebview window"""
        if self.window:
            self.window.destroy()

    def start_inversion(self, folder_path):
        """Trigger inversion from JS."""
        if backend_api.run_status["running"]:
            return {"status": "already running"}
        
        # Set the target folder for the backend config
        backend_api.target_folder = folder_path
        
        # Start in background
        backend_api.executor.submit(backend_api.run_inversion_task)
        return {"status": "started"}

if __name__ == '__main__':
    # Start FastAPI server in a background thread
    def run_server():
        # Ensure we run from the correct directory so static files are found
        # Or we can just let uvicorn run. We need to be in the 'Coba AW' folder.
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
    
    t = threading.Thread(target=run_server, daemon=True)
    t.start()
    
    # Give the server a moment to start
    time.sleep(1)
    
    js_api = Api()
    
    # Create the PyWebView Window
    window = webview.create_window(
        'StrawGravMT - Joint Inversion Platform', 
        url='http://127.0.0.1:8000',
        js_api=js_api,
        width=1200, 
        height=800,
        background_color='#120B08',
        min_size=(800, 600)
    )
    js_api.window = window
    
    webview.start(debug=True)
