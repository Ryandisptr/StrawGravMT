import sys
import os
import glob
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
from concurrent.futures import ThreadPoolExecutor
import queue
import time
import json
from dataclasses import asdict
import numpy as np

# Resolve absolute paths
API_DIR = Path(__file__).parent.resolve()
BASE_DIR = API_DIR.parent.resolve()
FRONTEND_DIR = BASE_DIR / "Frontend"
OUTPUT_DIR = API_DIR / "output"

sys.path.append(str(API_DIR))

import inversion_driver
from config import make_config
from utils_plot import save_section
from grid_builder import Grid2D

app = FastAPI(title="MT-Gravity Joint Inversion API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

log_queue = queue.Queue()
run_status = {"running": False, "error": None}
target_folder = "."
current_cfg = make_config(root=".")

def api_log(msg: str) -> None:
    print(msg, flush=True)
    log_queue.put(msg)

inversion_driver._log = api_log

@app.get("/api/status")
def get_status():
    return {"status": "ok", "running": run_status["running"]}

@app.get("/api/config")
def get_config():
    return asdict(current_cfg)

@app.post("/api/config")
async def update_config(request: Request):
    global current_cfg
    data = await request.json()
    for section_name, section_data in data.items():
        if hasattr(current_cfg, section_name):
            section_obj = getattr(current_cfg, section_name)
            for k, v in section_data.items():
                if hasattr(section_obj, k):
                    current_type = type(getattr(section_obj, k))
                    try:
                        if current_type == bool:
                            setattr(section_obj, k, str(v).lower() in ['true', '1', 't', 'y'])
                        else:
                            setattr(section_obj, k, current_type(v))
                    except Exception as e:
                        print(f"Error setting {k} to {v}: {e}")
    return {"status": "ok"}

@app.get("/api/results")
def get_results():
    results = {}
    
    try:
        grav_imgs = list(OUTPUT_DIR.glob("01_single_gravity/density_iter_*.png"))
        if grav_imgs:
            latest = max(grav_imgs, key=os.path.getmtime)
            results["single_grav"] = "/output/" + "/".join(latest.parts[-2:])
            
        mt_imgs = list(OUTPUT_DIR.glob("02_single_mt/resistivity_iter_*.png"))
        if mt_imgs:
            latest = max(mt_imgs, key=os.path.getmtime)
            results["single_mt"] = "/output/" + "/".join(latest.parts[-2:])
            
        joint_grav = list(OUTPUT_DIR.glob("04_joint_xg_from_scratch/density_iter_*.png"))
        if joint_grav:
            latest = max(joint_grav, key=os.path.getmtime)
            results["joint_grav"] = "/output/" + "/".join(latest.parts[-2:])
            
        joint_mt = list(OUTPUT_DIR.glob("04_joint_xg_from_scratch/resistivity_iter_*.png"))
        if joint_mt:
            latest = max(joint_mt, key=os.path.getmtime)
            results["joint_mt"] = "/output/" + "/".join(latest.parts[-2:])
            
        xg_map = list(OUTPUT_DIR.glob("04_joint_xg_from_scratch/xg_map_iter_*.png"))
        if xg_map:
            latest = max(xg_map, key=os.path.getmtime)
            results["xg_map"] = "/output/" + "/".join(latest.parts[-2:])
            
        cm_scatter = list(OUTPUT_DIR.glob("04_joint_xg_from_scratch/cm_scatter_iter_*.png"))
        if cm_scatter:
            latest = max(cm_scatter, key=os.path.getmtime)
            results["cm_scatter"] = "/output/" + "/".join(latest.parts[-2:])
    except Exception as e:
        print("Error fetching results:", e)
        
    return results

@app.get("/api/mesh")
def get_mesh():
    res_path = API_DIR / "m_res_true.npy"
    den_path = API_DIR / "m_den_true.npy"
    
    res_data = np.load(res_path).tolist() if res_path.exists() else []
    den_data = np.load(den_path).tolist() if den_path.exists() else []
    
    return {
        "res": res_data,
        "den": den_data
    }

@app.post("/api/mesh")
async def save_mesh(request: Request):
    data = await request.json()
    res_data = data.get("res")
    den_data = data.get("den")
    
    if res_data:
        np.save(API_DIR / "m_res_true.npy", np.array(res_data))
    if den_data:
        np.save(API_DIR / "m_den_true.npy", np.array(den_data))
        
    return {"status": "ok"}

def run_inversion_task():
    try:
        run_status["running"] = True
        api_log(f"=== API: STARTED JOINT INVERSION ===")
        current_cfg.paths.root = "."
        current_cfg.paths.out_dir = str(OUTPUT_DIR) # Force absolute output
        inversion_driver.run_all(current_cfg)
        api_log("=== API: INVERSION SEQUENCE COMPLETE ===")
    except Exception as e:
        err_msg = f"!!! Inversion Error: {str(e)}"
        api_log(err_msg)
        run_status["error"] = err_msg
    finally:
        run_status["running"] = False
        log_queue.put("[API_FINISHED]")

def replot_task():
    try:
        run_status["running"] = True
        api_log("=== API: REPLOTTING ===")
        grid = Grid2D(nx=current_cfg.grid.nx, nz=current_cfg.grid.nz, dx=current_cfg.grid.dx, dz=current_cfg.grid.dz)
        x_edges = grid.x_edges()
        z_edges = grid.z_edges()
        
        out_jx = OUTPUT_DIR / "04_joint_xg_from_scratch"
        csv_path = out_jx / "data_for_orange_gravity.csv"
        
        if csv_path.exists():
            import pandas as pd
            df = pd.read_csv(csv_path)
            m_res_j = df["Log10_Resistivity"].values
            m_den_j = df["Density_gcc"].values
            
            save_section(out_jx, 999, x_edges, z_edges, m_den_j.reshape((current_cfg.grid.nz, current_cfg.grid.nx)), 
                         title="Density (Replot)", cbar="g/cc", cmap=current_cfg.plot.cmap_gravity, 
                         vmin=current_cfg.plot.den_vmin, vmax=current_cfg.plot.den_vmax, 
                         dpi=current_cfg.plot.dpi, fname="density",
                         xlim=(current_cfg.plot.x_min, current_cfg.plot.x_max), ylim=(current_cfg.plot.z_min, current_cfg.plot.z_max), 
                         show_mesh=current_cfg.plot.show_mesh)
                         
            save_section(out_jx, 999, x_edges, z_edges, m_res_j.reshape((current_cfg.grid.nz, current_cfg.grid.nx)), 
                         title="Resistivity (Replot)", cbar="log10", cmap=current_cfg.plot.cmap_mt, 
                         vmin=current_cfg.plot.logr_vmin, vmax=current_cfg.plot.logr_vmax, 
                         dpi=current_cfg.plot.dpi, fname="resistivity",
                         xlim=(current_cfg.plot.x_min, current_cfg.plot.x_max), ylim=(current_cfg.plot.z_min, current_cfg.plot.z_max), 
                         show_mesh=current_cfg.plot.show_mesh)
            api_log("=== API: REPLOT FINISHED ===")
        else:
            api_log("!!! Replot Error: No inversion results found to replot.")
    except Exception as e:
        api_log(f"!!! Replot Error: {e}")
    finally:
        run_status["running"] = False
        log_queue.put("[API_FINISHED]")

executor = ThreadPoolExecutor(max_workers=1)

@app.post("/api/run-inversion")
async def run_inversion(request: Request):
    if run_status["running"]:
        return {"status": "already running"}
    
    data = await request.json()
    grav = data.get("grav")
    edi = data.get("edi")
    coord = data.get("coord")
    
    if grav: current_cfg.paths.gravity_csv = grav
    if edi: current_cfg.paths.edi_dir = edi
    if coord: current_cfg.paths.mt_station_csv = coord
    
    executor.submit(run_inversion_task)
    return {"status": "started"}

@app.post("/api/replot")
def run_replot():
    if run_status["running"]:
        return {"status": "already running"}
    executor.submit(replot_task)
    return {"status": "started"}

@app.post("/api/save-model")
async def save_model(request: Request):
    data = await request.json()
    folder_path = data.get("path")
    if not folder_path: return {"error": "No path"}
    try:
        p = Path(folder_path)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "project.json", "w") as f:
            json.dump(asdict(current_cfg), f, indent=4)
        return {"status": "ok"}
    except Exception as e:
        return {"error": str(e)}

@app.post("/api/open-model")
async def open_model(request: Request):
    data = await request.json()
    folder_path = data.get("path")
    if not folder_path: return {"error": "No path"}
    try:
        p = Path(folder_path) / "project.json"
        if p.exists():
            with open(p, "r") as f:
                saved = json.load(f)
            for section_name, section_data in saved.items():
                if hasattr(current_cfg, section_name):
                    section_obj = getattr(current_cfg, section_name)
                    for k, v in section_data.items():
                        if hasattr(section_obj, k):
                            setattr(section_obj, k, v)
            return {"status": "ok", "config": asdict(current_cfg)}
        else:
            return {"error": "project.json not found"}
    except Exception as e:
        return {"error": str(e)}

async def log_generator():
    while True:
        try:
            msg = log_queue.get_nowait()
            yield f"data: {json.dumps({'msg': msg})}\n\n"
        except queue.Empty:
            await asyncio.sleep(0.1)

@app.get("/api/stream-logs")
async def stream_logs():
    return StreamingResponse(log_generator(), media_type="text/event-stream")

FRONTEND_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
