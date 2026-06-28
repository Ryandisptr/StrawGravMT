import sys
from pathlib import Path

# Add backend to path
sys.path.append(str(Path("Backend").resolve()))

from inversion_driver import run_all
from config import make_config
from analysis_correspondence import analyze_correspondence

def main():
    print("=== STARTING FULL SEQUENCE ===")
    
    # 1. Setup Config
    # Since we run from 'Backend' dir, root is current dir
    cfg = make_config(root=".")
    
    # 2. Run Inversion (This takes a while)
    # Reducing iterations for speed if this is just a test? 
    # No, user wants PROOF for thesis. MUST RUN FULL.
    # But for now, ensure it runs.
    
    print(">>> 1. Running Joint Inversion...")
    try:
        run_all(cfg)
    except Exception as e:
        print(f"!!! Inversion Failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # 3. Run Analysis
    print("\n>>> 2. Running Correspondence Analysis...")
    try:
        analyze_correspondence()
    except Exception as e:
        print(f"!!! Analysis Failed: {e}")
        traceback.print_exc()

    print("\n=== SEQUENCE COMPLETE ===")

if __name__ == "__main__":
    main()
