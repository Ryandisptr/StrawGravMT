import struct
import numpy as np

def read_surfer7(filepath):
    """
    Reads a Surfer 7 Binary Grid (.grd) file.
    Returns:
        nx, ny (int): grid dimensions
        x_min, x_max, y_min, y_max (float): bounding box
        dx, dy (float): grid spacing
        data (numpy.ndarray): 2D array of shape (ny, nx) containing the Z values
    """
    with open(filepath, 'rb') as f:
        # 1. Header validation
        header = f.read(4)
        if header != b'DSRB':
            raise ValueError(f"File {filepath} is not a valid Surfer 7 Binary Grid (missing DSRB header)")
        
        # version sizes etc
        f.read(8)
        
        ny = nx = None
        x_min = y_min = dx = dy = None
        data = None
        
        # 2. Chunk parsing
        while True:
            chunk = f.read(4)
            if len(chunk) < 4:
                break
                
            tag = struct.unpack('<I', chunk)[0]
            size = struct.unpack('<I', f.read(4))[0]
            
            if tag == 0x44495247:  # 'GRID' tag in ASCII bytes reversed
                ny, nx = struct.unpack('<II', f.read(8))
                x_min, y_min = struct.unpack('<dd', f.read(16))
                dx, dy = struct.unpack('<dd', f.read(16))
                z_min, z_max = struct.unpack('<dd', f.read(16))
                rot, blank = struct.unpack('<dd', f.read(16))
            elif tag == 0x41544144:  # 'DATA' tag
                raw_data = np.frombuffer(f.read(size), dtype='<d')
                data = raw_data.reshape((ny, nx))
            else:
                # Skipping unknown chunks (like FAULT, METADATA)
                f.read(size)
                
    if data is None:
        raise ValueError("Could not find the DATA chunk in the Surfer 7 grid.")
        
    x_max = x_min + (nx - 1) * dx
    y_max = y_min + (ny - 1) * dy
    
    return nx, ny, x_min, x_max, y_min, y_max, dx, dy, data

if __name__ == "__main__":
    # Test script locally
    import sys
    if len(sys.argv) > 1:
        fpath = sys.argv[1]
        nx, ny, x0, x1, y0, y1, dx, dy, vals = read_surfer7(fpath)
        print(f"File: {fpath}")
        print(f"Dim : {nx} x {ny}")
        print(f"X   : {x0:.2f} to {x1:.2f} (dx={dx:.2f})")
        print(f"Y   : {y0:.2f} to {y1:.2f} (dy={dy:.2f})")
        print(f"Z   : min={np.nanmin(vals):.3f}, max={np.nanmax(vals):.3f}")
