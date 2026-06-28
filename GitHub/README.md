# StrawGravMT - Joint Inversion Platform

StrawGravMT is an advanced desktop application designed for geophysicists to perform Joint Inversion of Gravity and Magnetotelluric (MT) data. Built with a robust mathematical backend and an intuitive graphical user interface (GUI).

## Features
- **Single Gravity Inversion:** Perform 2D gravity inversion using CGLS (Conjugate Gradient Least Squares) and Tikhonov regularization.
- **Single MT Inversion:** Perform MT forward and inversion using Effective Gauss-Newton approaches.
- **Joint Inversion:** Combine Gravity and MT datasets using Cross-Gradient structural constraints to produce highly correlated subsurface models.
- **Dynamic Data Loading:** Automatically detects and parses various data formats (Comma-separated, space-separated, with or without headers).
- **Interactive Desktop UI:** Built using `pywebview`, providing a modern HTML/CSS/JS frontend connected directly to a high-performance Python backend.
- **Real-Time Visualization:** Live monitoring of terminal outputs, iteration progress, and real-time generation of subsurface cross-sections.

## Requirements
Ensure you have Python 3.9+ installed on your system.

Install the required dependencies:
```bash
pip install -r requirements.txt
```

## How to Run
To launch the application on Windows, double-click the `Run_StrawGravMT.bat` file, or run the following command in your terminal:
```bash
python main_desktop.py
```

## Usage Instructions
1. **Choose Gravity File:** Select your Gravity data file (supported formats: `.dat`, `.csv`, `.txt`).
2. **Choose EDI Folder:** Select the folder containing your Magnetotelluric `.edi` files.
3. **Choose Coord File:** Select the coordinate mapping file for your MT stations.
4. **Run Inversion:** Click the *RUN INVERSION* button and monitor the live progress on the terminal.
5. **View Results:** Navigate through the tabs (Single Gravity, Single MT, Joint Gravity, Joint MT, XG Map, Scatter Plot) to view generated cross-sections and convergence plots.

## Output and Cache
All processing results, including iteration logs, cross-sections, and data for external software (like Orange Data Mining), will be automatically saved in the `Backend AW/output` folder. Computations utilize a smart caching system in `Backend AW/output/cache` to greatly accelerate repetitive mathematical matrix operations (like Gravity Kernels).

## Copyright & License
Copyright (c) 2026 Ryandi Adhi. All Rights Reserved.
This software is proprietary and confidential. No part of this software may be reproduced or distributed without the prior written permission of the author.
See the [LICENSE](LICENSE) file for more details.
