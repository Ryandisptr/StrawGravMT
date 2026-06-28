document.addEventListener("DOMContentLoaded", () => {
    // Splash Screen
    const tl = gsap.timeline();
    tl.to(".splash-logo", { opacity: 1, scale: 1, duration: 1, ease: "back.out(1.7)" })
      .to(".splash-text", { opacity: 1, y: 0, duration: 0.8, ease: "power2.out" }, "-=0.5")
      .to(".splash-subtext", { opacity: 1, duration: 0.5 }, "-=0.3")
      .to({}, { duration: 1.5 })
      .to("#splash-screen", { opacity: 0, duration: 0.8, ease: "power2.inOut" })
      .call(() => {
          document.getElementById("splash-screen").style.display = "none";
          const mainApp = document.getElementById("main-app");
          mainApp.classList.remove("hidden");
          gsap.to(mainApp, { opacity: 1, duration: 0.5 });
      });

    // Elements
    const btnChooseGrav = document.getElementById("btn-choose-grav");
    const pathGrav = document.getElementById("path-grav");
    const btnChooseEdi = document.getElementById("btn-choose-edi");
    const pathEdi = document.getElementById("path-edi");
    const btnChooseCoord = document.getElementById("btn-choose-coord");
    const pathCoord = document.getElementById("path-coord");
    const btnRun = document.getElementById("btn-run-inversion");
    const terminal = document.getElementById("terminal-output");
    const statusDot = document.getElementById("status-dot");
    const statusText = document.getElementById("status-text");
    const resultImg = document.getElementById("result-image");
    const noResultText = document.getElementById("no-result-text");
    const tabBtns = document.querySelectorAll(".tab-btn");

    let pathData = { grav: "", edi: "", coord: "" };
    let resultsPaths = {
        single_grav: "",
        single_mt: "",
        joint_grav: "",
        joint_mt: ""
    };
    let activeTab = "single_grav";

    // Menu Actions
    document.getElementById("menu-exit").addEventListener("click", () => {
        if (window.pywebview && window.pywebview.api) {
            // Need to implement close_app in Api or just close window
            // window.close() might not work cleanly in all pywebview versions, but it's standard JS
            window.close();
        } else {
            alert("Exit only works in Desktop App mode.");
        }
    });

    // WinGLink Feature Integration
    document.getElementById("menu-open-model").addEventListener("click", async () => {
        if (window.pywebview && window.pywebview.api) {
            const folderPath = await window.pywebview.api.select_folder();
            if (folderPath) {
                const res = await fetch("/api/open-model", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: folderPath })
                });
                const data = await res.json();
                if (data.status === "ok") {
                    currentConfig = data.config;
                    addLog(`Model opened from ${folderPath}`);
                } else {
                    addLog(`Error opening model: ${data.error}`, true);
                }
            }
        } else {
            alert("Open Model requires desktop mode.");
        }
    });

    document.getElementById("menu-save-model").addEventListener("click", async () => {
        if (window.pywebview && window.pywebview.api) {
            const folderPath = await window.pywebview.api.select_folder();
            if (folderPath) {
                const res = await fetch("/api/save-model", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ path: folderPath })
                });
                const data = await res.json();
                if (data.status === "ok") {
                    addLog(`Model saved to ${folderPath}`);
                } else {
                    addLog(`Error saving model: ${data.error}`, true);
                }
            }
        } else {
            alert("Save Model requires desktop mode.");
        }
    });
    
    // Mesh line toggle
    document.getElementById("menu-mesh-line").addEventListener("click", async () => {
        await loadSettingsObj();
        const newVal = !(currentConfig.plot && currentConfig.plot.show_mesh);
        await fetch("/api/config", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ plot: { show_mesh: newVal } })
        });
        addLog(`Mesh lines ${newVal ? 'enabled' : 'disabled'}. Replotting...`);
        triggerReplot();
    });

    async function loadSettingsObj() {
        try {
            const res = await fetch("/api/config");
            currentConfig = await res.json();
        } catch(e) {}
    }

    async function triggerReplot() {
        try {
            const res = await fetch("/api/replot", { method: "POST" });
            const data = await res.json();
            if(data.status === 'started') {
                addLog("Replotting initialized...");
                startLogStream();
            }
        } catch (e) {
            addLog(`Error starting replot: ${e}`, true);
        }
    }

    function openModalWithData(modalId, setupFn) {
        loadSettingsObj().then(() => {
            setupFn();
            const modal = document.getElementById(modalId);
            modal.classList.remove("hidden");
            setTimeout(() => modal.classList.add("visible"), 10);
        });
    }

    // Color Scale
    document.getElementById("menu-color-scale").addEventListener("click", () => {
        openModalWithData("color-scale-modal", () => {
            if (currentConfig.plot) {
                document.getElementById("cs-den-vmin").value = currentConfig.plot.den_vmin;
                document.getElementById("cs-den-vmax").value = currentConfig.plot.den_vmax;
                document.getElementById("cs-logr-vmin").value = currentConfig.plot.logr_vmin;
                document.getElementById("cs-logr-vmax").value = currentConfig.plot.logr_vmax;
            }
        });
    });

    document.getElementById("save-color-scale").addEventListener("click", async () => {
        const update = {
            plot: {
                den_vmin: parseFloat(document.getElementById("cs-den-vmin").value),
                den_vmax: parseFloat(document.getElementById("cs-den-vmax").value),
                logr_vmin: parseFloat(document.getElementById("cs-logr-vmin").value),
                logr_vmax: parseFloat(document.getElementById("cs-logr-vmax").value),
            }
        };
        await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(update) });
        document.getElementById("color-scale-modal").querySelector(".close-modal").click();
        triggerReplot();
    });

    // View Area
    document.getElementById("menu-set-view-area").addEventListener("click", () => {
        openModalWithData("view-area-modal", () => {
            if (currentConfig.plot) {
                document.getElementById("va-x-min").value = currentConfig.plot.x_min;
                document.getElementById("va-x-max").value = currentConfig.plot.x_max;
                document.getElementById("va-z-min").value = currentConfig.plot.z_min;
                document.getElementById("va-z-max").value = currentConfig.plot.z_max;
            }
        });
    });

    document.getElementById("save-view-area").addEventListener("click", async () => {
        const update = {
            plot: {
                x_min: parseFloat(document.getElementById("va-x-min").value),
                x_max: parseFloat(document.getElementById("va-x-max").value),
                z_min: parseFloat(document.getElementById("va-z-min").value),
                z_max: parseFloat(document.getElementById("va-z-max").value),
            }
        };
        await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(update) });
        document.getElementById("view-area-modal").querySelector(".close-modal").click();
        triggerReplot();
    });

    // Range Editor
    document.getElementById("menu-range-editor").addEventListener("click", () => {
        openModalWithData("range-editor-modal", () => {
            if (currentConfig.grid) {
                document.getElementById("re-x-min").value = currentConfig.grid.filter_x_min;
                document.getElementById("re-x-max").value = currentConfig.grid.filter_x_max;
            }
        });
    });

    document.getElementById("save-range-editor").addEventListener("click", async () => {
        const update = {
            grid: {
                filter_x_min: parseFloat(document.getElementById("re-x-min").value),
                filter_x_max: parseFloat(document.getElementById("re-x-max").value)
            }
        };
        await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(update) });
        document.getElementById("range-editor-modal").querySelector(".close-modal").click();
        addLog("Range filter updated. It will apply on the next inversion.");
    });

    // Modals
    const settingsModal = document.getElementById("settings-modal");
    const helpModal = document.getElementById("help-modal");

    document.getElementById("menu-settings").addEventListener("click", () => {
        loadSettings();
        settingsModal.classList.remove("hidden");
        // small delay for transition
        setTimeout(() => settingsModal.classList.add("visible"), 10);
    });
    
    document.getElementById("menu-help").addEventListener("click", () => {
        helpModal.classList.remove("hidden");
        setTimeout(() => helpModal.classList.add("visible"), 10);
    });

    document.querySelectorAll(".close-modal").forEach(btn => {
        btn.addEventListener("click", (e) => {
            const modal = e.target.closest(".modal");
            modal.classList.remove("visible");
            setTimeout(() => modal.classList.add("hidden"), 300);
        });
    });

    // Tabs
    tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            tabBtns.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            activeTab = btn.getAttribute("data-target");
            displayResultImage();
        });
    });

    function displayResultImage() {
        const path = resultsPaths[activeTab];
        if (path) {
            resultImg.src = path + "?t=" + new Date().getTime(); // prevent cache
            resultImg.classList.remove("hidden");
            noResultText.classList.add("hidden");
        } else {
            resultImg.classList.add("hidden");
            noResultText.classList.remove("hidden");
        }
    }

    async function fetchResults() {
        try {
            const res = await fetch("/api/results");
            const data = await res.json();
            resultsPaths = { ...resultsPaths, ...data };
            displayResultImage();
        } catch(e) {
            console.error("Error fetching results", e);
        }
    }
    
    // Initial fetch
    // fetchResults(); // Removed so it starts empty as requested

    // Settings logic
    let currentConfig = {};
    async function loadSettings() {
        const formDiv = document.getElementById("settings-form");
        formDiv.innerHTML = "<p>Loading...</p>";
        try {
            const res = await fetch("/api/config");
            currentConfig = await res.json();
            renderSettingsForm(currentConfig);
        } catch(e) {
            formDiv.innerHTML = "<p>Error loading configuration.</p>";
        }
    }

    function renderSettingsForm(config) {
        const formDiv = document.getElementById("settings-form");
        formDiv.innerHTML = "";
        
        // Render only specific sections to avoid clutter
        const sectionsToEdit = ["grid", "grav", "mt", "joint"];
        
        sectionsToEdit.forEach(section => {
            if (config[section]) {
                const group = document.createElement("div");
                group.className = "settings-group";
                group.innerHTML = `<h4>${section.toUpperCase()} Parameters</h4>`;
                
                Object.keys(config[section]).forEach(key => {
                    const val = config[section][key];
                    const row = document.createElement("div");
                    row.className = "setting-row";
                    
                    let inputHtml = "";
                    if (typeof val === "boolean") {
                        inputHtml = `<input type="checkbox" id="${section}-${key}" ${val ? "checked" : ""}>`;
                    } else if (typeof val === "number") {
                        inputHtml = `<input type="number" id="${section}-${key}" value="${val}" step="any">`;
                    } else {
                        inputHtml = `<input type="text" id="${section}-${key}" value="${val}">`;
                    }
                    
                    row.innerHTML = `<label for="${section}-${key}">${key}</label>${inputHtml}`;
                    group.appendChild(row);
                });
                formDiv.appendChild(group);
            }
        });
    }

    document.getElementById("save-settings").addEventListener("click", async () => {
        const btn = document.getElementById("save-settings");
        btn.textContent = "Saving...";
        
        // Gather data
        const updatedConfig = {};
        const sectionsToEdit = ["grid", "grav", "mt", "joint"];
        
        sectionsToEdit.forEach(section => {
            if (currentConfig[section]) {
                updatedConfig[section] = {};
                Object.keys(currentConfig[section]).forEach(key => {
                    const el = document.getElementById(`${section}-${key}`);
                    if (el) {
                        if (el.type === "checkbox") {
                            updatedConfig[section][key] = el.checked;
                        } else {
                            updatedConfig[section][key] = el.value;
                        }
                    }
                });
            }
        });

        try {
            await fetch("/api/config", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(updatedConfig)
            });
            setTimeout(() => {
                btn.textContent = "Saved!";
                setTimeout(() => {
                    btn.textContent = "Save Config";
                    document.getElementById("close-settings").click();
                }, 1000);
            }, 500);
        } catch(e) {
            btn.textContent = "Error!";
            console.error(e);
        }
    });

    // Run Inversion
    function checkRunReady() {
        if (pathData.grav && pathData.edi && pathData.coord) {
            btnRun.disabled = false;
        } else {
            btnRun.disabled = true;
        }
    }

    btnChooseGrav.addEventListener("click", async () => {
        if (window.pywebview && window.pywebview.api && window.pywebview.api.select_file) {
            const file = await window.pywebview.api.select_file("grav");
            if (file) {
                pathData.grav = file;
                pathGrav.textContent = file;
                checkRunReady();
            }
        }
    });

    btnChooseEdi.addEventListener("click", async () => {
        if (window.pywebview && window.pywebview.api && window.pywebview.api.select_edi) {
            const folder = await window.pywebview.api.select_edi();
            if (folder) {
                pathData.edi = folder;
                pathEdi.textContent = folder;
                checkRunReady();
            }
        }
    });

    btnChooseCoord.addEventListener("click", async () => {
        if (window.pywebview && window.pywebview.api && window.pywebview.api.select_file) {
            const file = await window.pywebview.api.select_file("coord");
            if (file) {
                pathData.coord = file;
                pathCoord.textContent = file;
                checkRunReady();
            }
        }
    });

    btnRun.addEventListener("click", async () => {
        if (!pathData.grav || !pathData.edi || !pathData.coord) return;
        
        btnRun.disabled = true;
        btnRun.innerHTML = `PROCESSING...`;
        statusDot.classList.add("running");
        statusText.textContent = "Running Inversion...";
        terminal.innerHTML = "";
        
        // Clear previous results UI
        resultsPaths = { single_grav: "", single_mt: "", joint_grav: "", joint_mt: "" };
        displayResultImage();
        
        try {
            const res = await fetch("/api/run-inversion", { 
                method: "POST", 
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(pathData)
            });
            const data = await res.json();
            if(data.status === 'started') {
                addLog("Inversion process initialized...");
                startLogStream();
            } else {
                addLog(`Process state: ${data.status}`, true);
                resetRunButton();
            }
        } catch (error) {
            addLog(`Error starting inversion: ${error}`, true);
            resetRunButton();
        }
    });

    function resetRunButton() {
        btnRun.disabled = false;
        btnRun.innerHTML = "Run Inversion";
        statusDot.classList.remove("running");
        statusText.textContent = "Idle";
    }

    function addLog(msg, isError = false) {
        const div = document.createElement("div");
        div.className = "log-line" + (isError ? " error" : "");
        div.textContent = `> ${msg}`;
        terminal.appendChild(div);
        terminal.scrollTop = terminal.scrollHeight;
    }

    let eventSource = null;
    let resultPollInterval = null;
    function startLogStream() {
        if (eventSource) eventSource.close();
        
        eventSource = new EventSource("/api/stream-logs");
        
        if (resultPollInterval) clearInterval(resultPollInterval);
        resultPollInterval = setInterval(fetchResults, 2000);
        
        eventSource.onmessage = function(event) {
            const data = JSON.parse(event.data);
            const msg = data.msg;
            
            if (msg === "[API_FINISHED]") {
                eventSource.close();
                if (resultPollInterval) clearInterval(resultPollInterval);
                resetRunButton();
                addLog("=== PROCESS FINISHED ===", false);
                // Refresh results after run
                fetchResults();
            } else if (msg.startsWith("!!!")) {
                addLog(msg, true);
            } else {
                addLog(msg);
            }
        };
    }

    // ==========================================
    // Interactive Mesh Editor Logic
    // ==========================================
    const meshModal = document.getElementById("mesh-editor-modal");
    const meshCanvas = document.getElementById("mesh-canvas");
    const ctx = meshCanvas.getContext("2d");
    
    let meshData = { res: [], den: [] };
    let currentProp = "res"; // or "den"
    let vMin = 1, vMax = 10000;
    let isLogScale = true;
    let paintValue = 100;
    const CELL_SIZE = 15;
    
    document.getElementById("menu-edit-mesh").addEventListener("click", () => {
        loadMeshFromServer();
        meshModal.classList.remove("hidden");
        setTimeout(() => meshModal.classList.add("visible"), 10);
    });
    
    document.getElementById("btn-reset-mesh").addEventListener("click", () => {
        loadMeshFromServer();
    });
    
    document.getElementById("close-mesh-editor").addEventListener("click", () => {
        meshModal.classList.remove("visible");
        setTimeout(() => meshModal.classList.add("hidden"), 300);
    });
    
    async function loadMeshFromServer() {
        try {
            const res = await fetch("/api/mesh");
            meshData = await res.json();
            document.getElementById("mesh-property-select").dispatchEvent(new Event("change"));
        } catch (e) {
            console.error("Failed to load mesh", e);
            alert("Failed to load mesh data from backend.");
        }
    }
    
    document.getElementById("mesh-property-select").addEventListener("change", (e) => {
        currentProp = e.target.value;
        if (currentProp === "res") {
            document.getElementById("mesh-vmin").value = 1;
            document.getElementById("mesh-vmax").value = 10000;
            document.getElementById("mesh-log-scale").checked = true;
            document.getElementById("mesh-paint-value").value = 100;
        } else {
            document.getElementById("mesh-vmin").value = 2.0;
            document.getElementById("mesh-vmax").value = 3.0;
            document.getElementById("mesh-log-scale").checked = false;
            document.getElementById("mesh-paint-value").value = 2.67;
        }
        applyRangeAndRender();
    });
    
    document.getElementById("btn-apply-range").addEventListener("click", applyRangeAndRender);
    
    function applyRangeAndRender() {
        vMin = parseFloat(document.getElementById("mesh-vmin").value);
        vMax = parseFloat(document.getElementById("mesh-vmax").value);
        isLogScale = document.getElementById("mesh-log-scale").checked;
        paintValue = parseFloat(document.getElementById("mesh-paint-value").value);
        renderMesh();
    }
    
    function renderMesh() {
        const matrix = meshData[currentProp];
        if (!matrix || matrix.length === 0) return;
        
        const nz = matrix.length;
        const nx = matrix[0].length;
        
        meshCanvas.width = nx * CELL_SIZE;
        meshCanvas.height = nz * CELL_SIZE;
        
        // Simple Jet-like colormap
        function getColor(val) {
            let norm = 0;
            if (isLogScale) {
                const logVal = Math.log10(Math.max(val, 1e-10));
                const logMin = Math.log10(Math.max(vMin, 1e-10));
                const logMax = Math.log10(Math.max(vMax, 1e-10));
                norm = (logMax === logMin) ? 0 : (logVal - logMin) / (logMax - logMin);
            } else {
                norm = (vMax === vMin) ? 0 : (val - vMin) / (vMax - vMin);
            }
            norm = Math.max(0, Math.min(1, norm));
            
            // Jet interpolation: Blue(0) -> Cyan(0.25) -> Green(0.5) -> Yellow(0.75) -> Red(1)
            let r=0, g=0, b=0;
            if(norm < 0.25) { r=0; g=4*norm; b=1; }
            else if(norm < 0.5) { r=0; g=1; b=1-4*(norm-0.25); }
            else if(norm < 0.75) { r=4*(norm-0.5); g=1; b=0; }
            else { r=1; g=1-4*(norm-0.75); b=0; }
            
            return `rgb(${Math.round(r*255)},${Math.round(g*255)},${Math.round(b*255)})`;
        }
        
        ctx.clearRect(0, 0, meshCanvas.width, meshCanvas.height);
        
        for (let z = 0; z < nz; z++) {
            for (let x = 0; x < nx; x++) {
                ctx.fillStyle = getColor(matrix[z][x]);
                ctx.fillRect(x * CELL_SIZE, z * CELL_SIZE, CELL_SIZE, CELL_SIZE);
                // Draw grid lines
                ctx.strokeStyle = "rgba(0,0,0,0.2)";
                ctx.strokeRect(x * CELL_SIZE, z * CELL_SIZE, CELL_SIZE, CELL_SIZE);
            }
        }
    }
    
    // Painting interaction
    let isPainting = false;
    
    function paintCell(e) {
        if (!isPainting) return;
        const matrix = meshData[currentProp];
        if (!matrix || matrix.length === 0) return;
        
        const rect = meshCanvas.getBoundingClientRect();
        const scaleX = meshCanvas.width / rect.width;
        const scaleY = meshCanvas.height / rect.height;
        
        const xPos = (e.clientX - rect.left) * scaleX;
        const yPos = (e.clientY - rect.top) * scaleY;
        
        const gridX = Math.floor(xPos / CELL_SIZE);
        const gridZ = Math.floor(yPos / CELL_SIZE);
        
        const nz = matrix.length;
        const nx = matrix[0].length;
        
        if (gridZ >= 0 && gridZ < nz && gridX >= 0 && gridX < nx) {
            paintValue = parseFloat(document.getElementById("mesh-paint-value").value);
            matrix[gridZ][gridX] = paintValue;
            renderMesh();
        }
    }
    
    meshCanvas.addEventListener("mousedown", (e) => {
        isPainting = true;
        paintCell(e);
    });
    meshCanvas.addEventListener("mousemove", paintCell);
    window.addEventListener("mouseup", () => isPainting = false);
    
    document.getElementById("save-mesh").addEventListener("click", async () => {
        const btn = document.getElementById("save-mesh");
        btn.textContent = "Saving...";
        try {
            await fetch("/api/mesh", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(meshData)
            });
            setTimeout(() => btn.textContent = "Saved!", 500);
            setTimeout(() => btn.textContent = "Save Mesh to Backend", 2000);
        } catch(e) {
            btn.textContent = "Error!";
            console.error(e);
        }
    });
    
    // Copy to Bitmap Export
    function exportToBitmap() {
        if (!meshData.res || meshData.res.length === 0) return;
        
        const link = document.createElement('a');
        link.download = `StrawGravMT_${currentProp}_mesh.png`;
        link.href = meshCanvas.toDataURL('image/png');
        link.click();
    }
    
    document.getElementById("btn-export-bitmap").addEventListener("click", exportToBitmap);
    
    const menuBitmap = document.getElementById("menu-copy-bitmap");
    if(menuBitmap) {
        menuBitmap.addEventListener("click", () => {
            if(document.getElementById("mesh-editor-modal").classList.contains("visible")) {
                exportToBitmap();
            } else {
                alert("Please open the Mesh Editor first to export its bitmap.");
            }
        });
    }

});
