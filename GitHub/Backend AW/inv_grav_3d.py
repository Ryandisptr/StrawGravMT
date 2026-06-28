import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import minimize
import time

class FastGrav3D:
    """
    3D Gravity Forward and Adjoint (Gradient) Engine using FFT Convolution.
    Based on Blakely (1995) rectangular prism analytical solution.
    Avoids OOM by not building the full Jacobian Matrix G.
    """
    def __init__(self, nx, ny, nz, dx, dy, dz_array):
        """
        nx, ny, nz: number of cells in x, y, z
        dx, dy: cell sizes in x and y (meters)
        dz_array: array of cell thicknesses in z (meters) of length nz
        """
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz_array = dz_array
        
        self.gamma = 6.67430e-3 # m^3 / (kg s^2) related scaling. To get mGal from g/cm^3 (SI unit conversions combined)
        # G = 6.674e-11 m^3/kg/s^2
        # Density in g/cm^3 = 1000 kg/m^3
        # Gravity in mGal = 1e-5 m/s^2
        # Factor: 6.674e-11 * 1000 / 1e-5 = 6.674e-3
        
        print("[FastGrav3D] Building 3D Convolution Kernel...")
        t0 = time.time()
        self.kernel_3d = self._build_kernel()
        print(f"[FastGrav3D] Kernel built in {time.time()-t0:.2f}s. Shape={self.kernel_3d.shape}")

    def _prism_gravity(self, x, y, z_top, z_bottom, x1, x2, y1, y2):
        """
        Calculates gravity effect of a single rectangular prism at observation point (x,y,0)
        Using the Nagy (1966) / Blakely (1995) formula.
        Returns effect per unit density (1 g/cc).
        """
        # Distances from observation point
        X1 = x - x1
        X2 = x - x2
        Y1 = y - y1
        Y2 = y - y2
        Z1 = 0 - z_top     # Observation is at surface Z=0
        Z2 = 0 - z_bottom
        
        def g_func(X, Y, Z):
            R = np.sqrt(X**2 + Y**2 + Z**2)
            # Avoid division by zero warnings
            R = np.where(R == 0, 1e-10, R)
            
            term1 = X * np.log(Y + R + 1e-10)
            term2 = Y * np.log(X + R + 1e-10)
            term3 = -Z * np.arctan2(X * Y, Z * R)
            return term1 + term2 + term3

        sum_g = 0
        for i, X in enumerate([X1, X2]):
            sgn_x = -1 if i == 0 else 1
            for j, Y in enumerate([Y1, Y2]):
                sgn_y = -1 if j == 0 else 1
                for k, Z in enumerate([Z1, Z2]):
                    sgn_z = -1 if k == 0 else 1
                    sgn = sgn_x * sgn_y * sgn_z
                    sum_g += sgn * g_func(X, Y, Z)
                    
        return self.gamma * sum_g

    def _build_kernel(self):
        """
        Builds the 3D base convolution kernel.
        The kernel must be symmetric around the origin to allow 2D spatial convolution.
        Size of kernel in X and Y must be (2*nx-1, 2*ny-1) to fully overlap grids.
        """
        # Kernel grid sizes to allow valid 'same' convolution equivalent span:
        # Actually for 'same' mode in fftconvolve, padding is handled.
        # But physically, we need kernel span from -(nx-1)*dx to +(nx-1)*dx 
        # so shape should be (2*nx-1, 2*ny-1, nz).
        k_nx = 2 * self.nx - 1
        k_ny = 2 * self.ny - 1
        
        # Center of the kernel grid
        cx = k_nx // 2
        cy = k_ny // 2
        
        # Physical coordinates of kernel nodes (observation at origin 0,0,0)
        # Prism centers
        x_centers = (np.arange(k_nx) - cx) * self.dx
        y_centers = (np.arange(k_ny) - cy) * self.dy
        
        X, Y = np.meshgrid(x_centers, y_centers, indexing='ij')
        
        kernel = np.zeros((k_nx, k_ny, self.nz))
        
        z_curr = 0.0
        for iz in range(self.nz):
            thick = self.dz_array[iz]
            z_top = z_curr
            z_bottom = z_curr + thick
            
            # Sub-block bounds relative to center
            hx = self.dx / 2.0
            hy = self.dy / 2.0
            
            # Vectorized prism gravity calculation
            kernel[:, :, iz] = self._prism_gravity(
                0.0, 0.0, 
                z_top, z_bottom,
                X - hx, X + hx,
                Y - hy, Y + hy
            )
            z_curr += thick
            
        return kernel

    def forward(self, density_3d):
        """
        density_3d: (nx, ny, nz) numpy array of density contrast in g/cc
        Returns:
            d_calc: (nx, ny) numpy array of calculated gravity anomaly
        """
        d_calc = np.zeros((self.nx, self.ny))
        
        for iz in range(self.nz):
            # 2D spatial convolution per depth slice
            layer_dens = density_3d[:, :, iz]
            layer_kernel = self.kernel_3d[:, :, iz]
            
            # Convolution
            conv_res = fftconvolve(layer_dens, layer_kernel, mode='same')
            d_calc += conv_res
            
        return d_calc

    def gradient_adjoint(self, residual_2d):
        """
        residual_2d: (nx, ny) grid of (d_calc - d_obs)
        Returns:
            grad_3d: (nx, ny, nz) grid of objective function gradients w.r.t block density
        """
        grad_3d = np.zeros((self.nx, self.ny, self.nz))
        
        for iz in range(self.nz):
            layer_kernel = self.kernel_3d[:, :, iz]
            # Cross-correlation is convolution with flipped kernel
            flipped_kernel = np.flipud(np.fliplr(layer_kernel))
            
            grad_3d[:, :, iz] = fftconvolve(residual_2d, flipped_kernel, mode='same')
            
        return grad_3d

class Grav3DInversion:
    def __init__(self, fwd_engine: FastGrav3D, d_obs, depth_weights=None, rho0=2.67, alpha_s=0.5):
        self.fwd = fwd_engine
        self.d_obs = d_obs
        self.alpha_s = alpha_s # Smoothing / Regularization weight tradeoff
        
        # Initial model (homogeneous)
        self.rho0 = rho0
        self.n_cells = self.fwd.nx * self.fwd.ny * self.fwd.nz
        
        if depth_weights is None:
            self.Wz2 = np.ones(self.n_cells)
        else:
            self.Wz2 = depth_weights**2
        
    def _misfit(self, m_1d):
        m_3d = m_1d.reshape((self.fwd.nx, self.fwd.ny, self.fwd.nz))
        
        # Forward data
        d_calc = self.fwd.forward(m_3d)
        res = d_calc - self.d_obs
        
        # Data Misfit Phi_d
        phi_d = 0.5 * np.sum(res**2)
        
        # Depth-Weighted Smallness Regularization
        delta_m = m_1d - self.rho0
        phi_m = 0.5 * np.sum(self.Wz2 * delta_m**2)
        
        phi = phi_d + self.alpha_s * phi_m
        
        # Gradient
        grad_data_3d = self.fwd.gradient_adjoint(res)
        grad_data = grad_data_3d.flatten()
        
        # Scaling parameter alpha_s should balance the gradients
        grad_m = self.Wz2 * delta_m
        
        # We need phi_d and phi_m to be loosely in the same scale for L-BFGS-B
        # Gravity residual squares can be very large (e.g. 1000s)
        scale = 1e-2
        
        grad = grad_data + self.alpha_s * grad_m
        phi = phi_d + self.alpha_s * phi_m
        
        return phi * scale, grad * scale

    def run_inversion(self, max_iter=20, bounds=(2.0, 3.2), callback=None):
        # We invert for density contrast (delta_rho), so initial model is 0.0
        m0 = np.zeros(self.n_cells)
        
        # Bounds for contrast
        d_min = bounds[0] - self.rho0
        d_max = bounds[1] - self.rho0
        bounds_lst = [(d_min, d_max)] * self.n_cells
        
        print(f"[Grav3D] Starting L-BFGS-B Inversion... Cells: {self.n_cells}")
        print(f"[Grav3D] Base rho0: {self.rho0}. Contrast bounds: ({d_min:.2f}, {d_max:.2f})")
            
        res = minimize(
            self._misfit,
            m0,
            method='L-BFGS-B',
            jac=True,
            bounds=bounds_lst,
            callback=callback,
            options={'maxiter': max_iter, 'disp': True, 'ftol': 1e-7, 'gtol': 1e-5}
        )
        
        print(f"[Grav3D] Inversion Finished in {res.nit} iters. Success: {res.success}")
        
        # Add rho0 back to get absolute density
        m_abs = res.x + self.rho0
        return m_abs.reshape((self.fwd.nx, self.fwd.ny, self.fwd.nz)), res

if __name__ == "__main__":
    # Quick Test
    nx, ny, nz = 10, 10, 5
    dx, dy = 100., 100.
    dz_arr = np.full(nz, 100.)
    
    fg = FastGrav3D(nx, ny, nz, dx, dy, dz_arr)
    
    # Synthetic target
    rho_true = np.full((nx, ny, nz), 2.67)
    rho_true[4:6, 4:6, 1:3] = 3.0 # Density anomaly
    
    d_obs = fg.forward(rho_true)
    
    inv = Grav3DInversion(fg, d_obs, rho0=2.67, alpha_s=0.1)
    m_inv, result = inv.run_inversion(max_iter=10)
    print("True Max Anomaly:", rho_true.max(), "Inv Max Anomaly:", m_inv.max())

