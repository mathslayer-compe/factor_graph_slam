# LiDAR-based SLAM
This project consists of six sections:

1) Odometry Tracking (```odometry.py```)
2) Scan Matching using ICP (```icp_2d.py```, ```lidar_scans.py```, ```scan_matching.py```) (ICP warm-up in the ```icp_warm_up``` directory in ```utils.py```) 
3) Occupancy Grid Mapping (```occupancy_mapping.py```)
4) Texture Mapping (```texture_mapping.py```)
5) Pose Graph Optimization (```factor_graph.py```)
6) Optimized Trajectory Plotting and Grid/Texture Mapping over time (```optimized_mapping.py```)
## Abstract ([PDF](https://drive.google.com/uc?export=download&id=18DbV41p0AEYH5FGRJZNwDYz02CsP2bcA))
Autonomous robots must be able to estimate their own pose while simultaneously constructing a map of the surrounding environment in order to navigate safely and reliably. This project addresses LiDAR-based SLAM for a differential drive robot operating in an indoor environment using asynchronous measurements from wheel encoders, an inertial measurement unit,a 2-D LiDAR scanner and an RGB-D camera.The system progressively refines the robot trajectory and constructs consistent occupancy and texture maps using odometry, ICPscan matching, and pose graph optimization.

## Odometry Tracking

### Overview
Estimates the robot's trajectory using encoder and IMU data through a differential drive motion model.

### Implementation Details

#### 1. Sensor Data Processing
- **Encoders**: 4 wheel encoders (FR, FL, RR, RL) providing tick counts
  - Conversion: 0.0022 m/tick 
  - Left/right wheel distances averaged separately, then combined for linear displacement
- **IMU**: Provides yaw rate 
  - Interpolated to match encoder timestamps for synchronization

#### 2. Differential Drive Kinematics
The motion model integrates pose updates at each timestep using:

$$x_{t+1} = x_t + d_{linear} * sinc(\omega*\tau/2) * cos(\theta_t + \omega * \tau/2)$$
$$y_{t+1} = y_t + d_{linear} * sinc(\omega*\tau/2) * sin(\theta_t + \omega * \tau/2)$$
$$\theta_{t+1} = \theta_t + \omega * \tau $$


Where:
- $d_{linear}$: Average linear displacement from left/right wheels
- $\omega$: Angular velocity from IMU

#### 3. Outputs
- **Trajectory visualization**: 2D plot of (x, y) path
- **Time-series plots**: x(t), y(t), $\theta$(t) vs. time for analysis

### Results
Produces smooth odometry estimates with accumulated drift over time, serving as the initial trajectory estimate for ICP refinement

### Testing
```bash
cd code
python -m odometry 20
```
**NOTE**: Replace 20 with 21 when running with dataset 21

## Scan Matching Using ICP

### Overview
Refines odometry trajectory by aligning consecutive LiDAR scans using the Iterative Closest Point (ICP) algorithm.

### File Structure
- `icp_2d.py`: Core ICP algorithm implementation
- `lidar_scans.py`: LiDAR data loading and coordinate transformation
- `scan_matching.py`: Main pipeline integrating odometry and ICP

### Implementation Details

#### 1. LiDAR Data Processing (`lidar_scans.py`)

**Data Loading:**
- Reads Hokuyo scans
- Range filtering: 0.1m to 30m (removes invalid readings)
- Timestamp extraction for synchronization

**Coordinate Transformation:**

Sensor Frame to Body Frame:
- LiDAR offset: x = +0.29833m (forward), y = 0m, yaw = 0
- Converts polar (range, angle) to Cartesian (x, y)
- Applies rigid body transformation to robot center

**Output:** (N, 2) array of valid points in robot body frame

#### 2. ICP Algorithm (`icp_2d.py`)

**Core Components:**

**(a) Correspondence Matching (`find_correspondences`)**
- **Method:** KDTree nearest neighbor search
- **Outlier Rejection:** Filters correspondences beyond 1.0m distance threshold
- **Adaptive Fallback:** Uses 90th percentile threshold if too few matches found

**(b) Transformation Estimation (`kabsch`)**
- **Algorithm:** Kabsch algorithm

**(c) ICP Iteration (`icp`)**
- **Initialization:** Uses odometry estimate for initial pose estimate
- **Iterations:** 20 iterations

**Key Parameters:**
- Distance threshold: 1.0m (accounts for odometry uncertainty)
- Max iterations: 20
- Minimum correspondences: 3 (for stable estimation)

#### 3. Scan Matching Pipeline (`scan_matching.py`)

**Workflow:**

**(a) Timestamp Synchronization**
- Matches each LiDAR scan timestamp to nearest encoder timestamp
- Handles asynchronous sensor data

**(b) Odometry Delta Computation**
- Extracts relative motion between consecutive poses from odometry
- Converts world-frame delta to body-frame using current orientation:

  $$x_{B, t+1} - x_{B, t} = cos(\theta_t) * (x_{W, t+1} - x_{W, t}) + sin(\theta_t) * (y_{W, t+1} - y_{W, t})$$

  $$y_{B, t+1} - y_{B, t} = -sin(\theta_t) * (x_{W, t+1} - x_{W, t}) + cos(\theta_t) * (y_{W, t+1} - y_{W, t})


**(c) ICP Refinement**
- Runs ICP on consecutive scan pairs ($t$ to $t+1$)
- Uses odometry delta as initialization
- Obtains refined relative transformation

**(d) Pose Integration**
- Converts ICP body frame delta back to world frame:

  $$x_{W, t+1} - x_{W, t} = cos(\theta_t) * (x_{B, t+1} - x_{B, t}) - sin(\theta_t) * (y_{B, t+1} - y_{B, t})$$

   $$y_{W, t+1} - y_{W, t} = sin(\theta_t) * (x_{B, t+1} - x_{B, t}) + cos(\theta_t) * (y_{B, t+1} - y_{B, t})$$

- Accumulates refined poses to build corrected trajectory

### Testing
```bash
cd code
python -m scan_matching 20
```
**NOTE**: Replace 20 with 21 when running with dataset 21

## Occupancy Grid Mapping

### Overview
Constructs a 2D occupancy grid map using LiDAR scans and the ICP-refined trajectory. Implements probabilistic mapping with log-odds representation and Bresenham ray tracing.

### Implementation Details

#### 1. Map Representation (`create_map`)

**Grid Structure:**
- **Resolution:** 5cm (0.05m) per cell
- **Bounds:** -15m to 25m on x-axis and -10m to 25m on y-axis
- **Size:** 800 × 700 cells (40m × 35m coverage)
- **Data Structure:** Log-odds grid for numerical stability

**Log-Odds Formulation:**

$$L(m_i) = log(\frac{P(m_i | occupied)} {P(m_i | free)})$$


Where:
- **Occupied update:** L += log(4)
- **Free update:** L -= log(4)
- **Conversion to probability:** $P = \frac{e^L}{1 + e^{L}}$

#### 2. Coordinate Transformations

**(a) World to Grid Conversion (`world_to_grid`)**
$$x_{grid} = \frac{x_{W}-x_{min}}{resolution}$$
$$y_{grid} = \frac{y_{W} - y_{min}}{resolution}$$

Converts metric coordinates to discrete grid indices.

**NOTE**: $x_{min}$ and $y_{min}$ are the minimum coordinate points of the x and y axes on the map

**(b) Robot Body Frame to World Frame Conversion(`transform_scan_to_world`)**

$$R(\theta) = \begin{bmatrix} cos(\theta) && -sin(\theta)
\\\
sin(\theta) && cos(\theta)
 \end{bmatrix}$$

$$\begin{bmatrix} x_W \\\ y_W \end{bmatrix} = R(\theta) * p_B + \begin{bmatrix} x_B \\\ y_B \end{bmatrix}$$


Applies 2D rotation and translation to align scan with world frame.

#### 3. Occupancy Update Algorithm (`update_map_with_scan`)

**Process for each LiDAR scan:**

**(a) Range Filtering**
Removes invalid readings (too close (<0.1m), max range(>30m), or infinite).

**(b) Coordinate Transformation**
- Convert scan points from robot body frame to world frame
- Project world coordinates onto grid indices

**(c) Ray Tracing (Bresenham Algorithm)**
For each detected obstacle:

1. **Trace ray** from robot position to hit point using Bresenham's line algorithm
   
2. **Update free cells** (ray path, excluding endpoints):

3. **Update occupied cell** (obstacle location):

#### 4. Probability Conversion (`get_occupancy_map`)

#### 5. Full Map Construction (`build_full_map`)

**Pipeline:**
1. Load ICP-refined trajectory (~4962 poses)
2. Load LiDAR scans synchronized to trajectory
3. For each pose:
   - Extract LiDAR scan at corresponding timestamp
   - Transform scan to world frame using robot pose
   - Update occupancy grid via ray tracing
4. Convert final log-odds to probabilities
5. Visualize as grayscale image (white = free, black = occupied)

### Mathematical Foundation

#### Inverse Sensor Model

**Assumption:** Binary occupancy with inverse sensor model:

$$P(m_i = occ | z, x) = \begin{cases}
    P_{occ}  ,  \text{   if cell contains obstacle endpoint} \\
    P_{free}  ,  \text{  if cell lies on ray before endpoint} \\ 
    P_{prior}  , \text{   if cell not observed by this scan}
\end{cases}$$


**Log-odds update rule:**
$$L_t(m_i) = L_{t-1}(m_i) + log(\frac{P(m_i | z_t, x_t)} {P(m_i)})$$

### Testing
```bash
cd code
python -m occupancy_mapping 20
```

**NOTE**: Replace 20 with 21 when running with dataset 21

## Texture Mapping

### Overview
Projects RGB-D images onto the occupancy grid to create a colored floor texture map. Combines geometric reconstruction (depth) with appearance (color) for richer environmental representation.

### Implementation Details

#### 1. Kinect RGB-D Data Loading

**Data Sources:**
- **RGB images**
- **Disparity images** 
- **Timestamps:** Separate for RGB and disparity (asynchronous capture)

**Hardware:** Kinect 
- RGB camera
- Depth sensor
- Stereo baseline: ~7.5cm between IR projector and IR camera

#### 2. Disparity to Depth Conversion (`disparity_to_depth_and_rgb`)

**Step 1: Disparity to Depth Mapping**

Kinect provides raw disparity values d (uint16). Convert to metric depth:

$ dd = -0.00304 * d + 3.31 $       

$depth = 1.03 / dd$

**Parameters:**
- -0.00304: Disparity scaling factor (Kinect calibration)
- 3.31: Disparity offset
- 1.03: Focal length * baseline product (meters)

**Step 2: RGB-Disparity Alignment**

RGB and depth cameras are not co-located (stereo baseline ~7.5cm). Must project disparity pixel to corresponding RGB pixel:

$ rgbi = \lfloor \frac{(526.37 * i) + 19276 - (7877.07 * dd)} {585.051}\rfloor$

$rgbj = \lfloor\frac{(526.37 * j) + 16662}{585.051}\rfloor$

**Step 3: 3D Point Reconstruction**

Convert 2D pixel + depth → 3D point in camera frame using pinhole camera model:

$x = (j - cx)  * (depth / fx)$

$y = (i - cy) * (depth / fy)$

$z = depth$


**Camera intrinsics:**
- fx = fy = 585.05: Focal lengths (pixels)
- cx = 242.94, cy = 315.84: Principal point (image center offset)

**Projection matrix:**

$$K = \begin{bmatrix} 585.05 &&   0  &&   242.94 \\\
      0   &&   585.05  && 315.84 \\\
       0   &&    0    &&  1   \end{bmatrix}$$


**Output:** (N, 6) array where each row is [x, y, z, r, g, b]
- (x, y, z): 3D coordinates in camera frame (meters)
- (r, g, b): RGB color values (0-255)

#### 3. Camera Frame to World Frame Transformation (`transform_rgbd_to_world`)

**Stage 1: Camera to Robot Body Frame**

Camera is mounted on robot with:
- **Translation offset:** [0.18, 0.005, 0.36] meters (forward, left, up)
- **Pitch:** -0.314 rad (tilted downward to see floor)
- **Yaw:** 0.021 rad


$$R_{pitch} = \begin{bmatrix} cos(\theta) &&  0  &&  sin(\theta) \\\
             0 &&      1 &&    0 \\\
           -sin(\theta) &&   0 &&  cos(\theta) \end{bmatrix}$$

$$R_{yaw} = \begin{bmatrix} cos(\psi) &&-sin(\psi) &&  0 \\\
         sin(\psi) && cos(\psi) &&  0 \\
          0 &&       0  &&   1 \end{bmatrix} $$

Let T be the transformation matrix

$$ T  = R_{yaw} * R_{pitch} $$

$$ p_{robot} = Tp_{camera} + \begin{bmatrix} 0.18 \\\ 0.005 \\\ 0.36\end{bmatrix}$$


**Stage 2: Robot Body to World Frame**

Apply robot's pose in world frame:

$$ _{B}R_{W} = \begin{bmatrix} cos(\theta) && -sin(\theta) && 0 \\\
sin(\theta) && cos(\theta) && 0 \\\
0 && 0 && 1 \end{bmatrix}$$

$$p_W = _{B}R_{W}p_B + \begin{bmatrix} x_B \\\ y_B \\\ 0 \end{bmatrix}$$


#### 4. Floor Extraction

**Challenge:** RGB-D captures entire scene (walls, ceiling, furniture). Need only floor.

**Method: Statistical Z-Filtering**
**Rationale:**
- **10th percentile:** Robust floor estimate (ignores outliers, furniture)
- **±10cm tolerance:** Accounts for:
  - Carpet/tile unevenness
  - Depth measurement noise (~1-2cm Kinect error)
  - Slight floor slopes

#### 5. Texture Map Construction (`build_texture_map`)

**(a) Timestamp Synchronization**
- Match each RGB-D timestamp to nearest encoder timestamp
- Find corresponding robot pose in trajectory
- Handles asynchronous sensor sampling (~10Hz Kinect, variable encoder rate)

**(b) Point Cloud Processing**
For each RGB-D frame:
1. Load RGB + disparity images
2. Convert disparity → depth, align RGB
3. Reconstruct 3D colored points (camera frame)
4. Transform to world frame via robot pose
5. Filter floor points (z-threshold)

**(c) Grid Projection**


**(d) Color Averaging**
Multiple observations per cell , average for consistent appearance:

### Testing
```bash
cd code
python -m texture_mapping 20
```
**NOTE**: Replace 20 with 21 when running with dataset 21

## Pose Graph Optimization with Loop Closure

### Overview
Refines the ICP trajectory using factor graph optimization with GTSAM library. Detects and enforces loop closures to eliminate accumulated drift and improve global consistency.

### Implementation Details

#### 1. Factor Graph Construction (`build_pose_graph`)

**Graph Structure:**
- **Nodes:** Robot poses x₀, x₁, ..., x_T (T ≈ 4962 poses)
- **Factors (constraints):** 
  - 1 prior factor (anchors first pose)
  - T-1 odometry factors (sequential pose constraints)
  - N loop closure factors (added later)

**Factor Types:**

**(a) Prior Factor:** 
prior_noise = [0.01, 0.01, 0.01]

**(b) Odometry Factors (Sequential Constraints)**

odom_noise = [0.1, 0.1, 0.05]

**Frame Conversion (World to Local):**
```python
# World frame delta
dx_world = x_{t+1} - x_t
dy_world = y_{t+1} - y_t
dtheta = theta_{t+1} - theta_t
dx_local = cos(theta_t) × dx_world + sin(theta_t) * dy_world
dy_local = -sin(theta_t) × dx_world + cos(theta_t) * dy_world
```

**Initial Estimate:**
- All nodes initialized with ICP trajectory values
- Provides warm start for optimization (converges faster)

#### 2. ICP Fitness Score (`compute_icp_fitness_score`)

**Purpose:** Quality metric for loop closure candidates

**Algorithm:**
1. Find correspondences using KDTree
2. Transform source points: p' = R*p + t
3. Compute distances to matched target points
4. Return MSE: fitness = mean(||p'_i - q_i||^2)

#### 3. Loop Closure Detection

Two complementary methods for finding when the robot revisits locations:


##### **Method (a): Fixed-Interval Loop Closure**

**Strategy:** Add constraints between poses separated by fixed temporal interval.

**Process:**
1. **Sample poses:** Check every `interval` poses (interval = 10)
2. **Get scans:** Load LiDAR scans at times t and t+interval
3. **Initialize ICP:** Use trajectory difference as initial guess
4. **Run ICP:** Refine relative transformation
5. **Quality check:** Compute fitness score
6. **Add constraint:** If fitness < 0.1, add to graph

**Noise Model:**
loop_noise = [0.2, 0.2, 0.1] (less certainty of odometry estimates)

##### **Method (b): Proximity-Based Loop Closure**

**Strategy:** Find poses that are spatially close but temporally distant.


**Process:**
1. **Spatial search:** Find pose pairs within 2m distance
2. **Temporal filter:** Require >=50 poses separation (avoid consecutive poses)
3. **ICP verification:** Run scan matching between candidate pairs
4. **Fitness check:** Only add if fitness < 0.1
5. **Add constraint:** Create BetweenFactor linking distant poses

**Noise Model:**
loop_noise = [0.15, 0.15, 0.08] (more certain than fixed interval but still uncertain)

#### 4. Pose Graph Optimization (`optimize_pose_graph`)

**Optimization Problem:**

Minimize total error across all factors:

$$\mathbf{x}^* = \arg\min_{\mathbf{x}} \sum_{i \in \text{factors}} || f_i(\mathbf{x}) ||_{\Sigma_i}^2$$

Where:
- **x** = all robot poses [x₀, x₁, ..., x_T]
- **f_i(x)** = residual for factor i (difference between measured and expected)
- **Σ_i** = noise covariance for factor i (weights the factor)

**Factor Residuals:**

**(a) Prior factor:**

$r_{prior} = x_0 - x_{anchor}$


**(b) Odometry factor:**

$r_{odom} = (x_{t+1} ⊖ x_t) - \Delta \text{pose measured}$
Where ⊖ is the pose difference operator in SE(2).

**(c) Loop closure factor:**

$r_{loop} = (x_j ⊖ x_i) - \Delta \text{pose ICP} $

Where i and j are temporally distant but spatially close.

**Solver: Levenberg-Marquardt**

#### 5. Trajectory Extraction (`extract_trajectory`)

### Mathematical Foundation

#### Factor Graph Formulation

**Definition:** A factor graph is a bipartite graph with:
- **Variable nodes:** Robot poses x_t in SE(2)
- **Factor nodes:** Constraints/measurements 

**Joint probability (MAP estimation):**

$$P(\mathbf{x} | \mathbf{z}) \propto \prod_i \phi_i(\mathbf{x}_i) * P(\mathbf{x}_0)$$

Where:
- **$\phi_i$:** Factor (likelihood of measurement given poses)
- **$P(x_0)$:** Prior on first pose

**Log-space (for numerical stability):**

$$\log P(\mathbf{x} | \mathbf{z}) = \sum_i \log \phi_i(\mathbf{x}_i) + \log P(\mathbf{x}_0) + \text{const}$$

**Gaussian factors:**

$$\log \phi_i(\mathbf{x}) = -\frac{1}{2} || f_i(\mathbf{x}) ||_{\Sigma_i}^2 + C $$

**Result:** Least-squares problem (what GTSAM solves)

### Testing 
```bash
cd code
python -m factor_graph 20 --method fixed
```

**NOTE** : replace 20 with 21 for dataset 21 and set method to `proximity` for proximity loop closure

## SLAM Results Visualization Over Time

### Overview
Generates comprehensive visualizations showing how trajectory estimates and map quality evolve throughout the robot's exploration. Compares ICP-only results against GTSAM-optimized results at multiple temporal checkpoints.

### Purpose

Demonstrates the **progressive improvement** from pose graph optimization by:
1. Showing trajectory drift accumulation over time
2. Visualizing how maps fill in as robot explores
3. Comparing ICP vs GTSAM at equivalent checkpoints
4. Quantifying drift correction at different stages


### Implementation Details

#### 1. Trajectory Evolution Visualization (`visualize_trajectory_evolution`)

**Purpose:** Show how drift accumulates and gets corrected over time.

**Process:**
1. **Define checkpoints:** 25%, 50%, 75%, 100% of trajectory
2. **Plot partial trajectories:** ICP (blue) vs GTSAM (red) up to each checkpoint
3. **Compute drift:** Euclidean distance between ICP and GTSAM endpoints
4. **Visualize progression:** 2×2 subplot showing temporal evolution


**Mathematical Formulation:**
$$Drift(t) = ||pose_{ICP}(t) - pose_{GTSAM}(t)||_2
         = \sqrt{(x_{ICP} - x_{GTSAM})^2 + (y_{ICP} - y_{GTSAM})^2}$$

**Output:** `trajectory_evolution_{dataset}.png` (4-panel figure)

#### 2. Map Building Over Time (`build_maps_over_time`)

**Purpose:** Construct occupancy and texture maps at intermediate stages.

#### 3. Occupancy Map Evolution (`visualize_occupancy_over_time`)

**4-Panel Layout:**
```
┌─────────────┬─────────────┐
│ t=25%       │ t=50%       │
│ Partial map │ More filled │
├─────────────┼─────────────┤
│ t=75%       │ t=100%      │
│ Nearly done │ Complete    │
└─────────────┴─────────────┘
```

**Generates two versions:**
1. **ICP-only evolution:** Shows gradual map filling with drift artifacts
2. **GTSAM-optimized evolution:** Shows clean map growth with consistent geometry

#### 4. Texture Map Evolution (`visualize_texture_over_time`)

**Same structure as occupancy evolution, but for RGB floor texture:**


#### 5. Side-by-Side Comparison (`visualize_map_comparison_over_time`)

**Purpose:** Direct visual comparison at each checkpoint.

**Layout (Occupancy):**
```
         ICP Only    │    GTSAM Optimized
    ─────────────────┼─────────────────
t=25% │   Map A₁     │      Map B₁
t=50% │   Map A₂     │      Map B₂  
t=75% │   Map A₃     │      Map B₃
t=100%│   Map A₄     │      Map B₄
```

**Same layout for texture maps.**

#### 6. Final High-Quality Maps

After showing evolution, generates **complete final maps** using:
- All LiDAR scans (occupancy)
- All RGB-D images (texture)
- Full trajectories (ICP vs GTSAM)

### Mathematical Foundation

#### Temporal Drift Accumulation

**ICP trajectory at time t:**

$$x_{ICP}(t) = x_{ICP}(0) + \sum_{i=0}^{t-1} (x_{ICP}(i+1) - x_{ICP}(i-1)$$


**Error accumulation:**
$$e_{ICP}(t) = \sum_{i=0}^{t-1} e_i$$


where $e_i$ is per-step ICP error.

**GTSAM trajectory at time t:**

$$x_{GTSAM}(t) = \argmin_{i \in \text{all factors}} \sum[||f_{odom}|| + ||f_{loop}||]$$

where f denotes the factor graph error
### Testing
```bash
cd code
python -m optimized_mapping 20 --method fixed
```

**NOTE** : replace 20 with 21 for dataset 21 and set method to `proximity` for proximity loop closure

**IMPORTANT NOTE**: The bash commands for the other files are simply for testing the functions. To generate the deliverables for this project, only run the bash code in this section (optimized_mapping). Please note that on some computers, this process may take a couple of hours (~5 hours per dataset). This is due to the large amount of data that is being analyzed by these algorithms and not indicative of any freezing or breakage of the program. Please be patient when generating the optimized trajectory and maps over time.
