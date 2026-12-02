# Comprehensive Technical Dissertation Report
## AI-Based Reservoir Characterization of Carbonate Rocks
### Integrating Petrophysics, Core Data, Multi-Attribute Seismic Analysis, Post-Stack Acoustic Impedance Inversion, and Explainable Machine Learning (SHAP)

---

## Table of Contents
1. [Executive Summary & End-to-End Architecture](#1-executive-summary--end-to-end-architecture)
2. [Inventory of Currently Available Data](#2-inventory-of-currently-available-data)
3. [How the Synthetic 3D Carbonate Platform Dataset Was Generated](#3-how-the-synthetic-3d-carbonate-platform-dataset-was-generated)
4. [Detailed Step-by-Step Processes & Geophysical Algorithms](#4-detailed-step-by-step-processes--geophysical-algorithms)
5. [Machine Learning Algorithms Used & How They Work](#5-machine-learning-algorithms-used--how-they-work)
6. [Complete List of Characterized Reservoir Properties & Verified Results](#6-complete-list-of-characterized-reservoir-properties--verified-results)
7. [How Core Data Strengthens Real-Field Carbonate Characterization](#7-how-core-data-strengthens-real-field-carbonate-characterization)
8. [Step-by-Step Guide to Proceeding with Real Proprietary Field Data (e.g., Mukta Field)](#8-step-by-step-guide-to-proceeding-with-real-proprietary-field-data-eg-mukta-field)

---

## 1. Executive Summary & End-to-End Architecture

Carbonate reservoirs (limestones and dolomites) host over 50% of the world's conventional hydrocarbon reserves yet remain notoriously difficult to characterize compared to siliciclastic (sandstone) reservoirs. Unlike sandstones—where porosity and permeability are primarily governed by depositional grain size and sorting—carbonates undergo intense post-depositional **diagenesis** (dissolution, karstification, vug formation, dolomitization, cementation, and fracturing). Consequently:
- Two carbonate intervals with identical total porosity ($\phi_t = 18\%$) can exhibit permeabilities differing by **3 to 4 orders of magnitude** depending on whether the pores are isolated molds/vugs versus connected intercrystalline/touching-vug networks.
- Acoustic velocity ($V_p$) and Acoustic Impedance ($AI$) respond differently to stiff spherical vugs versus compliant interparticle cracks.
- Standard single-attribute seismic regressions fail to capture this non-linear, multi-scale heterogeneity.

To solve this challenge, this codebase implements a **7-stage, physics-constrained, multi-scale Quantitative Interpretation (QI) and Machine Learning pipeline** bridging high-resolution 1D borehole data (wireline logs `.LAS` and core plug measurements at $0.5\text{ m}$ vertical resolution) with wide-coverage 3D post-stack seismic data (`.sgy` at $2\text{ ms}$ vertical sampling and $25\text{ m} \times 25\text{ m}$ lateral bin spacing).

```mermaid
flowchart TD
    A["Stage 1: Data Acquisition & QC\n(.LAS Wells, Core Plugs, 3D .SGY, Horizons)"] --> B["Stage 2: Carbonate Petrophysics\n(Vsh, Phi_t, Phi_e, SPI, Variable-m Sw, AI, RC, GMM Facies)"]
    B --> C["Stage 3: Well-to-Seismic Tie\n(T-D Integration, Log Upscaling, Statistical & Wiener Wavelets)"]
    A --> D["Stage 4: 3D Seismic Attribute Extraction\n(13 Complex Trace, Spectral, GLCM Chaos & Continuity Cubes)"]
    C --> E["Stage 5: Model-Based AI Inversion\n(Horizon-Guided 0-10 Hz LFM + Tikhonov Cholesky Solver)"]
    A --> E
    B --> F["Stage 6A: Well-Domain ML (LOWO CV)\n(RF, XGBoost, LightGBM -> Facies, Perm, Porosity)"]
    C --> G["Stage 6B: Seismic-to-Reservoir 3D ML (LOWO CV)\n(Step-Wise Selection + Ensemble 3D Phi_e, Perm, Shoal Prob)"]
    D --> G
    E --> G
    F --> H["Stage 7: SHAP Explainability & Publication Figures\n(Physical Verification + 8 300-DPI Figures + 3D .npz Cubes)"]
    G --> H
```

---

## 2. Inventory of Currently Available Data

All raw inputs, processed volumes, metrics, scripts, and figures are organized cleanly inside `/home/pradeeppant633/reservoirchar/`:

### 2.1 Raw Input Data (`data/raw/`)
| Directory / File | Format | Exact Dimensions / Quantity | Contents |
| :--- | :--- | :--- | :--- |
| `data/raw/wells/WELL-01.las` to `WELL-06.las` | LAS 2.0 | **6 wells**, $0.5\text{ m}$ depth step, **$12,689$ total depth rows** ($1,400\text{–}2,473\text{ m}$ MD) | 10 curves per well: `DEPT`, `GR`, `RHOB`, `NPHI`, `DT`, `RT`, `CORE_POR`, `CORE_PERM`, `FACIES`, `TWT` |
| `data/raw/wells/well_headers.csv` | CSV | 6 rows $\times$ 14 columns | Surface coordinates (`X`, `Y`, `KB`), seismic ties (`INLINE`, `XLINE`), checkshot anchors (`Z0_M`, `TWT0_MS`), and horizon picks |
| `data/raw/wells/horizons.csv` | CSV | $800$ grid nodes ($20 \times 40$) $\times$ 9 columns | 3D interpreted Two-Way Travel Time (TWT ms) surfaces for `Top_Caprock`, `Top_Reservoir`, `Top_Shoal`, `Base_Shoal`, `Base_Reservoir` |
| `data/raw/seismic/carbonate_3d.sgy` | IEEE SEG-Y | **$20\text{ Inlines} \times 40\text{ Crosslines} \times 220\text{ Samples}$** ($800$ traces, **$176,000$ voxels**) | Post-stack 3D time-migrated seismic amplitude volume ($1,000\text{–}1,438\text{ ms}$ TWT, $dt = 2.0\text{ ms}$, $25\text{ m} \times 25\text{ m}$ bins) |

### 2.2 Processed Outputs & Verified Exports (`data/processed/` and `outputs/`)
- **`data/processed/evaluated_well_logs.csv`**: Full multi-well petrophysical & rock-physics dataset ($12,689\text{ rows} \times 27\text{ columns} = 342,603$ evaluated data values).
- **`data/processed/inverted_and_predicted_3d_volumes.npz`**: Compressed NumPy archive containing the 3D cubes (`lfm_ai`, `inverted_ai`, `predicted_phi_e`, `predicted_log10_perm`, `predicted_facies`, `predicted_shoal_prob`), each of shape `(20, 40, 220)`.
- **`outputs/metrics/`**: 9 quantitative validation tables (`.csv` and `pipeline_summary_report.json`) documenting well-tie scores, blind-well inversion scores, step-wise attribute selection, and Stage 1 / Stage 2 LOWO cross-validation benchmarks.
- **`outputs/figures/`**: 8 publication-ready 300 DPI figures (`01_petrophysical_composite_logs.png` through `08_shap_physical_interpretability.png`).
- **`Carbonate_Reservoir_Characterization_Dissertation.ipynb`**: Interactive, fully executed Jupyter Notebook containing code, metric tables, and all 8 embedded figures.

---

## 3. How the Synthetic 3D Carbonate Platform Dataset Was Generated

When remote fetching of the Costa Gomes benchmark encountered GitHub's unauthenticated API rate limit (`HTTP 403`)—and because public well repositories lack a paired 3D post-stack `.sgy` volume tied to every well—`src/synthetic_field.py` generated a physically self-consistent **3D Carbonate Platform Benchmark** modeled after Paleogene offshore carbonate platforms (such as India's **Mukta / Bassein** carbonate fields).

Every voxel $(i, j, k)$ in the $20 \times 40 \times 220$ 3D earth model was built strictly from forward rock-physics and geophysical equations:

### 3.1 3D Structural Horizons & Lateral Shoal Pinch-Out
On a normalized spatial grid $(x_{il}, x_{xl}) \in [-1, 1]^2$:
1. **Anticlinal Dome Geometry:** A gentle NW–SE trending carbonate dome was constructed using a Gaussian structural relief surface plus subtle stratigraphic undulation:
   $$\Delta t_{\text{struct}} = -36 \exp\left(-1.4 r^2\right) + 14 r^2 + 3.5 \sin(2.2 x_{il})\cos(1.8 x_{xl})$$
2. **Lateral Oolitic Shoal Thickness Pinch-Out:** A shoal-energy factor $S_f(i, j) \in [0.12, 1.0]$ peaks over the crest/windward platform margin and tapers toward the outer flanks, controlling both reservoir thickness ($24\text{ ms}$ on flanks to $66\text{ ms}$ on the crest) and local porosity development.
3. **Five Stratigraphic Layers:**
   - **Above `Top_Reservoir`:** *Facies 0 — Shale Caprock* ($GR \approx 82\text{ gAPI}$, $\phi_e \approx 1\text{–}5\%$, $\rho_{ma} = 2.60\text{ g/cc}$).
   - **`Top_Reservoir` to `Top_Shoal`:** *Facies 1 — Upper Tight Micritic Limestone* ($GR \approx 19\text{ gAPI}$, $\phi_e \approx 2\text{–}6\%$, $\rho_{ma} = 2.71\text{ g/cc}$).
   - **`Top_Shoal` to `Base_Shoal`:** *Facies 3 — Porous Oolitic / Vuggy Grainstone Shoal* ($GR \approx 13\text{–}17\text{ gAPI}$, $\phi_e \approx 12.5\text{–}28\%$, elevated secondary vuggy porosity $SPI \approx 0.02\text{–}0.09\text{ v/v}$; laterally pinching out into *Facies 2* where $\phi_e < 12.5\%$).
   - **`Base_Shoal` to `Base_Reservoir`:** *Facies 2 — Dolomitized Intercrystalline Packstone* ($GR \approx 24\text{ gAPI}$, $\phi_e \approx 6\text{–}14.5\%$, heavier dolomite matrix $\rho_{ma} = 2.84\text{ g/cc}$).
   - **Below `Base_Reservoir`:** *Facies 1 — Basal Dense Micritic Limestone* ($\phi_e \approx 1\text{–}5\%$, tight barrier).

### 3.2 3D Spatially Correlated Geological Heterogeneity
To avoid unrealistic layer-cake constants, a 3D Gaussian random field was filtered with an anisotropic 3D Gaussian kernel ($\sigma = (1.8, 2.5, 2.2)$) to introduce realistic lateral and vertical sedimentary heterogeneity across porosity, gamma ray, and secondary pore development.

### 3.3 Forward Rock-Physics Equations
At every 3D voxel, wireline and elastic logs were computed consistently:
- **Bulk Density ($\rho_b$):**
  $$\rho_b = (1 - \phi_t)\left[(1 - V_{sh})\rho_{ma} + V_{sh}\rho_{sh}\right] + \phi_t \rho_{fl}$$
- **Compressional Sonic Slowness ($\Delta t$) & Velocity ($V_p$) with Vuggy Stiffening:** Because spherical/moldic vugs stiffen the carbonate rock frame relative to interparticle pores, sonic waves travel primarily through the matrix + primary pore space ($\phi_{\text{sonic}} = \phi_t - SPI$):
  $$\Delta t = (1 - \phi_{\text{sonic}})\left[(1 - V_{sh})\Delta t_{ma} + V_{sh}\Delta t_{sh}\right] + \phi_{\text{sonic}}\Delta t_{fl}, \qquad V_p = \frac{304{,}800}{\Delta t}\text{ (m/s)}$$
- **Deep Resistivity ($R_t$) with Hydrocarbon Column & Variable Cementation ($m$):** Above an Oil-Water Contact ($\text{OWC} = 1178\text{ ms}$ TWT), hydrocarbon buoyancy lowers water saturation ($S_w \approx 0.16\text{–}0.35$). Cementation exponent increases with vuggy porosity ($m = 2.0 + 2.2 \cdot SPI$), generating true Archie resistivity:
  $$R_t = \frac{a \cdot R_w}{\phi_e^m \cdot S_w^n}$$
- **Lucia / Timur-Coates Permeability ($k$):**
  $$\log_{10}(k) = -2.2 + 17.5 \phi_e + 11.0\,SPI - 1.4 V_{sh} + 0.35 \cdot \mathbb{I}(\text{Facies} = 3)$$

### 3.4 3D Post-Stack Seismic Forward Modeling & Noise Injection
1. **3D Acoustic Impedance & Normal-Incidence Reflectivity:**
   $$AI_{i,j,k} = \rho_{b,i,j,k} \cdot V_{p,i,j,k}, \qquad RC_{i,j,k} = \frac{AI_{i,j,k+1} - AI_{i,j,k}}{AI_{i,j,k+1} + AI_{i,j,k}}$$
2. **Zero-Phase Ricker Wavelet Convolution ($f_0 = 35\text{ Hz}$, length $= 128\text{ ms}$):**
   $$w(t) = \left(1 - 2\pi^2 f_0^2 t^2\right)\exp\left(-\pi^2 f_0^2 t^2\right), \qquad s_{\text{clean}}(t) = (w * RC)(t)$$
3. **Band-Limited Seismic Noise ($\text{SNR} = 14\text{ dB}$):** White Gaussian noise was filtered through a 3rd-order Butterworth bandpass filter ($6\text{–}75\text{ Hz}$) and scaled to $\text{SNR} = 14\text{ dB}$ before writing to IEEE 4-byte float SEG-Y (`carbonate_3d.sgy`) via `segyio`.

### 3.5 Extraction of 6 Depth-Domain `.LAS` Wells
Six vertical wells (`WELL-01` to `WELL-06`) were drilled across the crest, central shoal, NE margin, SW dolomitized flank, outer pinch-out, and crestal appraisal locations. At each well trace:
- True depth $z(t)$ was integrated from $V_p(t)$ starting at $z_0 = 1400\text{ m}$ ($TWT_0 = 1000\text{ ms}$): $\Delta z = V_p(t) \cdot \frac{\Delta t_{\text{ms}}}{2000}$.
- All logs were resampled onto a standard **$0.5\text{ m}$ wireline depth grid** with realistic tool measurement noise and exported as LAS 2.0 files via `lasio`.

---

## 4. Detailed Step-by-Step Processes & Geophysical Algorithms

### Step 1: Multi-Well `.LAS` & 3D `.SGY` Ingestion (`src/data_loader.py`)
- **Mnemonic Standardization:** Uses the alias mapping in `config.yaml` (e.g., mapping `RHOZ`/`DEN`/`ZDEN` $\rightarrow$ `RHOB`, `DTC`/`DTCO` $\rightarrow$ `DT`, `ILD`/`LLD`/`AT90` $\rightarrow$ `RT`) so vendor-specific log names work automatically.
- **Sentinel Null Handling:** Converts LAS null values (`-999.25`, `-999.0`, `-9999.0`) to IEEE `np.nan` and sorts monotonically by measured depth (`DEPT`).
- **SEG-Y Geometry Parsing:** Uses `segyio` to read 3D inline/crossline geometry (`INLINE_3D`, `CROSSLINE_3D`, `CDP_X`, `CDP_Y`, sample interval `dt_ms`), with an automatic fallback for 2D lines or unstructured post-stack gathers.

---

### Step 2: Carbonate Petrophysics & Rock-Physics Evaluation (`src/petrophysics.py`)
For each well, the following deterministic equations are evaluated:

1. **Shale Volume ($V_{sh}$) via Larionov (Older/Mesozoic–Paleogene Rocks):**
   $$I_{GR} = \text{clip}\left(\frac{GR - GR_{\text{clean}}}{GR_{\text{shale}} - GR_{\text{clean}}},\,0,\,1\right), \qquad V_{sh} = 0.33\left(2^{2 I_{GR}} - 1\right)$$
2. **Lithology-Weighted Matrix Density ($\rho_{ma,\text{eff}}$):** Automatically blends Calcite ($2.71\text{ g/cc}$) and Dolomite ($2.87\text{ g/cc}$) matrix densities based on the apparent grain density from the density-neutron crossplot:
   $$\rho_{ma,\text{app}} = \frac{\rho_b - \phi_N \rho_{fl}}{\max(1 - \phi_N, 0.25)}, \qquad w_{\text{dolo}} = \text{clip}\left(\frac{\rho_{ma,\text{app}} - 2.71}{2.87 - 2.71},\,0,\,1\right)(1 - V_{sh})$$
3. **Density, Total, Effective & Sonic Porosities:**
   $$\phi_D = \frac{\rho_{ma,\text{eff}} - \rho_b}{\rho_{ma,\text{eff}} - \rho_{fl}}, \qquad \phi_t = \sqrt{\frac{\phi_D^2 + \phi_N^2}{2}}, \qquad \phi_e = \phi_t(1 - 0.85\,V_{sh})$$
   $$\phi_{\text{sonic}} = \frac{\Delta t - \Delta t_{ma,\text{eff}}}{\Delta t_{fl} - \Delta t_{ma,\text{eff}}}(1 - 0.65\,V_{sh})$$
   All porosities are strictly constrained to physical bounds $[0,\,0.45]$.
4. **Secondary Porosity Index ($SPI$) for Vuggy/Moldic Carbonates:**
   $$SPI = \max\left(0,\,\phi_e - \phi_{\text{sonic}}\right)$$
   Because density-neutron logs sense **total pores** (primary + vugs/molds) whereas sonic logs primarily sense **interparticle primary pores**, $SPI$ isolates secondary dissolution porosity.
5. **Variable Cementation Exponent ($m$) & Archie Water Saturation ($S_w$):**
   $$m = \text{clip}\left(m_{\text{base}} + 2.2 \cdot SPI,\,1.75,\,2.65\right), \qquad S_w = \text{clip}\left(\left[\frac{a \cdot R_w}{\phi_e^m \cdot R_t}\right]^{1/n},\,0,\,1\right), \qquad BVW = \phi_e \cdot S_w$$
   In vuggy carbonates, isolated vugs increase electrical tortuosity ($m > 2.0$); failing to raise $m$ causes severe overestimation of hydrocarbon saturation.
6. **Rock-Physics Elastic Logs:** $V_p = 304{,}800 / \Delta t$, $AI = V_p \cdot \rho_b$, and $RC_i = (AI_{i+1} - AI_i)/(AI_{i+1} + AI_i)$.
7. **Baseline Unsupervised Electrofacies:** Fits a 4-component **Gaussian Mixture Model (GMM)** on standardized `[VSH, PHI_E, RHOB, AI, SPI]` and deterministically maps cluster centroids to physical carbonate facies (`0: Shale`, `1: Tight Limestone`, `2: Dolomite Packstone`, `3: Porous Shoal`).

---

### Step 3: Well-to-Seismic Tie & Wavelet Extraction (`src/well_tie.py`)
Seismic data live in **Two-Way Travel Time (TWT, ms)** at $2\text{ ms}$ sampling, whereas well logs live in **Depth (m)** at $0.5\text{ m}$ sampling. Feeding untied depth logs directly into seismic ML violates physics. This module bridges the two domains:

1. **Time-Depth Conversion:** Uses calibrated checkshot `TWT` curves (enforcing strict monotonicity) or integrates slowness $\Delta t(z)$ from anchor `(Z0_M, TWT0_MS)`.
2. **Anti-Aliased Upscaling to Seismic TWT:** Smooths high-frequency borehole fluctuations over a moving depth window before interpolating onto the $2\text{ ms}$ seismic TWT grid, and recomputes time-domain $AI(t)$ and $RC(t)$.
3. **Wavelet Extraction (Two Complementary Methods):**
   - **Statistical Wavelet (Zero-Phase Autocorrelation Method):** Averages the FFT amplitude spectrum $|S(f)|$ across all 800 seismic traces, smooths out random noise, takes the inverse real FFT with zero phase shift, and applies a Hanning taper.
   - **Deterministic Wavelet (Regularized Wiener Least-Squares):** Constructs the reflectivity convolution matrix $\mathbf{R}$ and solves the damped normal equations against the composite near-well seismic trace $\mathbf{s}$:
     $$\left(\mathbf{R}^T \mathbf{R} + \lambda \mathbf{I}\right)\mathbf{w} = \mathbf{R}^T \mathbf{s} + \lambda \mathbf{w}_{\text{prior}}$$
   - A correlation-weighted composite multi-well deterministic wavelet (`global_wavelet`) is then computed for 3D inversion.
4. **Synthetic Seismogram & Tie Diagnostics:** Convolves $s_{\text{syn}} = w * RC$, evaluates Pearson correlation $R$, Normalized Root Mean Square error ($\text{NRMS}$), and searches lag shifts within $[-16\text{ ms}, +16\text{ ms}]$ to verify zero phase/timing drift.

---

### Step 4: 3D Complex Trace, Spectral, GLCM Texture & Structural Attributes (`src/seismic_attributes.py`)
Extracts **13 physically complementary 3D seismic attribute volumes** `(20, 40, 220)`:

| Category | Attribute | Mathematical Formulation / Physical Meaning |
| :--- | :--- | :--- |
| **Raw** | `Seismic_Amplitude` | Original post-stack amplitude $x(t)$ |
| **Complex Trace** *(Hilbert Transform $z(t) = x(t) + j\mathcal{H}\{x(t)\}$)* | `Envelope` (Reflection Strength) | $E(t) = |z(t)|$ — acoustic impedance contrast intensity independent of phase |
| | `Instantaneous_Phase` | $\theta(t) = \arctan2(\text{Im}(z), \text{Re}(z))$ — bedding geometry & pinch-out continuity |
| | `Cosine_of_Phase` | $\cos(\theta(t))$ — smooth, wrap-free structural reflector tracker |
| | `Instantaneous_Frequency` | $f(t) = \frac{1}{2\pi}\frac{d\theta}{dt}$ (envelope-weighted) — highlights low-frequency shadows & thin-bed tuning |
| **Windowed & Spectral** | `RMS_Amplitude` | $\sqrt{\frac{1}{N}\sum x_i^2}$ over an $18\text{ ms}$ sliding window |
| | `Energy` | Windowed sum of squared amplitudes $\sum x_i^2$ |
| | `Sweetness` | $E(t) / \sqrt{\max(f(t), 5)}$ — highlights high-amplitude, low-frequency porous shoal anomalies |
| | `Spectral_Low_Envelope` | Hilbert envelope of $8\text{–}22\text{ Hz}$ Butterworth sub-band (thick porous shoals) |
| | `Spectral_High_Envelope` | Hilbert envelope of $32\text{–}68\text{ Hz}$ Butterworth sub-band (thin carbonate beds) |
| **Carbonate Texture & Structure** | `GLCM_Texture_Chaos` | Quantized 16-level Gray-Level Co-occurrence contrast $(q_{i} - q_{j})^2$ across 3D windows — detects vuggy/karstified internal chaos |
| | `Structural_Continuity` | 3D Semblance: energy of local trace average divided by average local trace energy |
| | `Apparent_Dip` | Lateral phase-gradient magnitude $|\cos\theta\,\nabla\sin\theta - \sin\theta\,\nabla\cos\theta|$ |

---

### Step 5: Horizon-Guided Low-Frequency Model & Model-Based AI Inversion (`src/seismic_inversion.py`)
Seismic data are **band-limited** (typically $8\text{–}70\text{ Hz}$): they lack the $0\text{–}10\text{ Hz}$ low-frequency background trend required to recover absolute Acoustic Impedance ($AI$) rather than mere relative reflections.

#### A. Horizon-Guided Stratigraphic Low-Frequency Model (LFM)
1. **Stratigraphic Coordinate Mapping:** Maps every trace time sample into a piecewise-linear relative stratigraphic coordinate $s(i, j, t) \in [0, 5]$ anchored to `Top_Reservoir` ($s=1$), `Top_Shoal` ($s=2$), `Base_Shoal` ($s=3$), and `Base_Reservoir` ($s=4$). This ensures interpolation follows geological folds and shoal pinch-outs rather than cutting horizontally across dipping strata.
2. **Low-Pass Filtering & IDW Interpolation:** Applies a 3rd-order zero-phase Butterworth low-pass filter ($0\text{–}10\text{ Hz}$) to training well $AI$ logs, interpolates laterally along constant-$s$ layers via Inverse Distance Weighting ($p = 2.0$), maps back to TWT, and filters again to produce the 3D prior cube $AI_{\text{LFM}}$.

#### B. Tikhonov Regularized Model-Based Post-Stack Inversion
Using the small-reflectivity logarithmic approximation ($r_i \approx \frac{1}{2}(\ln AI_{i+1} - \ln AI_i)$), let $\mathbf{L} = \ln(\mathbf{AI})$ and $\mathbf{G} = \frac{1}{2}\mathbf{W}\mathbf{D}$ (where $\mathbf{W}$ is the Toeplitz wavelet convolution matrix and $\mathbf{D}$ is the first-difference matrix). For every trace, the inversion minimizes the regularized quadratic objective:
$$J(\mathbf{L}) = \underbrace{\|\mathbf{G}\mathbf{L} - \mathbf{d}_{\text{obs}}\|_2^2}_{\text{Seismic Data Misfit}} + \underbrace{\alpha^2 \|\mathbf{L} - \mathbf{L}_{\text{LFM}}\|_2^2}_{\text{Prior LFM Constraint}} + \underbrace{\beta^2 \|\mathbf{D}_2 (\mathbf{L} - \mathbf{L}_{\text{LFM}})\|_2^2}_{\text{Vertical Smoothness Constraint}}$$
Setting $\nabla_{\mathbf{L}} J(\mathbf{L}) = 0$ yields a symmetric positive-definite linear system solved across all 800 traces simultaneously via a single **Cholesky factorization**:
$$\left(\mathbf{G}^T\mathbf{G} + \alpha^2 \mathbf{I} + \beta^2 \mathbf{D}_2^T\mathbf{D}_2\right)\mathbf{L} = \mathbf{G}^T\mathbf{d}_{\text{obs}} + \left(\alpha^2 \mathbf{I} + \beta^2 \mathbf{D}_2^T\mathbf{D}_2\right)\mathbf{L}_{\text{LFM}}$$
Finally, $AI_{\text{inv}} = \exp(\mathbf{L})$ (with gentle lateral smoothing $\sigma = 0.45$ on the seismic update $\Delta L = L - L_{\text{LFM}}$).

#### C. Strict Blind-Well Validation (Zero Leakage)
For every held-out well $k$, the entire LFM is rebuilt **strictly from the remaining $N-1$ wells** (`training_wells`), inverted at the blind well trace, and stored as `AI_INV_BLIND` for unbiased evaluation and downstream ML training.

---

## 5. Machine Learning Algorithms Used & How They Work

Carbonate petrophysical relationships are highly non-linear, multi-modal (distinct lithofacies clusters), and feature strong feature interactions (e.g., low $AI$ means *shale* when $GR$ is high, but *porous shoal* when $GR$ is low). Tree-based ensemble algorithms excel at capturing these non-linear interactions without assuming Gaussian linearity.

### 5.1 Unsupervised Algorithm: Gaussian Mixture Model (GMM)
- **Where Used:** Baseline Electrofacies clustering (`src/petrophysics.py`) when core lithofacies labels are missing.
- **How It Works:** Models the multi-log feature space $\mathbf{x} \in \mathbb{R}^5$ (`[VSH, PHI_E, RHOB, AI, SPI]`) as a weighted sum of $K=4$ multivariate Gaussian distributions with full covariance matrices:
  $$p(\mathbf{x}) = \sum_{k=1}^{4} \pi_k\,\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$$
  Parameters $(\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ are learned via **Expectation-Maximization (EM)**. Unlike K-Means (which forces spherical clusters), GMM's full covariance matrices accurately model elongated petrophysical rock-physics trends (such as the diagonal $AI$–$\phi_e$ trend of carbonates).

### 5.2 Supervised Ensemble 1: Random Forest (RF)
- **Where Used:** Stage 1 (Well-Domain Classification & Regression) and Stage 2 (3D Spatial Reservoir Prediction & SHAP Explainability).
- **How It Works (Bootstrap Aggregating / Bagging):**
  1. Draws $B$ bootstrap resamples from the training wells (`n_estimators = 60`, `max_depth = 9`, `min_samples_leaf = 3`).
  2. Grows each decision tree independently; at each node split, considers only a random subset of features to decorrelate trees.
  3. Splits minimize **Gini Impurity** (for electrofacies classification) or **Mean Squared Error** (for $\phi_e$ and $\log_{10} k$ regression).
  4. Aggregates predictions via majority probability voting (classification) or arithmetic averaging (regression): $\hat{y}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$.
- **Why It Works Well for Carbonates:** Extremely resilient to borehole noise/outliers and strongly resistant to overfitting when generalizing to blind wells.

### 5.3 Supervised Ensemble 2: XGBoost (Extreme Gradient Boosting)
- **Where Used:** Stage 1 & Stage 2 Classification and Regression.
- **How It Works (Second-Order Additive Gradient Boosting):**
  1. Builds trees **sequentially**: each new tree $f_t(\mathbf{x})$ corrects the residual errors of the previous ensemble $\hat{y}_i^{(t-1)}$.
  2. Minimizes a regularized objective using a second-order Taylor expansion of the loss function $l(y_i, \hat{y}_i)$ via first-order gradients $g_i = \partial_{\hat{y}} l$ and second-order Hessians $h_i = \partial_{\hat{y}}^2 l$:
     $$\mathcal{L}^{(t)} \approx \sum_{i=1}^{n}\left[g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i)\right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
  3. Optimal leaf weights are solved analytically as $w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$, with histogram binning (`tree_method="hist"`), column subsampling (`colsample_bytree=0.85`), and row subsampling (`subsample=0.85`) preventing overfitting.

### 5.4 Supervised Ensemble 3: LightGBM (Light Gradient Boosting Machine)
- **Where Used:** Stage 1 & Stage 2 Classification and Regression (achieved the highest Stage 2 seismic porosity $R^2 = 0.9580$, permeability $R^2 = 0.9829$, and facies Macro-F1 $= 0.9909$).
- **How It Works (Leaf-Wise Histogram Boosting):**
  1. Discretizes continuous log and seismic attribute features into fast integer histograms.
  2. Unlike depth-wise tree builders, LightGBM grows trees **leaf-wise (best-first)**, always splitting the single leaf (`num_leaves = 23`, `max_depth = 5`) that yields the maximum reduction in loss.
  3. This allows LightGBM to isolate sharp carbonate stratigraphic boundaries (such as the transition from tight micritic limestone into a porous shoal) with very high accuracy and speed.

### 5.5 Step-Wise Forward Multi-Attribute Feature Selection
Inspired by the classic Hampson-Russell multi-attribute workflow (`src/ml_characterization.py`):
1. Anchors Step 1 on **`Inverted_AI`** (the primary physical link between seismic amplitude and rock porosity).
2. At each subsequent step, greedily tests every remaining seismic attribute by running a full **Leave-One-Well-Out (LOWO)** validation loop and permanently adds the attribute that yields the greatest drop in out-of-fold RMSE.
3. Automatically selected the optimal **6-attribute physical feature set**:
   `['Inverted_AI', 'Strat_Rel_Depth', 'Spectral_Low_Envelope', 'GLCM_Texture_Chaos', 'Cosine_of_Phase', 'Sweetness']`

### 5.6 Strict Leave-One-Well-Out (LOWO) Cross-Validation & Anti-Leakage Protocol
**Why standard random train/test splits are invalid in Geophysics:** Adjacent $0.5\text{ m}$ depth samples inside the same well are heavily autocorrelated. A random 80/20 split puts depth $1650.0\text{ m}$ in training and $1650.5\text{ m}$ in testing, yielding artificially inflated $R^2 \approx 0.999$ that collapses completely on a new drilled well.

Our pipeline enforces **zero-leakage LOWO cross-validation** across all 6 wells:
- In Fold $k$, **100% of samples from `WELL-k` are withheld** as the blind test set.
- `SimpleImputer`, `StandardScaler`, the Low-Frequency Inversion Model (`LFM`), and all ML models are fit **exclusively on the remaining 5 training wells**.
- Verified programmatically by `test_e_lowo_zero_well_overlap_and_figures` in `tests/test_pipeline.py`.

### 5.7 Explainable AI (XAI) via SHAP (`TreeExplainer`)
To ensure the ML models are learning genuine carbonate rock physics rather than spurious noise correlations, **SHAP (SHapley Additive exPlanations)** decomposes every prediction into exact additive feature attributions from cooperative game theory:
$$\hat{y}(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j(\mathbf{x})$$
- **Stage 1 SHAP Verification:** Confirmed that **Secondary Porosity Index (`SPI`)** and **Effective Porosity (`PHI_E`)** are the #1 and #2 positive physical drivers of carbonate permeability ($\log_{10} k$), while high `VSH`/`GR` suppresses permeability.
- **Stage 2 SHAP Verification:** Confirmed that **low `Inverted_AI`** (blue points yielding positive SHAP values) and **stratigraphic shoal position (`Strat_Rel_Depth`)** are the primary physical drivers of predicted 3D effective porosity, augmented by `GLCM_Texture_Chaos`, `Spectral_Low_Envelope`, and `Sweetness`.

---

## 6. Complete List of Characterized Reservoir Properties & Verified Results

### 6.1 Characterized Properties Across Scales
| Domain | Characterized Property | Symbol / Column | Units | Physical Range / Classes |
| :--- | :--- | :--- | :--- | :--- |
| **1D Well / Core Domain** | Shale Volume | $V_{sh}$ (`VSH`) | $\text{v/v}$ | $0.0\text{ – }1.0$ |
| | Density, Total & Effective Porosity | $\phi_D, \phi_t, \phi_e$ (`PHI_E`) | $\text{v/v}$ | $0.0\text{ – }0.45$ |
| | Sonic Porosity & Secondary Porosity Index | $\phi_s, SPI$ (`SPI`) | $\text{v/v}$ | $0.0\text{ – }0.25$ (vug/mold quantifier) |
| | Variable Cementation Exponent | $m$ (`ARCHIE_M`) | unitless | $1.75\text{ – }2.65$ |
| | Archie Water Saturation & Bulk Volume Water | $S_w, BVW$ (`SW`, `BVW`) | $\text{v/v}$ | $0.0\text{ – }1.0$ |
| | Compressional Velocity, Acoustic Impedance & Reflectivity | $V_p, AI, RC$ | $\text{m/s}$, $\text{g/cc}\cdot\text{m/s}$ | $AI \approx 7{,}000\text{ – }16{,}500$ |
| | Core/ML Permeability | $k, \log_{10} k$ (`PERM`) | $\text{mD}$ | $0.005\text{ – }2{,}500\text{ mD}$ |
| | Carbonate Electrofacies | `ELECTROFACIES` | Class `0..3` | Shale, Tight LS, Dolomite, Porous Shoal |
| **3D Seismic Spatial Domain** *(176,000 Voxels)* | Low-Frequency & Inverted Acoustic Impedance | `lfm_ai`, `inverted_ai` | $\text{g/cc}\cdot\text{m/s}$ | Full 3D elastic cube |
| | 13 Multi-Attribute Seismic Volumes | `Envelope`, `Sweetness`, `GLCM`, etc. | Various | Full 3D seismic attributes |
| | 3D Spatial Effective Porosity Cube | `predicted_phi_e` | $\text{v/v}$ | Full 3D porosity distribution |
| | 3D Spatial Permeability Cube | `predicted_log10_perm`, `perm_md` | $\text{mD}$ | Full 3D flow-capacity cube |
| | 3D Carbonate Facies & Shoal Probability Cubes | `predicted_facies`, `shoal_prob` | Class / $0\text{–}1$ | Delineates sweet-spot shoal fairways |

---

### 6.2 Verified Quantitative Results Summary

#### A. Well-to-Seismic Tie & Blind-Well Acoustic Impedance Inversion (LOWO)
| Well ID | Location (IL, XL) | Deterministic Tie $R$ | Statistical Tie $R$ | Tie NRMS | Blind LFM $R$ | Blind Inverted AI $R$ | Blind Inverted AI $R^2$ | Blind AI RMSE ($\text{g/cc}\cdot\text{m/s}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WELL-01** | (10, 20) | 0.9975 | 0.9923 | 0.0741 | 0.9063 | **0.9861** | **0.9632** | 494.16 |
| **WELL-02** | (12, 16) | 0.9926 | 0.9844 | 0.1252 | 0.9180 | **0.9621** | **0.9250** | 746.28 |
| **WELL-03** | (8, 25) | 0.9945 | 0.9815 | 0.1068 | 0.9153 | **0.9825** | **0.9609** | 535.15 |
| **WELL-04** | (15, 12) | 0.9851 | 0.9706 | 0.1769 | 0.9036 | **0.9767** | **0.9528** | 610.14 |
| **WELL-05** | (6, 31) | 0.9842 | 0.9715 | 0.1817 | 0.9090 | **0.9778** | **0.9540** | 594.77 |
| **WELL-06** | (11, 22) | 0.9977 | 0.9901 | 0.0707 | 0.8709 | **0.9815** | **0.9620** | 523.21 |
| **Mean** | — | **0.9919** | **0.9817** | **0.1226** | **0.9039** | **0.9778** | **0.9530** | **583.95** |

*Global 3D Post-Stack Inversion Seismic Residual Energy Reduction: **98.68%**.*

#### B. Stage 1 (Well-Log Domain) & Stage 2 (Seismic-to-Reservoir Domain) ML LOWO Benchmarks
| Model | Stage 1 Facies Macro-F1 | Stage 1 Facies Bal. Acc. | Stage 1 $\log_{10} k$ $R^2$ (RMSE) | Stage 1 $\phi_e$ $R^2$ (RMSE) | Stage 2 Seismic $\phi_e$ $R^2$ (RMSE) | Stage 2 Seismic $\log_{10} k$ $R^2$ (RMSE) | Stage 2 Seismic Facies Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9874** | **0.9868** | 0.9959 (0.0889) | 0.9962 (0.0036) | 0.9480 (0.0138) | 0.9788 (0.2144) | 0.9895 |
| **XGBoost** | 0.9845 | 0.9831 | 0.9958 (0.0901) | **0.9968** (0.0033) | 0.9551 (0.0128) | 0.9816 (0.1995) | 0.9879 |
| **LightGBM** | 0.9825 | 0.9800 | **0.9964** (0.0834) | 0.9967 (0.0033) | **0.9580** (0.0124) | **0.9829** (0.1923) | **0.9909** |

#### C. Step-Wise Multi-Attribute Selection Progression (LOWO Porosity Error)
| Step | Added Seismic Attribute | LOWO CV RMSE ($\phi_e$) | LOWO CV $R^2$ | Physical Contribution |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `Inverted_AI` | 0.02412 | 0.8401 | Primary elastic link to carbonate porosity |
| 2 | `Strat_Rel_Depth` | 0.01405 | 0.9457 | Separates low-AI shale caprock from low-AI porous shoal |
| 3 | `Spectral_Low_Envelope` | 0.01396 | 0.9465 | Captures thick shoal tuning & low-frequency attenuation |
| 4 | `GLCM_Texture_Chaos` | 0.01371 | 0.9484 | Captures internal vuggy/karst heterogeneity |
| 5 | `Cosine_of_Phase` | 0.01364 | 0.9488 | Captures sharp top/base shoal reflection polarity |
| 6 | `Sweetness` | **0.01363** | **0.9489** | Enhances high-porosity hydrocarbon-bearing shoal contrast |

---

## 7. How Core Data Strengthens Real-Field Carbonate Characterization

In real carbonate reservoirs (like the **Mukta Field**), wireline logs and seismic waves are **indirect physical measurements** affected by borehole washouts, mud-filtrate invasion, mixed mineralogy, and complex pore geometry. **Core data represent the only direct physical ground truth** of the reservoir rock. Here is exactly how each type of core data elevates every stage of your dissertation:

### 7.1 Routine Core Analysis (RCA: Core Plugs every $0.3\text{ m}$ / $1\text{ ft}$)
1. **True Grain Density ($\rho_g$) Calibration:** Directly measures exact calcite ($\approx 2.71\text{ g/cc}$) vs. dolomite ($\approx 2.87\text{ g/cc}$) vs. anhydrite ($2.98\text{ g/cc}$) percentages, calibrating `rho_ma_calcite` and `rho_ma_dolomite` in `config.yaml` so Density Porosity ($\phi_D$) is unbiased.
2. **Helium Overburden Porosity (`CORE_POR`):** Used to verify and calibrate wireline Effective Porosity ($\phi_e$) and correct for clay-bound water or hydrocarbon light-density effects.
3. **Klinkenberg-Corrected Air/Liquid Permeability (`CORE_PERM`):** Wireline logs *cannot directly measure permeability*. Core permeability plugs provide the **ground-truth regression labels** (`LOG10_PERM`) needed to train Random Forest, XGBoost, and LightGBM in Stage 1 so you can predict continuous permeability across **uncored wells** and then extrapolate into 3D via Stage 2.

### 7.2 Special Core Analysis (SCAL)
1. **True Archie Exponents ($a, m, n$):** Laboratory Formation Factor ($F = R_0 / R_w = a/\phi^m$) measurements on vuggy vs. intercrystalline core plugs calibrate the variable cementation relationship $m = m_{\text{base}} + c_{\text{vug}} \cdot SPI$ directly for your field instead of relying on textbook defaults ($m = 2.0$).
2. **Capillary Pressure ($P_c$ / MICP) & $S_{wirr}$:** Quantifies pore-throat size distribution (Winland $R_{35}$), defining true Flow Units (Hydraulic Flow Units / FZI) and validating irreducible water saturation against your Archie $S_w$ log.
3. **Ultrasonic Core Velocity Measurements ($V_p, V_s$ under confining pressure):** Calibrates the rock-physics velocity-porosity transform and confirms how vuggy secondary pores stiffen the acoustic frame before performing seismic inversion.

### 7.3 Core Description, Thin-Section Petrography & Dunham/Lucia Classification
1. **Supervised Electrofacies Ground Truth (`FACIES`):** Instead of relying solely on unsupervised GMM clustering, core descriptions (Mudstone, Wackestone, Packstone, Grainstone, Dolostone, Vuggy/Karst zones) provide **geologically meaningful discrete class labels** (`FACIES`) to train your Stage 1 and Stage 2 classifiers.
2. **Lucia Rock-Fabric Number (RFN):** Classifying core thin sections into Lucia Class 1 (grain-dominated), Class 2 (packstone/medium dolomite), and Class 3 (mud-dominated) explains scatter in the $\phi$–$k$ crossplot and validates why `SPI` emerges as a dominant SHAP driver.

### 7.4 Essential Pre-Processing Step: Core-to-Log Depth Shifting
Before loading real core data into the pipeline:
- **Match Core Spectral Gamma Ray (CGR) to Wireline GR:** Core barrels often slip or stretch relative to wireline cable depth by $0.5\text{ to }3.5\text{ m}$. Always depth-shift core tables to wireline depth before merging `CORE_POR`, `CORE_PERM`, and `FACIES` into the `.LAS` files.
- **Scale Alignment:** Note that a core plug samples $\sim 2.5\text{ cm}$ of rock while wireline tools average $\sim 0.6\text{ m}$; apply a gentle depth-averaging filter (or sample-matched training mask) when calibrating core plugs to logs.

---

## 8. Step-by-Step Guide to Proceeding with Real Proprietary Field Data (e.g., Mukta Field)

Because the entire pipeline is modular and driven by `config.yaml`, transitioning from the benchmark to your real **Mukta Field** dataset requires **zero core code changes**. Follow these exact steps:

### Phase 1: Data Preparation & Quality Control (QC)
1. **Clean & Place `.LAS` Files (`data/raw/wells/`):**
   - Remove the synthetic `WELL-01.las` .. `WELL-06.las` files and copy your real field `.LAS` files into `data/raw/wells/`.
   - Ensure depth units are consistent across all wells (convert feet to meters if mixed) and verify `NPHI` is in decimal `v/v` (divide by `100` if recorded in `%`).
   - Check caliper (`CALI`) logs for bad-hole washout intervals where `RHOB` drops artificially low; replace bad-hole spikes with `-999.25` (the pipeline will safely interpolate/impute them).
   - Merge depth-shifted core measurements (`CORE_POR`, `CORE_PERM`, `FACIES`) and checkshot `TWT` (if available) as curves in each `.LAS` file.
2. **Prepare `data/raw/wells/well_headers.csv`:**
   - Fill in exact `WELL`, `INLINE`, `XLINE`, `X`, `Y`, `KB`, `Z0_M`, and `TWT0_MS` for every well. Double-check that `(INLINE, XLINE)` coordinates fall strictly inside your SEG-Y survey grid.
3. **Place Your Post-Stack `.sgy` Volume (`data/raw/seismic/`):**
   - Copy your Post-Stack Time Migrated (PSTM) 3D (or 2D) `.sgy` file into `data/raw/seismic/`.
   - Confirm seismic **polarity** (SEG Normal vs. Reverse) and **phase** (zero-phase vs. minimum-phase). If your volume is reverse-polarity, negate the extracted wavelet or flip amplitudes consistently.
4. **Export Interpreted Horizons (`data/raw/wells/horizons.csv`):**
   - Export key carbonate reservoir top/base surfaces (e.g., `Top_Reservoir`, `Base_Reservoir`) from Petrel / Kingdom / OpendTect in `(INLINE, XLINE, TWT_ms)` CSV format to guide the stratigraphic Low-Frequency Model.

### Phase 2: Tune `config.yaml` for Your Field Geology
Open `config.yaml` and update:
- **`paths.segy_filename`**: Set to your real `.sgy` filename.
- **`mnemonics`**: Add any Mukta-specific vendor log curve aliases (e.g., `RILD`, `DT4P`, `PHIN`, `K_CORE`).
- **`petrophysics`**: Update formation water resistivity (`rw`, from Mukta water salinity & formation temperature), Archie parameters (`archie_a`, `archie_m_base`, `archie_n` from SCAL), and `gr_clean_percentile` / `gr_shale_percentile`.
- **`well_tie`**: Set `dt_ms` to match your SEG-Y sample rate (e.g., `2.0` or `4.0` ms), `ricker_freq_hz` to your seismic dominant frequency (typically $20\text{–}35\text{ Hz}$ in offshore carbonates), and `max_shift_ms` (e.g., `24.0` ms if checkshots need bulk shift refinement).
- **`seismic_inversion`**: Adjust `lfm_cutoff_hz` (typically $8\text{–}12\text{ Hz}$ matching the seismic low-cut roll-off) and regularization weights (`alpha_prior`, `beta_smooth`) to balance resolution vs. noise suppression.

### Phase 3: Run, Validate & Interpret for Your Dissertation
1. **Execute the Pipeline:**
   ```bash
   python main.py
   ```
   *(Or run interactively cell-by-cell in `Carbonate_Reservoir_Characterization_Dissertation.ipynb`.)*
2. **Audit Every Quality Gate Before Writing Thesis Conclusions:**
   - **Check `outputs/metrics/well_to_seismic_tie_metrics.csv`:** Target Pearson $R > 0.65\text{–}0.75$ per well. If a well has lower $R$, inspect `03_well_to_seismic_tie.png` for bulk time shifts, stretch/squeeze needs, or wavelet phase rotation.
   - **Check `outputs/metrics/blind_well_inversion_metrics.csv`:** Verify that `Inverted_Pearson_R` clearly outperforms the smooth `LFM_Pearson_R` on every blind well (proving the seismic data are adding genuine band-limited impedance resolution).
   - **Check `outputs/figures/05_model_based_ai_inversion.png` (Panel D):** The inversion residual ($d_{\text{obs}} - d_{\text{syn}}$) should look like weak, uncorrelated random noise with no coherent geological reflectors remaining.
   - **Check `outputs/figures/06_ml_lowo_cross_validation.png` & `08_shap_physical_interpretability.png`:** Compare RF, XGBoost, and LightGBM out-of-fold LOWO scores (expect realistic field-data $R^2 \approx 0.70\text{–}0.88$ for seismic-driven porosity and Macro-F1 $\approx 0.75\text{–}0.90$ for facies) and verify via SHAP that physical rock-physics trends hold.
   - **Export Figures & 3D Maps:** All 8 figures in `outputs/figures/` are rendered at **300 DPI** and ready for direct inclusion in your M.Sc. thesis chapters and defense presentation.
