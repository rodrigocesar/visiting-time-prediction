# Visiting Duration Prediction (VDP) — Simulation & Baseline Models

A complete Python system for simulating postal delivery data, constructing visit duration labels, engineering features, and training baseline models for visit duration prediction.

## 🎯 Overview

This system provides:

- **Realistic data simulation** for postal delivery operations (stops, scans, AMPs, housekeys)
- **Label construction** with clean single-AMP visits and allocated multi-AMP stop durations
- **Feature engineering** including Parking Difficulty Index (PDI) and AMP priors
- **Baseline models** (interpretable GLM and boosted quantile regression)
- **Comprehensive evaluation** at visit and tour levels with cold-start analysis

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd visiting-time-prediction

# Install dependencies
make setup
```

### Run End-to-End Pipeline

```bash
# Run complete pipeline (simulation → labeling → features → training → evaluation)
make pipeline
```

### Individual Steps

```bash
# Generate synthetic data
make simulate

# Construct visit labels
make label

# Build features
make features

# Train models
make train

# Evaluate performance
make evaluate
```

## 📁 Project Structure

```
vdp-sim/
├── src/vdp/
│   ├── config/          # Configuration schemas and defaults
│   ├── data/            # Data generation, labeling, PDI computation
│   ├── features/        # Feature engineering pipeline
│   ├── models/          # Model implementations (GLM, LightGBM)
│   ├── eval/            # Evaluation metrics and reporting
│   ├── cli/             # Command-line interface
│   └── utils/           # Utilities and helpers
├── data/                # Generated data (raw, interim, processed)
├── models/              # Trained model artifacts
├── reports/             # Evaluation reports and figures
├── notebooks/           # Jupyter notebooks for analysis
└── tests/               # Unit tests
```

## 🔧 Configuration

The system uses YAML configuration files with Pydantic validation:

```yaml
# Example configuration
simulation:
  seed: 20250831
  n_days: 28
  n_tours_per_day: 120
  n_housekeys: 8000
  # ... more parameters

labeling:
  methods: [clean, prop, em]
  # ... allocation parameters

features:
  include_features: [log1p_items, sqrt_weight, bulky, signature, pdi_decile]
  # ... feature engineering settings

train:
  model: glm
  quantiles: [0.5, 0.8]
  # ... training parameters
```

## 📊 Data Model

### Core Entities

- **AMP**: Client within a housekey (delivery point)
- **Housekey**: Building with one or more AMPs
- **Stop**: Vehicle stop location with one or more AMPs
- **Scan**: Individual item scan within a stop
- **Tour**: Complete delivery route for a driver

### Key Tables

- `stops.parquet`: Vehicle stop/start times and locations
- `scans.parquet`: Individual item scans with properties
- `visits_labels.parquet`: Visit duration labels (clean + allocated)
- `features.parquet`: Feature matrix for modeling

## 🏗️ Features

### Workload Features
- Item counts by type (parcels, letters, consignments, returns)
- Total weight and volume
- Item flags (bulky, signature required, ID check)

### Temporal Features
- Hour of day (cyclic encoding)
- Day of week
- Month

### Context Features
- **Parking Difficulty Index (PDI)**: Derived from approach/return time residuals
- **AMP Prior**: EWMA of historical visit durations per AMP

## 🤖 Models

### 1. Interpretable Baseline (GLM)
- Mixed-effects model with AMP random effects
- Log-normal distribution for visit durations
- Interpretable coefficients and confidence intervals

### 2. Boosted Quantile Regression (LightGBM)
- Quantile regression at P50 and P80
- Monotonicity constraints on workload features
- Time-blocked cross-validation

### 3. Cold-Start Cascade
- AMP-specific model → Housekey effect → Geohash×hour → Global fallback
- Handles unseen AMPs gracefully

## 📈 Evaluation

### Visit-Level Metrics
- **MAE**: Mean Absolute Error
- **RMSLE**: Root Mean Squared Log Error
- **Pinball Loss**: For quantile predictions
- **Coverage**: Percentage within prediction intervals

### Tour-Level Metrics
- **WAPE**: Weighted Absolute Percentage Error
- **Overrun Risk**: Percentage of tours exceeding P80 predictions

### Analysis Slices
- Clean vs. allocated labels
- Seen vs. unseen AMPs
- Low vs. high PDI areas

## 🛠️ Development

### Code Quality

```bash
# Format and lint code
make lint

# Run tests
make test
```

### Adding New Features

1. Update configuration schemas in `src/vdp/config/schema.py`
2. Implement feature logic in `src/vdp/features/build.py`
3. Add tests in `tests/test_features.py`
4. Update documentation

### Extending Models

1. Add model class in `src/vdp/models/`
2. Update CLI in `src/vdp/cli/app.py`
3. Add evaluation metrics in `src/vdp/eval/`
4. Create tests

## 📋 CLI Reference

```bash
# Simulate data
vdp simulate --config config.yaml --outdir data/raw --seed 12345

# Construct labels
vdp label --raw data/raw --outdir data/interim --methods clean,prop,em

# Build features
vdp features --interim data/interim --outdir data/processed

# Train specific model
vdp train --model glm --outdir models/

# Evaluate models
vdp evaluate --processed data/processed --models models --report reports/exp_001

# Run complete pipeline
vdp pipeline --config config.yaml --seed 12345
```

## 🔮 Future Extensions

- **Deep Learning**: Sequence models for visit patterns
- **External Data**: Weather, events, traffic conditions
- **Online Learning**: Real-time model updates
- **Production Integration**: Oracle/Athena data connectors

## 📄 License

[Add your license information here]

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📞 Support

For questions or issues, please open a GitHub issue or contact the development team.

## 🔧 Fix for uv sync Issue

The problem is that the `pyproject.toml` file is missing the proper build configuration for the `src/` layout. You need to add the following section to your `pyproject.toml`:

```toml
[tool.hatch.build.targets.wheel]
packages = ["src/vdp"]
```

### Complete Fix

Add this section right after the `[build-system]` section in your `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/vdp"]
```

### Alternative Solution

If you prefer to use a different approach, you can also create a `pyproject.toml` that uses `setuptools` instead of `hatchling`:

```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
```

### Why This Happens

The error occurs because:
1. Your package is named `vdp` and located in `src/vdp/`
2. But the project name is `visiting-time-prediction`
3. Hatchling can't automatically detect the package location
4. It needs explicit configuration to know where to find the package

### After the Fix

Once you add the build configuration, you should be able to run:

```bash
uv sync
```

And it should work correctly. The package will be properly installed in editable mode, and you'll be able to import `vdp` from anywhere in your environment.

### Verification

After fixing the configuration, you can verify it works by running:

```bash
uv sync
python -c "import vdp; print('✅ Package imported successfully')"
```

This should resolve the uv sync issue and allow you to use the VDP system with uv package manager! 🎯
