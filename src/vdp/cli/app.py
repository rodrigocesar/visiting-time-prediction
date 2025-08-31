"""CLI application for VDP system."""

import typer
import pandas as pd
from pathlib import Path
from typing import Optional
import yaml
from loguru import logger

from ..config.schema import (
    SimulationConfig, LabelingConfig, FeatureConfig, 
    TrainConfig, EvalConfig
)
from ..data.generator import DataGenerator
from ..data.labeling import LabelConstructor
from ..features.build import FeatureBuilder


app = typer.Typer(help="Visiting Duration Prediction System")


@app.command()
def simulate(
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    ),
    outdir: Path = typer.Option(
        "data/raw", 
        "--outdir", "-o", 
        help="Output directory for raw data"
    ),
    seed: Optional[int] = typer.Option(
        None, 
        "--seed", "-s", 
        help="Random seed (overrides config)"
    )
):
    """Simulate synthetic data for VDP system."""
    logger.info("Starting data simulation...")
    
    # Load configuration
    with open(config) as f:
        config_data = yaml.safe_load(f)
    
    if seed is not None:
        config_data['simulation']['seed'] = seed
    
    sim_config = SimulationConfig(**config_data['simulation'])
    
    # Create output directory
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Generate data
    generator = DataGenerator(sim_config)
    data = generator.generate_all()
    
    # Save data
    for name, df in data.items():
        output_path = outdir / f"{name}.parquet"
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved {name} to {output_path}")
    
    logger.info("Data simulation completed")


@app.command()
def label(
    raw: Path = typer.Option(
        "data/raw", 
        "--raw", "-r", 
        help="Directory containing raw data"
    ),
    outdir: Path = typer.Option(
        "data/interim", 
        "--outdir", "-o", 
        help="Output directory for labeled data"
    ),
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    ),
    methods: str = typer.Option(
        "clean,prop,em", 
        "--methods", "-m", 
        help="Labeling methods to apply (comma-separated)"
    )
):
    """Construct visit duration labels from scan data."""
    logger.info("Starting label construction...")
    
    # Load configuration
    with open(config) as f:
        config_data = yaml.safe_load(f)
    
    # Override methods if specified
    if methods != "clean,prop,em":
        config_data['labeling']['methods'] = methods.split(',')
    
    labeling_config = LabelingConfig(**config_data['labeling'])
    
    # Create output directory
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    stops = pd.read_parquet(raw / "stops.parquet")
    scans = pd.read_parquet(raw / "scans.parquet")
    
    # Construct labels
    constructor = LabelConstructor(labeling_config)
    visits = constructor.construct_labels(stops, scans)
    
    # Save labels
    output_path = outdir / "visits_labels.parquet"
    visits.to_parquet(output_path, index=False)
    logger.info(f"Saved visit labels to {output_path}")
    
    logger.info("Label construction completed")


@app.command()
def features(
    interim: Path = typer.Option(
        "data/interim", 
        "--interim", "-i", 
        help="Directory containing interim data"
    ),
    outdir: Path = typer.Option(
        "data/processed", 
        "--outdir", "-o", 
        help="Output directory for processed data"
    ),
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    )
):
    """Build features for VDP modeling."""
    logger.info("Starting feature engineering...")
    
    # Load configuration
    with open(config) as f:
        config_data = yaml.safe_load(f)
    
    feature_config = FeatureConfig(**config_data['features'])
    
    # Create output directory
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    stops = pd.read_parquet(interim / "stops.parquet")
    scans = pd.read_parquet(interim / "scans.parquet")
    visits = pd.read_parquet(interim / "visits_labels.parquet")
    mapping_amp = pd.read_parquet(interim / "mapping_amp.parquet")
    
    # Build features
    builder = FeatureBuilder(feature_config)
    features = builder.build_features(stops, scans, visits, mapping_amp)
    
    # Save features
    output_path = outdir / "features.parquet"
    features.to_parquet(output_path, index=False)
    logger.info(f"Saved features to {output_path}")
    
    # Save feature stats
    stats = builder.get_feature_stats()
    stats_path = outdir / "feature_stats.yaml"
    with open(stats_path, 'w') as f:
        yaml.dump(stats, f)
    logger.info(f"Saved feature stats to {stats_path}")
    
    logger.info("Feature engineering completed")


@app.command()
def train(
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    ),
    model: str = typer.Option(
        "glm", 
        "--model", "-m", 
        help="Model type: glm, lgbm_quantile"
    ),
    outdir: Path = typer.Option(
        "models", 
        "--outdir", "-o", 
        help="Output directory for trained models"
    )
):
    """Train VDP models."""
    logger.info(f"Starting model training for {model}...")
    
    # Load configuration
    with open(config) as f:
        config_data = yaml.safe_load(f)
    
    # Override model if specified
    if model != "glm":
        config_data['train']['model'] = model
    
    train_config = TrainConfig(**config_data['train'])
    
    # Create output directory
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load features
    features = pd.read_parquet("data/processed/features.parquet")
    
    # Train model (placeholder - will be implemented)
    logger.info("Model training not yet implemented")
    
    logger.info("Model training completed")


@app.command()
def evaluate(
    processed: Path = typer.Option(
        "data/processed", 
        "--processed", "-p", 
        help="Directory containing processed data"
    ),
    models: Path = typer.Option(
        "models", 
        "--models", "-m", 
        help="Directory containing trained models"
    ),
    report: Path = typer.Option(
        "reports/experiments/exp_001", 
        "--report", "-r", 
        help="Output directory for evaluation report"
    ),
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    )
):
    """Evaluate VDP models."""
    logger.info("Starting model evaluation...")
    
    # Load configuration
    with open(config) as f:
        config_data = yaml.safe_load(f)
    
    eval_config = EvalConfig(**config_data['eval'])
    
    # Create output directory
    report.mkdir(parents=True, exist_ok=True)
    
    # Load data
    features = pd.read_parquet(processed / "features.parquet")
    
    # Evaluate models (placeholder - will be implemented)
    logger.info("Model evaluation not yet implemented")
    
    logger.info("Model evaluation completed")


@app.command()
def pipeline(
    config: Path = typer.Option(
        "src/vdp/config/defaults.yaml", 
        "--config", "-c", 
        help="Configuration file path"
    ),
    seed: Optional[int] = typer.Option(
        None, 
        "--seed", "-s", 
        help="Random seed"
    )
):
    """Run complete VDP pipeline end-to-end."""
    logger.info("Starting complete VDP pipeline...")
    
    # Simulate data
    simulate(config=config, outdir=Path("data/raw"), seed=seed)
    
    # Construct labels
    label(raw=Path("data/raw"), outdir=Path("data/interim"), config=config)
    
    # Build features
    features(interim=Path("data/interim"), outdir=Path("data/processed"), config=config)
    
    # Train models
    train(config=config, model="glm", outdir=Path("models"))
    train(config=config, model="lgbm_quantile", outdir=Path("models"))
    
    # Evaluate models
    evaluate(
        processed=Path("data/processed"),
        models=Path("models"),
        report=Path("reports/experiments/exp_001"),
        config=config
    )
    
    logger.info("VDP pipeline completed successfully")


if __name__ == "__main__":
    app()
