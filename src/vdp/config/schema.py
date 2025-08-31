"""Pydantic configuration schemas for VDP system."""

from typing import Dict, List, Union
from pydantic import BaseModel, Field, validator


class SimulationConfig(BaseModel):
    """Configuration for data simulation."""
    
    seed: int = Field(20250831, description="Random seed for reproducibility")
    n_days: int = Field(28, description="Number of days to simulate")
    n_tours_per_day: int = Field(
        120, description="Number of tours per day"
    )
    n_housekeys: int = Field(
        8000, description="Number of unique housekeys"
    )
    amps_per_housekey_mean: float = Field(
        1.3, description="Mean AMPs per housekey"
    )
    stops_per_tour_mean: int = Field(
        95, description="Mean stops per tour"
    )
    p_multi_amp_stop: float = Field(
        0.25, description="Probability of multi-AMP stop"
    )
    
    # Item generation
    items_per_visit_dist: Dict[str, float] = Field(
        {"mu": 0.2, "sigma": 0.7}, 
        description="Lognormal parameters for items per visit"
    )
    weight_per_item_kg: Dict[str, float] = Field(
        {"mu": -0.2, "sigma": 0.6},
        description="Lognormal parameters for weight per item"
    )
    
    # Item flags
    bulky_prob: float = Field(0.08, description="Probability of bulky item")
    signature_prob: float = Field(0.22, description="Probability of signature required")
    id_check_prob: float = Field(0.03, description="Probability of ID check required")
    returns_prob: float = Field(0.04, description="Probability of return item")
    notifications_prob: float = Field(0.06, description="Probability of notification item")
    
    # Temporal
    hour_profile: List[float] = Field(
        [0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.15, 0.12, 0.08, 0.05, 0.03, 0.02],
        description="Hourly delivery probabilities (6-18)"
    )
    
    # PDI and effects
    pdi_hourly_noise: float = Field(0.5, description="PDI hourly noise standard deviation")
    driver_variance: float = Field(0.05, description="Driver random effect variance")
    amp_re_intercept_sd: float = Field(0.35, description="AMP random intercept SD")
    amp_re_slope_sd: float = Field(0.18, description="AMP random slope SD")
    
    # Duration models
    base_overhead_sec: int = Field(90, description="Base overhead per visit (seconds)")
    approach_return_model: Dict[str, Union[float, Dict[str, float]]] = Field(
        default={
            "base": 60,
            "pdi_effect_sec": 45,
            "hour_effect_sec": {"peak": 20, "off": -10},
            "noise_sd_sec": 20
        },
        description="Approach/return time model parameters"
    )
    true_visit_model: Dict[str, Union[str, Dict[str, float]]] = Field(
        {
            "dist": "lognormal",
            "params": {
                "beta0": 3.6,
                "beta1": 0.55,
                "beta2": 0.08,
                "beta3": 0.25,
                "beta4": 0.18,
                "s_hour_amplitude": 0.12,
                "eps_sd": 0.30
            }
        },
        description="True visit duration model parameters"
    )


class LabelingConfig(BaseModel):
    """Configuration for label construction and allocation."""
    
    methods: List[str] = Field(
        ["clean", "prop", "em"], 
        description="Labeling methods to apply"
    )
    
    # Proportional allocation
    prop_params: Dict[str, float] = Field(
        {"delta": 60, "a": 1, "b": 1, "c": 30, "d": 20},
        description="Proportional allocation parameters"
    )
    
    # EM allocation
    em_max_iter: int = Field(5, description="Maximum EM iterations")
    em_tolerance: float = Field(1e-3, description="EM convergence tolerance")
    em_ridge_lambda: float = Field(1e-3, description="Ridge regularization for EM")
    
    # Quality weights
    quality_weights: Dict[str, float] = Field(
        {"clean": 1.0, "allocated_prop": 0.6, "allocated_em": 0.8},
        description="Sample weights by label quality"
    )


class FeatureConfig(BaseModel):
    """Configuration for feature engineering."""
    
    include_features: List[str] = Field(
        [
            "log1p_items", "sqrt_weight", "bulky", "signature", "id_check",
            "returns", "notifications", "hour", "dow", "month", "pdi_decile",
            "lagged_amp_logdur_ewma"
        ],
        description="Features to include in model"
    )
    
    # PDI computation
    pdi_ewma_alpha: float = Field(0.1, description="EWMA alpha for PDI computation")
    pdi_n_deciles: int = Field(10, description="Number of PDI deciles")
    
    # AMP prior
    amp_prior_ewma_alpha: float = Field(0.05, description="EWMA alpha for AMP prior")
    amp_prior_min_visits: int = Field(5, description="Minimum visits for AMP prior")
    
    # Temporal features
    hour_encoding: str = Field("cyclic", description="Hour encoding: cyclic or onehot")
    dow_encoding: str = Field("onehot", description="Day of week encoding")
    
    @validator('include_features')
    def validate_features(cls, v):
        """Validate that required features are included."""
        required = ["log1p_items", "sqrt_weight"]
        for feature in required:
            if feature not in v:
                raise ValueError(f"Required feature '{feature}' not in include_features")
        return v


class TrainConfig(BaseModel):
    """Configuration for model training."""
    
    target: str = Field("duration_sec", description="Target variable name")
    log_target: bool = Field(True, description="Whether to log-transform target")
    model: str = Field("glm", description="Model type: glm, lgbm_quantile")
    
    # Quantile regression
    quantiles: List[float] = Field(
        [0.5, 0.8], 
        description="Quantiles for quantile regression"
    )
    
    # LightGBM parameters
    lgbm_params: Dict[str, Union[str, int, float, List[int]]] = Field(
        {
            "num_leaves": 64,
            "n_estimators": 800,
            "learning_rate": 0.05,
            "min_data_in_leaf": 100,
            "monotone_constraints": {"log1p_items": 1, "sqrt_weight": 1}
        },
        description="LightGBM parameters"
    )
    
    # Cross-validation
    cv_strategy: str = Field("time_blocked", description="CV strategy")
    cv_n_folds: int = Field(5, description="Number of CV folds")
    cv_group_by_amp: bool = Field(True, description="Group CV by AMP")
    
    # Sample weights
    sample_weights: Dict[str, float] = Field(
        {"clean": 1.0, "allocated_prop": 0.6, "allocated_em": 0.8},
        description="Sample weights by label quality"
    )
    
    @validator('model')
    def validate_model(cls, v):
        """Validate model type."""
        valid_models = ["glm", "lgbm_quantile"]
        if v not in valid_models:
            raise ValueError(f"Model must be one of {valid_models}")
        return v


class EvalConfig(BaseModel):
    """Configuration for model evaluation."""
    
    # Metrics
    metrics: List[str] = Field(
        ["mae", "rmsle", "pinball", "coverage", "wape"],
        description="Metrics to compute"
    )
    
    # Quantiles for evaluation
    eval_quantiles: List[float] = Field(
        [0.2, 0.5, 0.8], 
        description="Quantiles for evaluation"
    )
    
    # Slices for analysis
    slices: List[str] = Field(
        ["clean_vs_allocated", "seen_vs_unseen_amp", "low_vs_high_pdi"],
        description="Data slices for analysis"
    )
    
    # Reporting
    output_dir: str = Field("reports/experiments", description="Output directory")
    experiment_name: str = Field("exp_001", description="Experiment name")
    save_plots: bool = Field(True, description="Whether to save plots")
    save_predictions: bool = Field(True, description="Whether to save predictions")
