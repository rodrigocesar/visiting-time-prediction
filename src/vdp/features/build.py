"""Feature engineering pipeline for VDP system."""

import numpy as np
import pandas as pd
from typing import Dict, List
from loguru import logger

from ..config.schema import FeatureConfig
from ..data.pdi import PDICalculator


class FeatureBuilder:
    """Builds features for VDP modeling."""
    
    def __init__(self, config: FeatureConfig):
        """Initialize feature builder."""
        self.config = config
        self.pdi_calculator = PDICalculator(config)
        self.amp_priors = None
        logger.info("Initialized FeatureBuilder")
    
    def build_features(
        self, 
        stops: pd.DataFrame,
        scans: pd.DataFrame,
        visits: pd.DataFrame,
        mapping_amp: pd.DataFrame
    ) -> pd.DataFrame:
        """Build complete feature matrix."""
        logger.info("Starting feature engineering...")
        
        # Compute PDI
        pdi_df = self.pdi_calculator.compute_pdi(stops, scans)
        
        # Build workload features
        workload_features = self._build_workload_features(scans, visits)
        
        # Build temporal features
        temporal_features = self._build_temporal_features(visits)
        
        # Build AMP prior features
        amp_prior_features = self._build_amp_prior_features(visits)
        
        # Merge all features
        features = visits.copy()
        features = features.merge(workload_features, on='visit_id', how='left')
        features = features.merge(temporal_features, on='visit_id', how='left')
        features = features.merge(amp_prior_features, on='visit_id', how='left')
        features = features.merge(mapping_amp[['amp_key', 'housekey', 'geohash7']], 
                                on='amp_key', how='left')
        
        # Add PDI deciles
        features['pdi_decile'] = features.apply(
            lambda row: self.pdi_calculator.get_pdi_decile(
                row['geohash7'], row['planned_hour']
            ), axis=1
        )
        
        # Add target variables
        features['log_duration'] = np.log(features['visit_duration_sec'])
        features['duration_sec'] = features['visit_duration_sec']
        
        # Select final features
        final_features = self._select_features(features)
        
        logger.info(f"Built features for {len(final_features)} visits")
        return final_features
    
    def _build_workload_features(
        self, 
        scans: pd.DataFrame, 
        visits: pd.DataFrame
    ) -> pd.DataFrame:
        """Build workload-related features."""
        workload_data = []
        
        for _, visit in visits.iterrows():
            # Get scans for this visit
            visit_scans = scans[
                (scans['stop_id'] == visit['stop_id']) & 
                (scans['amp_key'] == visit['amp_key'])
            ]
            
            if len(visit_scans) == 0:
                # Default values if no scans
                workload_data.append({
                    'visit_id': visit['visit_id'],
                    'num_items_total': 0,
                    'num_parcels': 0,
                    'num_letters': 0,
                    'num_consignments': 0,
                    'num_returns': 0,
                    'num_notifications': 0,
                    'total_weight_kg': 0.0,
                    'total_volume_dm3': 0.0,
                    'flag_signature': False,
                    'flag_id_check': False,
                    'flag_bulky': False
                })
                continue
            
            # Count by product type
            product_counts = visit_scans['product_type'].value_counts()
            
            # Aggregate features
            workload_data.append({
                'visit_id': visit['visit_id'],
                'num_items_total': len(visit_scans),
                'num_parcels': product_counts.get('parcel', 0),
                'num_letters': product_counts.get('letter', 0),
                'num_consignments': product_counts.get('consignment', 0),
                'num_returns': product_counts.get('return', 0),
                'num_notifications': product_counts.get('notification', 0),
                'total_weight_kg': visit_scans['weight_kg'].sum(),
                'total_volume_dm3': visit_scans['volume_dm3'].sum(),
                'flag_signature': visit_scans['requires_signature'].any(),
                'flag_id_check': visit_scans['requires_id_check'].any(),
                'flag_bulky': visit_scans['is_bulky'].any()
            })
        
        return pd.DataFrame(workload_data)
    
    def _build_temporal_features(self, visits: pd.DataFrame) -> pd.DataFrame:
        """Build temporal features."""
        temporal_data = []
        
        for _, visit in visits.iterrows():
            # Extract temporal components
            visit_start = visit['visit_start_ts']
            
            temporal_data.append({
                'visit_id': visit['visit_id'],
                'planned_hour': visit_start.hour,
                'hour_sin': np.sin(2 * np.pi * visit_start.hour / 24),
                'hour_cos': np.cos(2 * np.pi * visit_start.hour / 24),
                'dow': visit_start.weekday(),
                'month': visit_start.month
            })
        
        return pd.DataFrame(temporal_data)
    
    def _build_amp_prior_features(self, visits: pd.DataFrame) -> pd.DataFrame:
        """Build AMP prior features using historical data."""
        # Sort visits by timestamp
        visits_sorted = visits.sort_values('visit_start_ts')
        
        # Initialize AMP priors
        amp_priors = {}
        prior_features = []
        
        for _, visit in visits_sorted.iterrows():
            amp_key = visit['amp_key']
            
            # Get AMP prior
            if amp_key in amp_priors:
                prior_log_dur = amp_priors[amp_key]
            else:
                prior_log_dur = np.log(300)  # Default 5 minutes
            
            prior_features.append({
                'visit_id': visit['visit_id'],
                'lagged_amp_logdur_ewma': prior_log_dur
            })
            
            # Update AMP prior
            current_log_dur = np.log(visit['visit_duration_sec'])
            alpha = self.config.amp_prior_ewma_alpha
            
            if amp_key in amp_priors:
                amp_priors[amp_key] = alpha * current_log_dur + (1 - alpha) * amp_priors[amp_key]
            else:
                amp_priors[amp_key] = current_log_dur
        
        self.amp_priors = amp_priors
        return pd.DataFrame(prior_features)
    
    def _select_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Select final features based on configuration."""
        # Start with required features
        selected_cols = ['visit_id', 'amp_key', 'housekey', 'geohash7']
        
        # Add configured features
        feature_mapping = {
            'log1p_items': 'num_items_total',
            'sqrt_weight': 'total_weight_kg',
            'bulky': 'flag_bulky',
            'signature': 'flag_signature',
            'id_check': 'flag_id_check',
            'returns': 'num_returns',
            'notifications': 'num_notifications',
            'hour': 'planned_hour',
            'dow': 'dow',
            'month': 'month',
            'pdi_decile': 'pdi_decile',
            'lagged_amp_logdur_ewma': 'lagged_amp_logdur_ewma'
        }
        
        for feature in self.config.include_features:
            if feature in feature_mapping:
                col_name = feature_mapping[feature]
                if col_name in features.columns:
                    selected_cols.append(col_name)
        
        # Add target variables
        selected_cols.extend(['log_duration', 'duration_sec'])
        
        # Apply transformations
        result = features[selected_cols].copy()
        
        # Transform features
        if 'num_items_total' in result.columns:
            result['log1p_items'] = np.log1p(result['num_items_total'])
        
        if 'total_weight_kg' in result.columns:
            result['sqrt_weight'] = np.sqrt(result['total_weight_kg'])
        
        # Handle temporal encoding
        if 'planned_hour' in result.columns and self.config.hour_encoding == 'cyclic':
            result['hour_sin'] = np.sin(2 * np.pi * result['planned_hour'] / 24)
            result['hour_cos'] = np.cos(2 * np.pi * result['planned_hour'] / 24)
            result = result.drop('planned_hour', axis=1)
        
        return result
    
    def get_feature_stats(self) -> Dict:
        """Get feature statistics."""
        if self.amp_priors is None:
            return {}
        
        return {
            'n_amps_with_prior': len(self.amp_priors),
            'pdi_stats': self.pdi_calculator.get_pdi_stats()
        }
