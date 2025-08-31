"""Parking Difficulty Index computation for VDP system."""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from loguru import logger
from sklearn.linear_model import LinearRegression

from ..config.schema import FeatureConfig


class PDICalculator:
    """Computes Parking Difficulty Index from approach/return residuals."""
    
    def __init__(self, config: FeatureConfig):
        """Initialize PDI calculator."""
        self.config = config
        self.pdi_values = None
        self.pdi_deciles = None
        logger.info("Initialized PDICalculator")
    
    def compute_pdi(
        self, 
        stops: pd.DataFrame, 
        scans: pd.DataFrame
    ) -> pd.DataFrame:
        """Compute PDI from stops and scans data."""
        logger.info("Computing PDI...")
        
        # Calculate approach/return times (simplified simulation)
        ar_times = self._estimate_approach_return_times(stops, scans)
        
        # Regress AR times on workload proxies
        residuals = self._compute_residuals(stops, scans, ar_times)
        
        # Aggregate residuals by geohash and hour
        pdi_df = self._aggregate_residuals(stops, residuals)
        
        # Compute deciles
        pdi_df = self._compute_deciles(pdi_df)
        
        self.pdi_values = pdi_df
        logger.info(f"Computed PDI for {len(pdi_df)} geohash-hour combinations")
        
        return pdi_df
    
    def _estimate_approach_return_times(
        self, 
        stops: pd.DataFrame, 
        scans: pd.DataFrame
    ) -> pd.Series:
        """Estimate approach/return times for each stop."""
        ar_times = []
        
        for _, stop in stops.iterrows():
            stop_scans = scans[scans['stop_id'] == stop['stop_id']]
            
            if len(stop_scans) == 0:
                ar_times.append(120)  # Default 2 minutes
                continue
            
            # Estimate based on workload
            n_items = len(stop_scans)
            total_weight = stop_scans['weight_kg'].sum()
            n_bulky = stop_scans['is_bulky'].sum()
            
            # Base time + workload effects
            base_time = 60  # 1 minute base
            item_effect = 2 * n_items  # 2 seconds per item
            weight_effect = 0.5 * np.sqrt(total_weight)  # Weight effect
            bulky_effect = 10 * n_bulky  # 10 seconds per bulky item
            
            ar_time = base_time + item_effect + weight_effect + bulky_effect
            
            # Add some noise
            ar_time += np.random.normal(0, 10)
            ar_time = max(30, ar_time)  # Minimum 30 seconds
            
            ar_times.append(ar_time)
        
        return pd.Series(ar_times, index=stops.index)
    
    def _compute_residuals(
        self, 
        stops: pd.DataFrame, 
        scans: pd.DataFrame, 
        ar_times: pd.Series
    ) -> pd.Series:
        """Compute residuals from AR time regression."""
        # Prepare features for regression
        X = []
        y = []
        
        for _, stop in stops.iterrows():
            stop_scans = scans[scans['stop_id'] == stop['stop_id']]
            
            if len(stop_scans) == 0:
                continue
            
            # Workload features
            n_items = len(stop_scans)
            total_weight = stop_scans['weight_kg'].sum()
            n_bulky = stop_scans['is_bulky'].sum()
            hour = stop['vehicle_stop_ts'].hour
            
            X.append([n_items, np.sqrt(total_weight), n_bulky, hour])
            y.append(ar_times.loc[stop.name])
        
        # Fit linear regression
        if len(X) > 10:  # Need sufficient data
            reg = LinearRegression()
            reg.fit(np.array(X), np.array(y))
            
            # Compute residuals
            y_pred = reg.predict(np.array(X))
            residuals = np.array(y) - y_pred
        else:
            # Fallback: use raw AR times as residuals
            residuals = np.array(y)
        
        return pd.Series(residuals, index=stops.index[:len(residuals)])
    
    def _aggregate_residuals(
        self, 
        stops: pd.DataFrame, 
        residuals: pd.Series
    ) -> pd.DataFrame:
        """Aggregate residuals by geohash and hour with EWMA."""
        # Create geohash-hour groups
        stops_with_residuals = stops.copy()
        stops_with_residuals['residual'] = residuals
        stops_with_residuals['hour'] = stops_with_residuals['vehicle_stop_ts'].dt.hour
        
        # Group by geohash and hour
        grouped = stops_with_residuals.groupby(['geohash7', 'hour'])
        
        pdi_data = []
        
        for (geohash, hour), group in grouped:
            # Sort by timestamp
            group_sorted = group.sort_values('vehicle_stop_ts')
            
            # Compute EWMA of residuals
            alpha = self.config.pdi_ewma_alpha
            ewma_residual = group_sorted['residual'].ewm(alpha=alpha).mean().iloc[-1]
            
            pdi_data.append({
                'geohash7': geohash,
                'hour': hour,
                'pdi_value': ewma_residual,
                'n_observations': len(group)
            })
        
        return pd.DataFrame(pdi_data)
    
    def _compute_deciles(self, pdi_df: pd.DataFrame) -> pd.DataFrame:
        """Compute PDI deciles."""
        # Compute deciles across all geohash-hour combinations
        pdi_df['pdi_decile'] = pd.qcut(
            pdi_df['pdi_value'], 
            q=self.config.pdi_n_deciles, 
            labels=range(1, self.config.pdi_n_deciles + 1),
            duplicates='drop'
        )
        
        return pdi_df
    
    def get_pdi_decile(
        self, 
        geohash: str, 
        hour: int
    ) -> int:
        """Get PDI decile for a specific geohash and hour."""
        if self.pdi_values is None:
            raise ValueError("PDI not computed yet. Call compute_pdi() first.")
        
        # Find matching geohash-hour combination
        mask = (
            (self.pdi_values['geohash7'] == geohash) & 
            (self.pdi_values['hour'] == hour)
        )
        
        if mask.sum() == 0:
            # Return median decile if no data
            return 5
        
        return int(self.pdi_values.loc[mask, 'pdi_decile'].iloc[0])
    
    def get_pdi_stats(self) -> Dict:
        """Get PDI statistics."""
        if self.pdi_values is None:
            return {}
        
        return {
            'n_geohash_hours': len(self.pdi_values),
            'pdi_mean': self.pdi_values['pdi_value'].mean(),
            'pdi_std': self.pdi_values['pdi_value'].std(),
            'pdi_min': self.pdi_values['pdi_value'].min(),
            'pdi_max': self.pdi_values['pdi_value'].max(),
            'decile_distribution': self.pdi_values['pdi_decile'].value_counts().sort_index().to_dict()
        }
