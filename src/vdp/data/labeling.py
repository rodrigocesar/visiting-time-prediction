"""Label construction and allocation for VDP system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from loguru import logger
from sklearn.linear_model import Ridge

from ..config.schema import LabelingConfig


class LabelConstructor:
    """Constructs visit duration labels from scan data."""
    
    def __init__(self, config: LabelingConfig):
        """Initialize label constructor."""
        self.config = config
        logger.info("Initialized LabelConstructor")
    
    def construct_labels(
        self, 
        stops: pd.DataFrame, 
        scans: pd.DataFrame
    ) -> pd.DataFrame:
        """Construct visit labels from stops and scans."""
        logger.info("Starting label construction...")
        
        # Group scans by stop and AMP
        stop_amp_groups = scans.groupby(['stop_id', 'amp_key'])
        
        visit_labels = []
        
        for (stop_id, amp_key), amp_scans in stop_amp_groups:
            # Get stop info
            stop_info = stops[stops['stop_id'] == stop_id].iloc[0]
            
            # Determine visit window
            visit_start = amp_scans['ts'].min()
            visit_end = amp_scans['ts'].max()
            visit_duration = (visit_end - visit_start).total_seconds()
            
            # Add wrap-up time (30 seconds)
            visit_duration += 30
            
            visit_labels.append({
                'visit_id': f"{stop_id}_{amp_key}",
                'amp_key': amp_key,
                'stop_id': stop_id,
                'visit_start_ts': visit_start,
                'visit_end_ts': visit_end,
                'visit_duration_sec': int(visit_duration),
                'label_quality': 'clean'
            })
        
        clean_labels = pd.DataFrame(visit_labels)
        logger.info(f"Generated {len(clean_labels)} clean labels")
        
        # Apply allocation methods if requested
        if 'prop' in self.config.methods or 'em' in self.config.methods:
            allocated_labels = self._allocate_multi_amp_stops(
                stops, scans, clean_labels
            )
            return pd.concat([clean_labels, allocated_labels], ignore_index=True)
        
        return clean_labels
    
    def _allocate_multi_amp_stops(
        self, 
        stops: pd.DataFrame, 
        scans: pd.DataFrame, 
        clean_labels: pd.DataFrame
    ) -> pd.DataFrame:
        """Allocate time for multi-AMP stops."""
        logger.info("Starting multi-AMP allocation...")
        
        # Find multi-AMP stops
        stop_amp_counts = scans.groupby('stop_id')['amp_key'].nunique()
        multi_amp_stops = stop_amp_counts[stop_amp_counts > 1].index
        
        allocated_labels = []
        
        for stop_id in multi_amp_stops:
            stop_info = stops[stops['stop_id'] == stop_id].iloc[0]
            stop_scans = scans[scans['stop_id'] == stop_id]
            
            # Get AMPs at this stop
            amps_at_stop = stop_scans['amp_key'].unique()
            
            if 'prop' in self.config.methods:
                prop_labels = self._proportional_allocation(
                    stop_id, stop_info, stop_scans, amps_at_stop
                )
                allocated_labels.extend(prop_labels)
            
            if 'em' in self.config.methods:
                em_labels = self._em_allocation(
                    stop_id, stop_info, stop_scans, amps_at_stop
                )
                allocated_labels.extend(em_labels)
        
        return pd.DataFrame(allocated_labels)
    
    def _proportional_allocation(
        self, 
        stop_id: str, 
        stop_info: pd.Series, 
        stop_scans: pd.DataFrame, 
        amps_at_stop: List[str]
    ) -> List[Dict]:
        """Proportional allocation of stop time to AMPs."""
        labels = []
        
        # Calculate handling proxy for each AMP
        amp_handling = {}
        total_handling = 0
        
        for amp_key in amps_at_stop:
            amp_scans = stop_scans[stop_scans['amp_key'] == amp_key]
            
            # Calculate handling proxy
            n_items = len(amp_scans)
            total_weight = amp_scans['weight_kg'].sum()
            n_bulky = amp_scans['is_bulky'].sum()
            n_signature = amp_scans['requires_signature'].sum()
            
            handling = (
                self.config.prop_params['delta'] +
                self.config.prop_params['a'] * n_items +
                self.config.prop_params['b'] * np.sqrt(total_weight) +
                self.config.prop_params['c'] * n_bulky +
                self.config.prop_params['d'] * n_signature
            )
            
            amp_handling[amp_key] = handling
            total_handling += handling
        
        # Allocate stop time proportionally
        service_window = stop_info['stop_duration_sec'] - 120  # Remove approach/return
        
        for amp_key in amps_at_stop:
            proportion = amp_handling[amp_key] / total_handling
            allocated_duration = int(service_window * proportion)
            
            # Get visit window
            amp_scans = stop_scans[stop_scans['amp_key'] == amp_key]
            visit_start = amp_scans['ts'].min()
            visit_end = amp_scans['ts'].max()
            
            labels.append({
                'visit_id': f"{stop_id}_{amp_key}_prop",
                'amp_key': amp_key,
                'stop_id': stop_id,
                'visit_start_ts': visit_start,
                'visit_end_ts': visit_end,
                'visit_duration_sec': allocated_duration,
                'label_quality': 'allocated_prop'
            })
        
        return labels
    
    def _em_allocation(
        self, 
        stop_id: str, 
        stop_info: pd.Series, 
        stop_scans: pd.DataFrame, 
        amps_at_stop: List[str]
    ) -> List[Dict]:
        """EM-based allocation of stop time to AMPs."""
        labels = []
        
        # Initialize parameters
        params = np.array([60, 1, 1, 30, 20])  # [delta, alpha, beta, gamma_bulky, gamma_sig]
        
        service_window = stop_info['stop_duration_sec'] - 120
        
        # EM iterations
        for iteration in range(self.config.em_max_iter):
            old_params = params.copy()
            
            # E-step: allocate time to AMPs
            amp_durations = {}
            total_handling = 0
            
            for amp_key in amps_at_stop:
                amp_scans = stop_scans[stop_scans['amp_key'] == amp_key]
                
                n_items = len(amp_scans)
                total_weight = amp_scans['weight_kg'].sum()
                n_bulky = amp_scans['is_bulky'].sum()
                n_signature = amp_scans['requires_signature'].sum()
                
                handling = (
                    params[0] +  # delta
                    params[1] * np.log(1 + n_items) +  # alpha
                    params[2] * np.sqrt(total_weight) +  # beta
                    params[3] * n_bulky +  # gamma_bulky
                    params[4] * n_signature  # gamma_sig
                )
                
                amp_durations[amp_key] = handling
                total_handling += handling
            
            # M-step: refit parameters using ridge regression
            X = []
            y = []
            
            for amp_key in amps_at_stop:
                amp_scans = stop_scans[stop_scans['amp_key'] == amp_key]
                
                n_items = len(amp_scans)
                total_weight = amp_scans['weight_kg'].sum()
                n_bulky = amp_scans['is_bulky'].sum()
                n_signature = amp_scans['requires_signature'].sum()
                
                # Allocated duration
                proportion = amp_durations[amp_key] / total_handling
                allocated_duration = service_window * proportion
                
                X.append([1, np.log(1 + n_items), np.sqrt(total_weight), n_bulky, n_signature])
                y.append(allocated_duration)
            
            # Ridge regression
            ridge = Ridge(alpha=self.config.em_ridge_lambda)
            ridge.fit(np.array(X), np.array(y))
            params = ridge.coef_
            params[0] = ridge.intercept_  # Set intercept
            
            # Check convergence
            if np.max(np.abs(params - old_params)) < self.config.em_tolerance:
                break
        
        # Generate final labels
        for amp_key in amps_at_stop:
            proportion = amp_durations[amp_key] / total_handling
            allocated_duration = int(service_window * proportion)
            
            amp_scans = stop_scans[stop_scans['amp_key'] == amp_key]
            visit_start = amp_scans['ts'].min()
            visit_end = amp_scans['ts'].max()
            
            labels.append({
                'visit_id': f"{stop_id}_{amp_key}_em",
                'amp_key': amp_key,
                'stop_id': stop_id,
                'visit_start_ts': visit_start,
                'visit_end_ts': visit_end,
                'visit_duration_sec': allocated_duration,
                'label_quality': 'allocated_em'
            })
        
        return labels
