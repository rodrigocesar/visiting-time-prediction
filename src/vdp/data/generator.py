"""Synthetic data generator for VDP system."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from loguru import logger

from ..config.schema import SimulationConfig
from .schemas import Stop, Scan, MappingAMP, AMPEffects


class DataGenerator:
    """Generates synthetic data for VDP system."""
    
    def __init__(self, config: SimulationConfig):
        """Initialize generator with configuration."""
        self.config = config
        np.random.seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        
        # Initialize data structures
        self.housekeys = None
        self.amps = None
        self.drivers = None
        self.tours = None
        self.stops = None
        self.scans = None
        self.amp_effects = None
        
        logger.info(f"Initialized DataGenerator with seed {config.seed}")
    
    def generate_all(self) -> Dict[str, pd.DataFrame]:
        """Generate all synthetic data."""
        logger.info("Starting data generation...")
        
        # Generate entities
        self._generate_housekeys()
        self._generate_amps()
        self._generate_drivers()
        self._generate_tours()
        
        # Generate operational data
        self._generate_stops()
        self._generate_scans()
        self._generate_amp_effects()
        
        logger.info("Data generation completed")
        
        return {
            'stops': self.stops,
            'scans': self.scans,
            'mapping_amp': self.amps,
            'amp_effects': self.amp_effects
        }
    
    def _generate_housekeys(self):
        """Generate housekeys with geohashes."""
        n_housekeys = self.config.n_housekeys
        
        # Generate random geohashes (simplified)
        geohashes = [f"g{i:07d}" for i in range(n_housekeys)]
        
        # Generate latent access factors
        access_factors = self.rng.normal(0, 1, n_housekeys)
        has_elevator = self.rng.binomial(1, 0.3, n_housekeys)
        dwellings = self.rng.poisson(5, n_housekeys) + 1
        
        self.housekeys = pd.DataFrame({
            'housekey': [f"hk_{i:06d}" for i in range(n_housekeys)],
            'geohash7': geohashes,
            'access_factor': access_factors,
            'has_elevator': has_elevator,
            'dwellings': dwellings
        })
        
        logger.info(f"Generated {n_housekeys} housekeys")
    
    def _generate_amps(self):
        """Generate AMPs mapped to housekeys."""
        amp_data = []
        
        for _, housekey in self.housekeys.iterrows():
            # Number of AMPs per housekey (Poisson + 1)
            n_amps = self.rng.poisson(
                self.config.amps_per_housekey_mean - 1
            ) + 1
            
            for i in range(n_amps):
                amp_data.append({
                    'amp_key': f"amp_{housekey['housekey']}_{i:02d}",
                    'housekey': housekey['housekey'],
                    'geohash7': housekey['geohash7']
                })
        
        self.amps = pd.DataFrame(amp_data)
        logger.info(f"Generated {len(self.amps)} AMPs")
    
    def _generate_drivers(self):
        """Generate drivers with latent skill factors."""
        n_drivers = 50  # Fixed number of drivers
        
        self.drivers = pd.DataFrame({
            'driver_id': [f"driver_{i:03d}" for i in range(n_drivers)],
            'skill_factor': self.rng.normal(0, self.config.driver_variance, n_drivers)
        })
        
        logger.info(f"Generated {n_drivers} drivers")
    
    def _generate_tours(self):
        """Generate tours across days."""
        tour_data = []
        
        start_date = datetime(2024, 1, 1)
        
        for day in range(self.config.n_days):
            date = start_date + timedelta(days=day)
            
            for tour_idx in range(self.config.n_tours_per_day):
                tour_data.append({
                    'tour_id': f"tour_{date.strftime('%Y%m%d')}_{tour_idx:03d}",
                    'date': date,
                    'delivery_center': f"dc_{tour_idx % 10:02d}",
                    'driver_id': self.rng.choice(self.drivers['driver_id'])
                })
        
        self.tours = pd.DataFrame(tour_data)
        logger.info(f"Generated {len(self.tours)} tours")
    
    def _generate_stops(self):
        """Generate stops for each tour."""
        stop_data = []
        
        for _, tour in self.tours.iterrows():
            # Number of stops per tour
            n_stops = self.rng.poisson(self.config.stops_per_tour_mean)
            
            # Generate stop times throughout the day
            hour_probs = np.array(self.config.hour_profile)
            hours = self.rng.choice(
                range(6, 18), 
                size=n_stops, 
                p=hour_probs / hour_probs.sum()
            )
            
            for stop_idx in range(n_stops):
                # Generate stop location (simplified)
                lat = 51.5074 + self.rng.normal(0, 0.01)  # London area
                lon = -0.1278 + self.rng.normal(0, 0.01)
                
                # Generate stop time
                stop_hour = hours[stop_idx]
                stop_minute = self.rng.integers(0, 60)
                stop_time = datetime.combine(
                    tour['date'], 
                    datetime.min.time().replace(hour=stop_hour, minute=stop_minute)
                )
                
                # Generate stop duration (will be refined with scans)
                stop_duration = self.rng.exponential(300) + 60  # 1-10 minutes
                
                stop_data.append({
                    'stop_id': f"{tour['tour_id']}_stop_{stop_idx:03d}",
                    'tour_id': tour['tour_id'],
                    'vehicle_stop_ts': stop_time,
                    'vehicle_start_ts': stop_time + timedelta(seconds=stop_duration),
                    'stop_duration_sec': stop_duration,
                    'vehicle_lat': lat,
                    'vehicle_lon': lon,
                    'geohash7': self._latlon_to_geohash(lat, lon),
                    'driver_id': tour['driver_id']
                })
        
        self.stops = pd.DataFrame(stop_data)
        logger.info(f"Generated {len(self.stops)} stops")
    
    def _generate_scans(self):
        """Generate scans for each stop."""
        scan_data = []
        
        for _, stop in self.stops.iterrows():
            # Determine if multi-AMP stop
            is_multi_amp = self.rng.random() < self.config.p_multi_amp_stop
            
            if is_multi_amp:
                n_amps = self.rng.integers(2, 5)
                amps = self.rng.choice(self.amps['amp_key'], size=n_amps, replace=False)
            else:
                amps = [self.rng.choice(self.amps['amp_key'])]
            
            # Generate scans for each AMP
            for amp_idx, amp_key in enumerate(amps):
                # Number of items for this AMP
                n_items = max(1, int(self.rng.lognormal(
                    self.config.items_per_visit_dist['mu'],
                    self.config.items_per_visit_dist['sigma']
                )))
                
                # Generate individual items
                for item_idx in range(n_items):
                    # Item properties
                    weight = self.rng.lognormal(
                        self.config.weight_per_item_kg['mu'],
                        self.config.weight_per_item_kg['sigma']
                    )
                    volume = weight * self.rng.uniform(0.5, 2.0)
                    
                    # Item flags
                    is_bulky = self.rng.random() < self.config.bulky_prob
                    requires_signature = self.rng.random() < self.config.signature_prob
                    requires_id_check = self.rng.random() < self.config.id_check_prob
                    
                    # Product type
                    product_types = ['parcel', 'letter', 'consignment', 'return', 'notification']
                    weights = [0.6, 0.25, 0.1, 0.03, 0.02]
                    product_type = self.rng.choice(product_types, p=weights)
                    
                    # Adjust flags based on product type
                    if product_type == 'return':
                        requires_signature = True
                    elif product_type == 'notification':
                        requires_signature = False
                    
                    # Generate scan timestamp within stop window
                    stop_start = stop['vehicle_stop_ts']
                    stop_end = stop['vehicle_start_ts']
                    stop_duration = (stop_end - stop_start).total_seconds()
                    
                    # Distribute scans across the stop duration
                    scan_offset = (item_idx / max(1, n_items - 1)) * stop_duration * 0.8
                    scan_time = stop_start + timedelta(seconds=scan_offset)
                    
                    scan_data.append({
                        'scan_id': f"{stop['stop_id']}_scan_{amp_idx:02d}_{item_idx:03d}",
                        'stop_id': stop['stop_id'],
                        'ts': scan_time,
                        'amp_key': amp_key,
                        'product_type': product_type,
                        'weight_kg': weight,
                        'volume_dm3': volume,
                        'requires_signature': requires_signature,
                        'requires_id_check': requires_id_check,
                        'is_bulky': is_bulky
                    })
        
        self.scans = pd.DataFrame(scan_data)
        logger.info(f"Generated {len(self.scans)} scans")
    
    def _generate_amp_effects(self):
        """Generate latent AMP random effects for evaluation."""
        amp_effects_data = []
        
        for _, amp in self.amps.iterrows():
            amp_effects_data.append({
                'amp_key': amp['amp_key'],
                're_intercept': self.rng.normal(0, self.config.amp_re_intercept_sd),
                're_slope_log_items': self.rng.normal(0, self.config.amp_re_slope_sd)
            })
        
        self.amp_effects = pd.DataFrame(amp_effects_data)
        logger.info(f"Generated {len(self.amp_effects)} AMP effects")
    
    def _latlon_to_geohash(self, lat: float, lon: float) -> str:
        """Convert lat/lon to simplified geohash."""
        # Simplified geohash generation
        lat_int = int((lat + 90) * 1000)
        lon_int = int((lon + 180) * 1000)
        return f"g{lat_int:07d}"[:7]
