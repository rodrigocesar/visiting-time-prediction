"""Tests for data generator."""

import pytest
import pandas as pd
from vdp.config.schema import SimulationConfig
from vdp.data.generator import DataGenerator


class TestDataGenerator:
    """Test data generator functionality."""
    
    def test_generator_initialization(self):
        """Test generator initialization."""
        config = SimulationConfig(seed=12345, n_days=7, n_tours_per_day=10)
        generator = DataGenerator(config)
        
        assert generator.config.seed == 12345
        assert generator.config.n_days == 7
        assert generator.config.n_tours_per_day == 10
    
    def test_data_generation(self):
        """Test complete data generation."""
        config = SimulationConfig(
            seed=12345,
            n_days=2,
            n_tours_per_day=5,
            n_housekeys=100,
            amps_per_housekey_mean=1.2,
            stops_per_tour_mean=10
        )
        
        generator = DataGenerator(config)
        data = generator.generate_all()
        
        # Check that all expected tables are generated
        expected_tables = ['stops', 'scans', 'mapping_amp', 'amp_effects']
        for table in expected_tables:
            assert table in data
            assert isinstance(data[table], pd.DataFrame)
            assert len(data[table]) > 0
        
        # Check stops table structure
        stops = data['stops']
        expected_cols = [
            'stop_id', 'tour_id', 'vehicle_stop_ts', 'vehicle_start_ts',
            'stop_duration_sec', 'vehicle_lat', 'vehicle_lon', 'geohash7', 'driver_id'
        ]
        for col in expected_cols:
            assert col in stops.columns
        
        # Check scans table structure
        scans = data['scans']
        expected_cols = [
            'scan_id', 'stop_id', 'ts', 'amp_key', 'product_type',
            'weight_kg', 'volume_dm3', 'requires_signature', 'requires_id_check', 'is_bulky'
        ]
        for col in expected_cols:
            assert col in scans.columns
    
    def test_reproducibility(self):
        """Test that same seed produces same results."""
        config1 = SimulationConfig(seed=12345, n_days=1, n_tours_per_day=5)
        config2 = SimulationConfig(seed=12345, n_days=1, n_tours_per_day=5)
        
        generator1 = DataGenerator(config1)
        generator2 = DataGenerator(config2)
        
        data1 = generator1.generate_all()
        data2 = generator2.generate_all()
        
        # Check that stops are identical
        pd.testing.assert_frame_equal(data1['stops'], data2['stops'])
        
        # Check that scans are identical
        pd.testing.assert_frame_equal(data1['scans'], data2['scans'])
