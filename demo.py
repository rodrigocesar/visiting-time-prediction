#!/usr/bin/env python3
"""Demo script for VDP system."""

import sys
import os
sys.path.insert(0, 'src')

from vdp.config.schema import SimulationConfig, LabelingConfig, FeatureConfig
from vdp.data.generator import DataGenerator
from vdp.data.labeling import LabelConstructor
from vdp.features.build import FeatureBuilder
from typing import Dict, List, Union, Any


def main():
    """Run VDP system demo."""
    print("🚀 VDP System Demo")
    print("=" * 50)
    
    # 1. Generate synthetic data
    print("\n1. Generating synthetic data...")
    config = SimulationConfig(
        seed=12345,
        n_days=2,
        n_tours_per_day=10,
        n_housekeys=500,
        amps_per_housekey_mean=1.2,
        stops_per_tour_mean=20
    )
    
    generator = DataGenerator(config)
    data = generator.generate_all()
    
    print(f"   ✅ Generated {len(data['stops'])} stops")
    print(f"   ✅ Generated {len(data['scans'])} scans")
    print(f"   ✅ Generated {len(data['mapping_amp'])} AMPs")
    print(f"   ✅ Generated {len(data['amp_effects'])} AMP effects")
    
    # 2. Construct labels
    print("\n2. Constructing visit labels...")
    labeling_config = LabelingConfig(methods=['clean', 'prop'])
    constructor = LabelConstructor(labeling_config)
    
    visits = constructor.construct_labels(data['stops'], data['scans'])
    print(f"   ✅ Generated {len(visits)} visit labels")
    
    # Show label quality distribution
    quality_counts = visits['label_quality'].value_counts()
    for quality, count in quality_counts.items():
        print(f"      - {quality}: {count}")
    
    # 3. Build features
    print("\n3. Building features...")
    feature_config = FeatureConfig(
        include_features=['log1p_items', 'sqrt_weight', 'bulky', 'signature', 'pdi_decile']
    )
    
    builder = FeatureBuilder(feature_config)
    features = builder.build_features(
        data['stops'], 
        data['scans'], 
        visits, 
        data['mapping_amp']
    )
    
    print(f"   ✅ Built features for {len(features)} visits")
    print(f"   ✅ Feature columns: {list(features.columns)}")
    
    # Show feature statistics
    print(f"   ✅ Duration stats: {features['duration_sec'].describe()}")
    
    print("\n🎉 Demo completed successfully!")
    print("\nNext steps:")
    print("  - Run 'make pipeline' for full end-to-end pipeline")
    print("  - Check 'data/' directory for generated files")
    print("  - Use 'vdp --help' for CLI options")


if __name__ == "__main__":
    main()
