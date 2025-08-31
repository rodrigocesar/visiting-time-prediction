"""Pydantic schemas for VDP data tables."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class Stop(BaseModel):
    """Schema for stops table."""
    
    stop_id: str = Field(..., description="Unique stop identifier")
    tour_id: str = Field(..., description="Tour identifier")
    vehicle_stop_ts: datetime = Field(..., description="Vehicle stop timestamp")
    vehicle_start_ts: datetime = Field(..., description="Vehicle start timestamp")
    stop_duration_sec: int = Field(..., description="Stop duration in seconds")
    vehicle_lat: float = Field(..., description="Vehicle latitude")
    vehicle_lon: float = Field(..., description="Vehicle longitude")
    geohash7: str = Field(..., description="7-character geohash")
    driver_id: str = Field(..., description="Driver identifier")


class Scan(BaseModel):
    """Schema for scans table."""
    
    scan_id: str = Field(..., description="Unique scan identifier")
    stop_id: str = Field(..., description="Stop identifier")
    ts: datetime = Field(..., description="Scan timestamp")
    amp_key: str = Field(..., description="AMP identifier")
    product_type: str = Field(..., description="Product type")
    weight_kg: float = Field(..., description="Weight in kg")
    volume_dm3: float = Field(..., description="Volume in cubic decimeters")
    requires_signature: bool = Field(..., description="Requires signature")
    requires_id_check: bool = Field(..., description="Requires ID check")
    is_bulky: bool = Field(..., description="Is bulky item")


class MappingAMP(BaseModel):
    """Schema for AMP mapping table."""
    
    amp_key: str = Field(..., description="AMP identifier")
    housekey: str = Field(..., description="Housekey identifier")
    geohash7: str = Field(..., description="7-character geohash")


class AMPEffects(BaseModel):
    """Schema for AMP random effects (latent, for evaluation)."""
    
    amp_key: str = Field(..., description="AMP identifier")
    re_intercept: float = Field(..., description="Random intercept")
    re_slope_log_items: float = Field(..., description="Random slope for log items")


class VisitLabel(BaseModel):
    """Schema for visit labels table."""
    
    visit_id: str = Field(..., description="Unique visit identifier")
    amp_key: str = Field(..., description="AMP identifier")
    stop_id: str = Field(..., description="Stop identifier")
    visit_start_ts: datetime = Field(..., description="Visit start timestamp")
    visit_end_ts: datetime = Field(..., description="Visit end timestamp")
    visit_duration_sec: int = Field(..., description="Visit duration in seconds")
    label_quality: str = Field(..., description="Label quality: clean, allocated_prop, allocated_em")


class Features(BaseModel):
    """Schema for features table."""
    
    visit_id: str = Field(..., description="Unique visit identifier")
    amp_key: str = Field(..., description="AMP identifier")
    housekey: str = Field(..., description="Housekey identifier")
    geohash7: str = Field(..., description="7-character geohash")
    planned_hour: int = Field(..., description="Planned hour (0-23)")
    
    # Workload features
    num_items_total: int = Field(..., description="Total number of items")
    num_parcels: int = Field(..., description="Number of parcels")
    num_letters: int = Field(..., description="Number of letters")
    num_consignments: int = Field(..., description="Number of consignments")
    num_returns: int = Field(..., description="Number of returns")
    num_notifications: int = Field(..., description="Number of notifications")
    total_weight_kg: float = Field(..., description="Total weight in kg")
    total_volume_dm3: float = Field(..., description="Total volume in cubic decimeters")
    
    # Item flags
    flag_signature: bool = Field(..., description="Any item requires signature")
    flag_id_check: bool = Field(..., description="Any item requires ID check")
    flag_bulky: bool = Field(..., description="Any bulky item")
    
    # Engineered features
    pdi_decile: int = Field(..., description="PDI decile (1-10)")
    lagged_amp_logdur_ewma: Optional[float] = Field(
        None, description="EWMA of past AMP log durations"
    )
    
    # Target
    log_duration: float = Field(..., description="Log of duration in seconds")
    duration_sec: int = Field(..., description="Duration in seconds")
