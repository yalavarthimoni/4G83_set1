from pydantic import BaseModel, Field


class ChargingHubInput(BaseModel):
    active_chargers: int = Field(..., ge=2, le=24)
    mean_charging_power: float = Field(..., ge=15, le=90)
    queued_vehicles: int = Field(..., ge=0, le=20)
    ambient_temperature: float = Field(..., ge=20, le=46)
    transformer_load: float = Field(..., ge=20, le=90)
    cooling_efficiency: float = Field(..., ge=45, le=100)
    solar_contribution: float = Field(..., ge=0, le=120)
    peak_tariff_period: int = Field(..., ge=0, le=1)
