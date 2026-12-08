import pytest
from src.inference import validate_input

VALID = {"Area": 1500, "Bedrooms": 3, "Bathrooms": 2, "Age": 10,
         "Location": "Suburb", "Property_Type": "Apartment"}

def test_valid_input():
    assert validate_input(VALID)["Area"] == 1500

def test_area_must_be_positive():
    bad = dict(VALID, Area=0)
    with pytest.raises(ValueError):
        validate_input(bad)

def test_unknown_location_rejected():
    bad = dict(VALID, Location="Mars")
    with pytest.raises(ValueError):
        validate_input(bad)

def test_missing_feature_rejected():
    bad = dict(VALID)
    bad.pop("Age")
    with pytest.raises(ValueError):
        validate_input(bad)

def test_fractional_bedrooms_rejected():
    bad = dict(VALID, Bedrooms=2.5)
    with pytest.raises(ValueError):
        validate_input(bad)
