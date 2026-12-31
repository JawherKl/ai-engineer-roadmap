import pytest
from app.month5_client import Month5ModelClient, Month5ServiceError

def test_missing_month5_url_fails_closed():
    with pytest.raises(Month5ServiceError):
        Month5ModelClient(None).predict({"monthly_fee": 1})
