import pytest


@pytest.mark.integration
def test_integration_marker_smoke() -> None:
    assert True
