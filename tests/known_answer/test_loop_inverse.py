"""The inverse B_n,eff map: the configured bandwidth whose loop has a target effective bandwidth."""

import pytest

from gnssaudit.uq.loop import CarrierLoop

# (T, target B_n,eff) -> configured bandwidth; simplified timing (kappa = 0) and source timing (kappa = 1/2)
SIMPLIFIED = {(1e-3, 5.0): 5.79, (1e-3, 15.0): 17.04, (4e-3, 5.0): 5.63, (4e-3, 15.0): 15.70,
              (20e-3, 5.0): 4.89, (20e-3, 15.0): 11.04}  # fmt: skip
FAITHFUL = {(1e-3, 5.0): 5.84, (1e-3, 15.0): 17.47, (4e-3, 5.0): 5.81, (4e-3, 15.0): 16.97,
            (20e-3, 5.0): 4.50, (20e-3, 15.0): 9.66}  # fmt: skip


def code_period(t_s: float) -> float | None:
    return 1e-3 if t_s > 4e-3 else None  # extended integration at 20 ms keeps the 1 ms C/A code period


@pytest.mark.parametrize(
    ("kappa", "cell", "configured"),
    [
        pytest.param(kappa, cell, c, id=f"{timing}-{cell[0] * 1e3:g}ms-{cell[1]:g}hz")
        for timing, kappa, table in (("simplified", 0.0, SIMPLIFIED), ("source", 0.5, FAITHFUL))
        for cell, c in table.items()
    ],
)
def test_inverse_map(kappa: float, cell: tuple[float, float], configured: float) -> None:
    t_s, target = cell
    t_code_s = code_period(t_s) if kappa else None
    loop = CarrierLoop.gnsssdr_for_bn_eff(target, t_s, kappa=kappa, t_code_s=t_code_s)
    assert loop.bn_hz == pytest.approx(configured, rel=0.01)
    assert loop.bn_eff_hz() == pytest.approx(target, rel=1e-6)


def test_sensitivity_peaks_of_the_20_ms_15_hz_cell() -> None:
    simplified = CarrierLoop.gnsssdr_for_bn_eff(15.0, 20e-3, kappa=0.0)
    faithful = CarrierLoop.gnsssdr_for_bn_eff(15.0, 20e-3, kappa=0.5, t_code_s=1e-3)
    assert simplified.sensitivity_peak_db() == pytest.approx(3.73, abs=0.1)
    assert faithful.sensitivity_peak_db() == pytest.approx(5.72, abs=0.1)  # below 6 dB
