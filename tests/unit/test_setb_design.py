"""review/_setb_design.py: the noise's kappa on set B's own parameters (registry/heldout-manifest.yaml: 30.69 MS/s
decimated by 4, the 2 MHz noise), against `ssc_kappa` on the injector's own 2 MHz filter
(`inject.families._noise_taps`) and against the flat form (`e0b._kappa`). Under the open-refusal fixture
(tests/unit/setb_synth.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from gnssaudit.experiments import e0b
from gnssaudit.inject import ca_psd, ssc_kappa
from gnssaudit.inject.families import _noise_taps
from review import _setb_design as d
from tests.unit import e4_synth as S
from tests.unit import setb_synth as sb

refuse_outside = sb.refuse_outside
pytestmark = pytest.mark.usefixtures("refuse_outside")

SETB = sb.manifest()["spec"]  # set B's spec as frozen: its rate, decimation, families and ghosts
FS_B = float(SETB["segments"]["B"]["fs_hz"])
BAND_B = FS_B / int(SETB["decim"])  # the receiver's band, 7.6725 MHz (V6's fs / decim)
DOPPLERS = (0.0, *(float(f) for f in SETB["ghosts"]["doppler_hz"]), *(float(f) for _, f in S.GHOSTS))


def test_noise_kappa_is_the_2_mhz_psds() -> None:
    """The noise's kappa (ssc_kappa on its 2 MHz PSD, flat, against the ghost's C/A spectrum on the receiver's band)
    is V6's flat form (e0b._kappa) at zero Doppler within 1e-5 (its 19 Hz grid), and differs from ssc_kappa on the
    injector's own filter (`_noise_taps` at set B's native rate, its |H|^2 on a 7.3 Hz grid) by the filter's
    edge-power deficit D = 1 - int |H|^2 df / (P bw) alone, within 1e-5, at every Doppler: P is the passband's mean
    level (|f| <= bw / 2 - delta), not |H(0)|^2, which stands on the passband's ripple (+-1e-3; 9e-6 above the mean at
    0, the bar's size).

    The mechanism: the two transitions, delta = 0.5 % of bw = 10 kHz wide (kaiserord's), each take the power
    int a (1 - a) df from the flat band, a the amplitude, which is at most delta / 6 for a ramp at least as steep as
    linear, so D <= delta / (3 bw) = 1.7e-3. The C/A spectrum is near its null there (sinc^2 = 5e-4 of its peak at
    1 MHz), so the product's integral keeps its value while the normalisation loses D: kappa rises by D. The bar is
    what this first-order account leaves out, each term about 1e-6: D^2, the C/A spectrum's weight at the edges (D x
    1.1e-3) and the in-band stopband (3e-7 of the passband's power); it is not set by the measured value. Measured:
    kappa rises by 1.134e-3 (0.004 dB of (C/N0)_eff at 70 dB-Hz), and D accounts for it to 6e-8."""
    fam = SETB["families"]["noise"]
    bw = float(fam["bw_hz"])
    h = _noise_taps(bw, 0.0, FS_B)
    n = 1 << 22
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / FS_B))
    psd = np.fft.fftshift(np.abs(np.fft.fft(h, n)) ** 2)
    m = np.abs(f) <= BAND_B / 2
    delta = 0.005 * bw  # inject.families._noise_taps: kaiserord's transition width
    level = float(np.mean(psd[np.abs(f) <= bw / 2 - delta]))  # the passband's mean, inside both transitions
    deficit = 1 - float(np.trapezoid(psd[m], f[m])) / (level * bw)
    assert 0 < deficit <= delta / (3 * bw)
    for f_d in DOPPLERS:
        want = ssc_kappa(f[m], psd[m], ca_psd(f[m] - f_d))
        assert want / d.kappa_of("noise", fam, f_d, BAND_B) - 1 == pytest.approx(deficit, abs=1e-5)
    assert d.kappa_of("noise", fam, 0.0, BAND_B) == pytest.approx(e0b._kappa(bw, BAND_B), rel=1e-5)
    with pytest.raises(ValueError, match="receiver's band"):
        d.kappa_of("noise", {"bw_hz": 2 * BAND_B}, 0.0, BAND_B)
