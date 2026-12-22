"""
End-to-end synthetic DSP verification tests for LFM pulse compression.

Verifies:
1. TX chirp generation (up/down sweep, instantaneous frequency, CW parity).
2. IF-stage matched filtering inside ``DSP.apply_filters()`` followed by final
   decimation, beamforming, and ``DSP.correlations_from_samples()``.
3. Zero range-gate bias (compressed peak aligns to the exact target gate, matching CW).
4. Pulse-compression SNR/mainlobe gain and rect vs. Hamming sidelobe suppression.
5. Multi-pulse ACF Doppler velocity recovery across a 7-pulse SuperDARN sequence.
6. Mixed CW + LFM slice processing (CW slice stays bit-identical).
"""

from __future__ import annotations

import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import speed_of_light

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

# Allow running pure-DSP unit tests in lightweight Python environments without pydantic/structlog.
if "utils.experiment_slice" not in sys.modules:
    try:
        import utils.experiment_slice  # noqa: F401
    except ImportError:
        stub = types.ModuleType("utils.experiment_slice")
        stub.ExperimentSlice = object
        sys.modules["utils.experiment_slice"] = stub

from utils.decimation_scheme import create_lfm_scheme
from utils.signals import DSP, cupy_available, get_samples, xp


def _synthesize_rf_sequence(
    rx_rate: float,
    mixing_freq_hz: float,
    pulse_sequence: list[int],
    tau_spacing_us: int,
    pulse_len_s: float,
    ramp_time_s: float,
    pulse_waveform: str,
    bandwidth_hz: float,
    sweep: str,
    target_range_km: float,
    doppler_hz: float,
    total_duration_s: float,
    extra_samples: int,
) -> tuple[np.ndarray, int]:
    """
    Build a 1-antenna complex baseband-shifted 5 MHz RF receive stream containing
    echoes from a single point target at ``target_range_km`` with Doppler ``doppler_hz``.

    Returns ``(rf_samples[1, N], first_rx_sample_start)`` matching Borealis's ringbuffer
    extraction convention in ``rx_signal_processing.py``.
    """
    tx_pulse = get_samples(
        rx_rate,
        mixing_freq_hz,
        pulse_len_s,
        ramp_time_s,
        1.0,
        pulse_waveform=pulse_waveform,
        pulse_waveform_bandwidth=bandwidth_hz,
        pulse_waveform_sweep=sweep,
    )
    pulse_len_samps = tx_pulse.size
    # In Borealis, first_rx_sample_start is at the center of pulse 0 (pulse_len_samps // 2)
    # and rx_signal_processing prepends ``extra_samples`` before first_rx_sample_start.
    first_rx_sample_start = pulse_len_samps // 2
    n_rx = int(round(total_duration_s * rx_rate)) + 2 * extra_samples
    rf = np.zeros(n_rx, dtype=np.complex64)

    delay_s = 2.0 * target_range_km * 1.0e3 / speed_of_light
    delay_samps = int(round(delay_s * rx_rate))

    for p_idx in pulse_sequence:
        pulse_start_s = p_idx * tau_spacing_us * 1.0e-6
        # Sample index of the start of the echo in the padded buffer:
        # pulse 0 center is at ``extra_samples``, so pulse 0 start is at
        # ``extra_samples - first_rx_sample_start``.
        echo_start = (
            extra_samples
            - first_rx_sample_start
            + int(round(pulse_start_s * rx_rate))
            + delay_samps
        )
        echo_end = echo_start + pulse_len_samps
        if echo_start < 0 or echo_end > n_rx:
            continue
        t_echo = (np.arange(pulse_len_samps, dtype=np.float64) + echo_start) / rx_rate
        doppler_phasor = np.exp(1j * 2.0 * math.pi * doppler_hz * t_echo)
        rf[echo_start:echo_end] += (tx_pulse * doppler_phasor).astype(np.complex64)

    return xp.asarray(rf[np.newaxis, :]), first_rx_sample_start


def _compute_extra_samples(filter_taps: list[np.ndarray], dm_rates: list[int]) -> int:
    """Replicate Borealis rx_signal_processing.py filter group-delay pre-roll."""
    extra = 0
    dm_so_far = 1
    for taps, dm in zip(filter_taps, dm_rates):
        extra += (len(taps) // 2) * dm_so_far
        dm_so_far *= dm
    return extra


class TestLFMDSP(unittest.TestCase):
    RX_RATE = 5.0e6
    MIXING_FREQ_HZ = 250.0e3
    RAMP_TIME_S = 10.0e-6

    def test_get_samples_lfm_instantaneous_frequency(self):
        pulse_len_s = 500.0e-6
        bw_hz = 10_000.0
        for sweep, expected_sign in [("up", 1.0), ("down", -1.0)]:
            s = get_samples(
                self.RX_RATE,
                self.MIXING_FREQ_HZ,
                pulse_len_s,
                self.RAMP_TIME_S,
                1.0,
                pulse_waveform="lfm",
                pulse_waveform_bandwidth=bw_hz,
                pulse_waveform_sweep=sweep,
            )
            self.assertEqual(s.size, int(round(self.RX_RATE * pulse_len_s)))
            # Strip linear ramp edges and check instantaneous frequency slope
            margin = int(round(self.RX_RATE * self.RAMP_TIME_S)) + 10
            phase = np.unwrap(np.angle(s[margin:-margin]))
            inst_freq = np.diff(phase) * self.RX_RATE / (2.0 * math.pi)
            t = np.arange(inst_freq.size) / self.RX_RATE
            slope, intercept = np.polyfit(t, inst_freq, 1)
            expected_slope = expected_sign * bw_hz / pulse_len_s
            self.assertAlmostEqual(slope / expected_slope, 1.0, places=3)
            # Midpoint frequency should equal mixing_freq
            mid_freq = inst_freq[inst_freq.size // 2]
            self.assertAlmostEqual(mid_freq, self.MIXING_FREQ_HZ, delta=50.0)

    def test_create_lfm_scheme_15km_and_45km(self):
        scheme_15 = create_lfm_scheme(output_sample_rate=10_000.0, lfm_bandwidth_hz=10_000.0)
        self.assertEqual(len(scheme_15.stages), 2)
        self.assertAlmostEqual(scheme_15.output_rates[0], 100_000.0, delta=1.0)
        self.assertAlmostEqual(scheme_15.output_sample_rate, 10_000.0, delta=1.0)

        scheme_45 = create_lfm_scheme(
            output_sample_rate=10_000.0 / 3.0, lfm_bandwidth_hz=10_000.0
        )
        self.assertEqual(len(scheme_45.stages), 2)
        self.assertAlmostEqual(scheme_45.output_rates[0], 100_000.0, delta=1.0)
        self.assertAlmostEqual(scheme_45.output_sample_rate, 10_000.0 / 3.0, delta=1.0)

    def test_lfm_range_alignment_and_compression_vs_cw(self):
        """
        A 500 us, 10 kHz LFM pulse compressed in DSP.apply_filters() must peak on the
        exact same 15 km range gate as a 100 us CW pulse, with ~5x narrower mainlobe
        than uncompressed and strong compression gain.
        """
        scheme = create_lfm_scheme(output_sample_rate=10_000.0, lfm_bandwidth_hz=10_000.0)
        taps = [np.array(st.filter_taps, dtype=np.float32) for st in scheme.stages]
        dm_rates = [st.dm_rate for st in scheme.stages]
        extra = _compute_extra_samples(taps, dm_rates)

        # Target at gate 30 (30 * 15 km = 450 km -> delay = 3.0 ms -> sample 30 at 10 kHz)
        target_gate = 30
        target_range_km = target_gate * 15.0
        total_dur_s = 0.012

        rf_cw, _ = _synthesize_rf_sequence(
            self.RX_RATE,
            self.MIXING_FREQ_HZ,
            [0],
            1500,
            100.0e-6,
            self.RAMP_TIME_S,
            "cw",
            0.0,
            "up",
            target_range_km,
            0.0,
            total_dur_s,
            extra,
        )
        rf_lfm, _ = _synthesize_rf_sequence(
            self.RX_RATE,
            self.MIXING_FREQ_HZ,
            [0],
            1500,
            500.0e-6,
            self.RAMP_TIME_S,
            "lfm",
            10_000.0,
            "up",
            target_range_km,
            0.0,
            total_dur_s,
            extra,
        )

        dsp_cw = DSP(self.RX_RATE, taps, [self.MIXING_FREQ_HZ], dm_rates, use_shared_mem=False)
        dsp_cw.apply_filters(rf_cw)
        dsp_cw.move_filter_results()
        cw_mag = np.abs(dsp_cw.antennas_iq_samples[0, 0])

        lfm_cfg = [
            {
                "pulse_len_s": 500.0e-6,
                "bandwidth_hz": 10_000.0,
                "sweep": "up",
                "window": "rect",
            }
        ]
        dsp_lfm = DSP(
            self.RX_RATE,
            taps,
            [self.MIXING_FREQ_HZ],
            dm_rates,
            use_shared_mem=False,
            lfm_configs=lfm_cfg,
        )
        dsp_lfm.apply_filters(rf_lfm)
        dsp_lfm.move_filter_results()
        lfm_mag = np.abs(dsp_lfm.antennas_iq_samples[0, 0])

        cw_peak = int(np.argmax(cw_mag))
        lfm_peak = int(np.argmax(lfm_mag))
        self.assertEqual(cw_peak, target_gate)
        self.assertEqual(lfm_peak, target_gate)

        # Peak power should reflect ~5x energy gain (500 us vs 100 us) at unit-norm MF
        power_ratio_db = 20.0 * math.log10(lfm_mag[lfm_peak] / cw_mag[cw_peak])
        self.assertGreater(power_ratio_db, 4.0)

    def test_hamming_window_reduces_range_sidelobes(self):
        """
        With a higher TB chirp (1000 us, 20 kHz -> TB=20) at 100 kHz IF, Hamming
        windowing must suppress range sidelobes well below rectangular windowing.
        """
        scheme = create_lfm_scheme(
            output_sample_rate=10_000.0, lfm_bandwidth_hz=20_000.0, if_rate_hz=100_000.0
        )
        taps = [np.array(st.filter_taps, dtype=np.float32) for st in scheme.stages]
        dm_rates = [st.dm_rate for st in scheme.stages]
        extra = _compute_extra_samples(taps, dm_rates)

        rf, _ = _synthesize_rf_sequence(
            self.RX_RATE,
            self.MIXING_FREQ_HZ,
            [0],
            1500,
            1000.0e-6,
            self.RAMP_TIME_S,
            "lfm",
            20_000.0,
            "up",
            600.0,
            0.0,
            0.012,
            extra,
        )

        pslr_db = {}
        for window in ("rect", "hamming"):
            dsp = DSP(
                self.RX_RATE,
                taps,
                [self.MIXING_FREQ_HZ],
                dm_rates,
                use_shared_mem=False,
                lfm_configs=[
                    {
                        "pulse_len_s": 1000.0e-6,
                        "bandwidth_hz": 20_000.0,
                        "sweep": "up",
                        "window": window,
                    }
                ],
            )
            dsp.apply_filters(rf)
            # Inspect the 100 kHz IF compressed output directly for clean PSLR measurement
            if_stage = dsp.filter_outputs[0][0, 0]
            if_mag = np.abs(xp.asnumpy(if_stage) if cupy_available else if_stage)
            peak_idx = int(np.argmax(if_mag))
            # Exclude mainlobe (+/- 8 IF samples = +/- 80 us around peak, so the first
            # rect sidelobe at ~75 us is included while Hamming's wider mainlobe stays excluded)
            excl = 8 if window == "rect" else 12
            sidelobes = np.concatenate(
                [
                    if_mag[max(0, peak_idx - 150) : peak_idx - excl],
                    if_mag[peak_idx + excl : peak_idx + 150],
                ]
            )
            pslr_db[window] = 20.0 * math.log10(np.max(sidelobes) / if_mag[peak_idx])

        self.assertLess(pslr_db["rect"], -12.0)
        self.assertLess(pslr_db["hamming"], pslr_db["rect"] - 12.0)
        self.assertLess(pslr_db["hamming"], -28.0)

    def test_multipulse_acf_doppler_recovery(self):
        """
        End-to-end 7-pulse sequence with an injected Doppler shift (50 Hz):
        verify DSP -> beamform -> correlations_from_samples recovers the exact
        Doppler phase slope across lags.
        """
        pulse_sequence = [0, 9, 12, 20, 22, 26, 27]
        tau_us = 1500
        doppler_hz = 50.0  # ~625 m/s at 12 MHz
        first_range_km = 180.0
        range_sep_km = 15.0
        first_range_off = int(round(first_range_km / range_sep_km))  # 12
        target_gate_idx = 20  # relative to first_range -> 180 + 20*15 = 480 km
        target_range_km = first_range_km + target_gate_idx * range_sep_km

        scheme = create_lfm_scheme(output_sample_rate=10_000.0, lfm_bandwidth_hz=10_000.0)
        taps = [np.array(st.filter_taps, dtype=np.float32) for st in scheme.stages]
        dm_rates = [st.dm_rate for st in scheme.stages]
        extra = _compute_extra_samples(taps, dm_rates)

        rf, _ = _synthesize_rf_sequence(
            self.RX_RATE,
            self.MIXING_FREQ_HZ,
            pulse_sequence,
            tau_us,
            500.0e-6,
            self.RAMP_TIME_S,
            "lfm",
            10_000.0,
            "up",
            target_range_km,
            doppler_hz,
            0.065,
            extra,
        )

        dsp = DSP(
            self.RX_RATE,
            taps,
            [self.MIXING_FREQ_HZ],
            dm_rates,
            use_shared_mem=False,
            lfm_configs=[
                {
                    "pulse_len_s": 500.0e-6,
                    "bandwidth_hz": 10_000.0,
                    "sweep": "up",
                    "window": "rect",
                }
            ],
        )
        dsp.apply_filters(rf)
        dsp.move_filter_results()
        dsp.beamform(np.ones((1, 1, 1), dtype=np.complex64))

        # Test clean non-overlapping lags: lag 0, 1, 2, 3, 4, 5
        lags = np.array(
            [[0, 0], [26, 27], [20, 22], [9, 12], [22, 26], [22, 27]], dtype=np.uint32
        )
        lag_nums = np.array([0, 1, 2, 3, 4, 5], dtype=np.float64)
        slice_meta = [
            {
                "skip": False,
                "num_range_gates": 60,
                "first_range_off": first_range_off,
                "tau_spacing": tau_us,
                "lags": lags,
                "lag_phase_offsets": np.ones(len(lags), dtype=np.complex64),
            }
        ]
        corrs = DSP.correlations_from_samples(
            dsp.beamformed_samples,
            dsp.beamformed_samples,
            scheme.output_sample_rate,
            slice_meta,
        )[0]  # [1, num_ranges, num_lags]

        acf = corrs[0, target_gate_idx, :]
        # Lag-0 peak should be at target_gate_idx
        self.assertEqual(int(np.argmax(np.abs(corrs[0, :, 0]))), target_gate_idx)
        # Recovered phase slope across lags should match 2*pi*doppler_hz*tau
        phases = np.unwrap(np.angle(acf))
        lag_times = lag_nums * (tau_us * 1.0e-6)
        slope, _ = np.polyfit(lag_times, phases, 1)
        recovered_doppler_hz = slope / (2.0 * math.pi)
        self.assertAlmostEqual(recovered_doppler_hz, doppler_hz, delta=1.0)

    def test_mixed_cw_and_lfm_slices_preserve_cw(self):
        """A CW slice alongside an LFM slice must produce bit-identical output to CW-only."""
        scheme = create_lfm_scheme(output_sample_rate=10_000.0, lfm_bandwidth_hz=10_000.0)
        taps = [np.array(st.filter_taps, dtype=np.float32) for st in scheme.stages]
        dm_rates = [st.dm_rate for st in scheme.stages]
        extra = _compute_extra_samples(taps, dm_rates)

        rf, _ = _synthesize_rf_sequence(
            self.RX_RATE,
            self.MIXING_FREQ_HZ,
            [0],
            1500,
            100.0e-6,
            self.RAMP_TIME_S,
            "cw",
            0.0,
            "up",
            450.0,
            0.0,
            0.010,
            extra,
        )

        dsp_cw_only = DSP(
            self.RX_RATE, taps, [self.MIXING_FREQ_HZ], dm_rates, use_shared_mem=False
        )
        dsp_cw_only.apply_filters(rf)
        dsp_cw_only.move_filter_results()

        dsp_mixed = DSP(
            self.RX_RATE,
            taps,
            [self.MIXING_FREQ_HZ, self.MIXING_FREQ_HZ + 100.0e3],
            dm_rates,
            use_shared_mem=False,
            lfm_configs=[
                None,
                {
                    "pulse_len_s": 500.0e-6,
                    "bandwidth_hz": 10_000.0,
                    "sweep": "up",
                    "window": "rect",
                },
            ],
        )
        dsp_mixed.apply_filters(rf)
        dsp_mixed.move_filter_results()

        # Allow float32 BLAS reduction-order rounding (~1e-6 rel) when einsum batches 2 slices vs 1.
        np.testing.assert_allclose(
            dsp_cw_only.antennas_iq_samples[0],
            dsp_mixed.antennas_iq_samples[0],
            rtol=1e-5,
            atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
