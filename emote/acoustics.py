"""Measure pitch, loudness, rhythm, voice quality and spectral shape over a clip."""

import math
import re

import librosa
import numpy as np
import parselmouth
from scipy import signal
from scipy.stats import linregress

EPS = 1e-12


def rounded(x, n=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


def slope(t, v):
    m = np.isfinite(t) & np.isfinite(v)
    return rounded(linregress(t[m], v[m]).slope, 6) if m.sum() >= 3 else None


def segments(mask, hop, minimum_duration):
    out = []
    start = None
    for i, x in enumerate(mask):
        if x and start is None:
            start = i
        elif not x and start is not None:
            d = (i - start) * hop
            if d >= minimum_duration:
                out.append(d)
            start = None
    if start is not None:
        d = (len(mask) - start) * hop
        if d >= minimum_duration:
            out.append(d)
    return np.asarray(out, float)


def pitch_features(sound, floor, ceil):
    """Express pitch changes in semitones relative to the median voiced pitch."""
    p = sound.to_pitch(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceil)
    hz = np.asarray(p.selected_array["frequency"], float)
    times = np.asarray(p.xs(), float)
    m = hz > 0
    out = {
        k: None
        for k in [
            "median_st",
            "p20_st",
            "p80_st",
            "percentile_range_st",
            "std_st",
            "slope_st_per_sec",
            "first_third_median_st",
            "middle_third_median_st",
            "last_third_median_st",
            "last_first_change_st",
            "confidence",
        ]
    }
    out.update(voiced_fraction=rounded(m.mean(), 4), octave_jump_count=0)
    if m.sum() < 2:
        return out, hz
    voiced_hz = hz[m]
    voiced_times = times[m]
    med = np.median(voiced_hz)
    semitones = 12 * np.log2(voiced_hz / max(med, EPS))
    a, b, c = np.array_split(semitones, 3)
    last = np.median(c) if c.size else np.nan
    p20, p80 = np.percentile(semitones, [20, 80])
    jumps = int(np.sum(np.abs(np.diff(np.log2(voiced_hz))) >= 1.0))
    conf = float(m.mean()) * max(0, 1 - jumps / max(len(voiced_hz) - 1, 1))
    out.update(
        median_st=rounded(np.median(semitones)),
        p20_st=rounded(p20),
        p80_st=rounded(p80),
        percentile_range_st=rounded(p80 - p20),
        std_st=rounded(np.std(semitones)),
        slope_st_per_sec=slope(voiced_times, semitones),
        first_third_median_st=rounded(np.median(a)),
        middle_third_median_st=rounded(np.median(b)),
        last_third_median_st=rounded(last),
        last_first_change_st=rounded(last - np.median(a)),
        octave_jump_count=jumps,
        confidence=rounded(conf, 4),
    )
    return out, hz


def loudness_features(y, sample_rate, frame_length, hop_length):
    x = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    d = librosa.amplitude_to_db(np.maximum(x, EPS), ref=1.0)
    t = librosa.frames_to_time(np.arange(len(d)), sr=sample_rate, hop_length=hop_length)
    a, b, c = np.array_split(d, 3)
    p20, p80 = np.percentile(d, [20, 80])
    peaks, _ = signal.find_peaks(
        d,
        distance=max(1, int(0.12 * sample_rate / hop_length)),
        prominence=max(float(np.std(d)) * 0.5, 1.0),
    )
    out = dict(
        median_db=rounded(np.median(d)),
        p20_db=rounded(p20),
        p80_db=rounded(p80),
        percentile_range_db=rounded(p80 - p20),
        std_db=rounded(np.std(d)),
        slope_db_per_sec=slope(t, d),
        first_third_mean_db=rounded(np.mean(a)),
        middle_third_mean_db=rounded(np.mean(b)),
        last_third_mean_db=rounded(np.mean(c)),
        last_first_change_db=rounded(np.mean(c) - np.mean(a)),
        peak_rate_per_min=rounded(len(peaks) / (len(y) / sample_rate / 60 + EPS)),
    )
    return out, d


def estimate_syllable_count(y, sample_rate, hop_length):
    e = librosa.feature.rms(
        y=y, frame_length=max(512, int(0.025 * sample_rate)), hop_length=hop_length
    )[0]
    ed = librosa.amplitude_to_db(np.maximum(e, EPS), ref=np.max)
    pk, _ = signal.find_peaks(
        ed, height=-35, prominence=2, distance=max(1, int(0.10 * sample_rate / hop_length))
    )
    return int(len(pk))


def rhythm(y, sample_rate, transcript, pitch_hz, loud_db, hop, pause_min, voiced_min):
    duration = len(y) / sample_rate
    threshold = max(float(np.percentile(loud_db, 20)), float(np.max(loud_db) - 35))
    active = loud_db > threshold
    pitched = pitch_hz > 0
    if len(pitched) != len(active):
        pitched = signal.resample(pitched.astype(float), len(active)) > 0.5
    pauses = segments(~active, hop, pause_min)
    voiced = segments(active & pitched, hop, voiced_min)
    pause_total = float(pauses.sum()) if len(pauses) else 0.0
    words = len(re.findall(r"\b[\w’'-]+\b", transcript, re.UNICODE)) if transcript else None
    syllable_count = estimate_syllable_count(y, sample_rate, max(1, round(hop * sample_rate)))
    return dict(
        word_count=words,
        estimated_syllable_count=syllable_count,
        word_rate_per_sec=rounded(words / duration) if words is not None else None,
        syllable_rate_per_sec=rounded(syllable_count / duration),
        articulation_rate_per_sec=rounded(syllable_count / max(duration - pause_total, EPS)),
        pause_count=int(len(pauses)),
        pause_ratio=rounded(pause_total / max(duration, EPS)),
        mean_pause_sec=rounded(pauses.mean()) if len(pauses) else 0.0,
        max_pause_sec=rounded(pauses.max()) if len(pauses) else 0.0,
        voiced_segment_count=int(len(voiced)),
        voiced_segment_mean_duration_sec=rounded(voiced.mean()) if len(voiced) else 0.0,
    )


def jitter_and_shimmer(sound, floor, ceil):
    """Praat takes pitch limits in Hz for pulse detection and periods in seconds for both measures."""
    try:
        pulses = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", floor, ceil)
        periods = (1 / ceil, 1 / floor)
        jitter = parselmouth.praat.call(pulses, "Get jitter (local)", 0, 0, *periods, 1.3)
        shimmer = parselmouth.praat.call(
            [sound, pulses], "Get shimmer (local)", 0, 0, *periods, 1.3, 1.6
        )
        return rounded(jitter, 6), rounded(shimmer, 6)
    except parselmouth.PraatError:
        return None, None


def voice_quality(sound, floor, ceil):
    out = {"hnr_mean_db": None}
    try:
        h = sound.to_harmonicity_cc(
            time_step=0.01, minimum_pitch=floor, silence_threshold=0.1, periods_per_window=4.5
        )
        v = np.asarray(h.values).ravel()
        v = v[np.isfinite(v) & (v > -100)]
        if len(v):
            out["hnr_mean_db"] = rounded(v.mean())
    except parselmouth.PraatError:
        pass
    out["jitter_local"], out["shimmer_local"] = jitter_and_shimmer(sound, floor, ceil)
    return out


def cepstral_peak_prominence(y, sample_rate, frame_length, hop_length):
    """Average the cepstral peak above a linear baseline in the 60–500 Hz pitch range."""
    values = []
    window = np.hanning(frame_length)
    q0, q1 = int(sample_rate / 500), int(sample_rate / 60)
    for start in range(0, max(1, len(y) - frame_length + 1), hop_length):
        frame = y[start : start + frame_length]
        if len(frame) < frame_length:
            frame = np.pad(frame, (0, frame_length - len(frame)))
        if np.sqrt(np.mean(frame**2)) < 1e-4:
            continue
        ce = np.fft.irfft(np.log(np.abs(np.fft.rfft(frame * window)) + EPS))
        if q1 >= len(ce) or q0 >= q1:
            continue
        reg = ce[q0:q1]
        pi = int(np.argmax(reg)) + q0
        base = np.polyval(np.polyfit(np.arange(q0, q1), ce[q0:q1], 1), pi)
        values.append(ce[pi] - base)
    return rounded(np.mean(values)) if values else None


def spectral(y, sample_rate, nfft, hop_length, pitch_hz):
    S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop_length)) + EPS
    P = S**2
    f = librosa.fft_frequencies(sr=sample_rate, n_fft=nfft)
    cen = librosa.feature.spectral_centroid(S=S, sr=sample_rate)[0]
    flux = np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))
    flux = flux / (np.sum(S[:, 1:], axis=0) + EPS) if len(flux) else flux
    lo = (f >= 50) & (f < 1000)
    hi = (f >= 1000) & (f < min(5000, sample_rate / 2))
    alpha = 10 * np.log10((P[lo].sum(0) + EPS) / (P[hi].sum(0) + EPS))
    b = f < min(2000, sample_rate / 2)
    a = (f >= 2000) & (f < min(5000, sample_rate / 2))
    ham = (
        (20 * np.log10(S[b] + EPS)).max(0) - (20 * np.log10(S[a] + EPS)).max(0)
        if b.any() and a.any()
        else np.array([])
    )
    mean_db = 20 * np.log10(S.mean(1) + EPS)
    valid = (f >= 100) & (f <= min(5000, sample_rate / 2))
    tilt = rounded(linregress(f[valid] / 1000, mean_db[valid]).slope) if valid.sum() >= 3 else None
    h12 = None
    voiced_hz = pitch_hz[pitch_hz > 0]
    if len(voiced_hz):
        f0 = float(np.median(voiced_hz))
        values = []
        window = np.hanning(nfft)
        i1 = np.argmin(abs(f - f0))
        i2 = np.argmin(abs(f - 2 * f0))
        for start in range(0, max(1, len(y) - nfft + 1), hop_length):
            frame = y[start : start + nfft]
            if len(frame) < nfft:
                frame = np.pad(frame, (0, nfft - len(frame)))
            if np.sqrt(np.mean(frame**2)) < 1e-4:
                continue
            spectrum = np.abs(np.fft.rfft(frame * window)) + EPS
            values.append(20 * np.log10(spectrum[i1] / spectrum[i2]))
        if values:
            h12 = rounded(np.mean(values))
    return dict(
        h1_h2_db=h12,
        spectral_tilt_db_per_khz=tilt,
        spectral_flux_mean=rounded(np.mean(flux), 6) if len(flux) else None,
        spectral_flux_std=rounded(np.std(flux), 6) if len(flux) else None,
        alpha_ratio_db=rounded(np.mean(alpha)),
        hammarberg_index_db=rounded(np.mean(ham)) if len(ham) else None,
        spectral_centroid_hz=rounded(np.mean(cen)),
    )


def extract_features(
    path,
    transcript,
    *,
    frame_ms=25,
    hop_ms=10,
    pitch_floor=75,
    pitch_ceiling=600,
    pause_min_ms=150,
    voiced_min_ms=80,
):
    sound = parselmouth.Sound(str(path))
    samples = np.asarray(sound.values, float)
    y = samples if samples.ndim == 1 else samples.mean(0)
    sample_rate = int(round(sound.sampling_frequency))
    frame_length = max(256, int(sample_rate * frame_ms / 1000))
    hop_length = max(1, int(sample_rate * hop_ms / 1000))
    nfft = 2 ** math.ceil(math.log2(frame_length))
    hop = hop_length / sample_rate
    pitch, pitch_hz = pitch_features(sound, pitch_floor, pitch_ceiling)
    loudness, loudness_db = loudness_features(y, sample_rate, frame_length, hop_length)
    quality = voice_quality(sound, pitch_floor, pitch_ceiling)
    quality["cpp"] = cepstral_peak_prominence(y, sample_rate, max(nfft, 1024), hop_length)
    spectrum = spectral(y, sample_rate, nfft, hop_length, pitch_hz)
    quality.update(
        {
            k: spectrum[k]
            for k in [
                "h1_h2_db",
                "spectral_tilt_db_per_khz",
                "spectral_flux_mean",
                "spectral_flux_std",
            ]
        }
    )
    return dict(
        pitch=pitch,
        loudness=loudness,
        rhythm=rhythm(
            y,
            sample_rate,
            transcript,
            pitch_hz,
            loudness_db,
            hop,
            pause_min_ms / 1000,
            voiced_min_ms / 1000,
        ),
        voice_quality=quality,
        spectral={k: v for k, v in spectrum.items() if k not in quality},
    )
