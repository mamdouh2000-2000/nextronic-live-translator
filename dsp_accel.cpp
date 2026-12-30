// NEXTRONIC Live Translator — C++17 Real-Time Audio DSP Accelerator
// Computes RMS energy, Zero-Crossing Rate, and 16-band logarithmic audio spectrum
// directly on int16 PCM frames for ultra-smooth live waveform visualization on Raspberry Pi.
// Build: g++ -O3 -shared -fPIC dsp_accel.cpp -o libnextronic_dsp.so -lm

#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" {

// Compute normalized RMS (0..1), Zero-Crossing Rate (0..1), and 16 spectrum bands (0..1)
void analyze_pcm16_frame(
    const int16_t* samples,
    int n_samples,
    int sample_rate,
    float* out_rms,
    float* out_zcr,
    float* out_bands16
) {
    if (!samples || n_samples <= 0) {
        if (out_rms) *out_rms = 0.0f;
        if (out_zcr) *out_zcr = 0.0f;
        if (out_bands16) {
            for (int b = 0; b < 16; ++b) out_bands16[b] = 0.0f;
        }
        return;
    }

    double sum_sq = 0.0;
    int zero_crossings = 0;
    int16_t prev = samples[0];

    for (int i = 0; i < n_samples; ++i) {
        double v = static_cast<double>(samples[i]) / 32768.0;
        sum_sq += v * v;
        if (i > 0) {
            if ((prev >= 0 && samples[i] < 0) || (prev < 0 && samples[i] >= 0)) {
                zero_crossings++;
            }
            prev = samples[i];
        }
    }

    float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n_samples)));
    float zcr = static_cast<float>(zero_crossings) / static_cast<float>(std::max(1, n_samples - 1));
    if (out_rms) *out_rms = std::min(1.0f, rms * 4.5f);
    if (out_zcr) *out_zcr = std::min(1.0f, zcr);

    if (!out_bands16) return;

    // 16 speech-focused center frequencies (120 Hz to 6400 Hz) via fast Goertzel DFT
    static const double FREQS[16] = {
        120.0, 180.0, 260.0, 360.0, 480.0, 640.0, 840.0, 1100.0,
        1420.0, 1820.0, 2300.0, 2900.0, 3600.0, 4400.0, 5300.0, 6400.0
    };
    const double pi2 = 6.28318530717958647692;
    const int step = (n_samples > 512) ? (n_samples / 512) : 1;
    const int eff_n = n_samples / step;
    const double eff_sr = static_cast<double>(sample_rate) / static_cast<double>(step);

    for (int b = 0; b < 16; ++b) {
        double f = FREQS[b];
        if (f >= eff_sr * 0.48) {
            out_bands16[b] = 0.0f;
            continue;
        }
        double omega = pi2 * f / eff_sr;
        double coeff = 2.0 * std::cos(omega);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int i = 0; i < n_samples; i += step) {
            double x = static_cast<double>(samples[i]) / 32768.0;
            s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        double power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        double mag = std::sqrt(std::max(0.0, power)) / static_cast<double>(std::max(1, eff_n));
        // Log-compressed visual level (0..1)
        double scaled = std::log1p(mag * 45.0) / std::log1p(12.0);
        out_bands16[b] = static_cast<float>(std::min(1.0, std::max(0.0, scaled)));
    }
}

} // extern "C"
