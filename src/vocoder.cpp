// source-filter ボコーダ。帯域制限パルス列と白色雑音を、サブフレームごとのケプストラムのフィルタに通して足す（chibi_onnx.py の vocode と同じ計算）。
// 64 フレームずつ計算し、パルスの位相・乱数の列・窓の重なりだけを次へ持ち越すので、作業領域は文の長さに依らない。
#include "chibi/chibi.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__linux__)
#define FAST __attribute__((target_clones("arch=x86-64-v3", "default")))      // AVX2 + FMA があれば使う
#else
#define FAST
#endif

namespace chibi {
namespace {

constexpr int BLOCK = 64, LANES = 8, WAYS = 2 * LANES;      // FFT は 8 本を並べて計算し、実部と虚部に 1 本ずつ載せて 16 本ぶん
constexpr float TAU = 6.283185307179586f, LIMIT = 0.47f;
constexpr int STEPS = 1 << 24;                               // 位相は 2^24 分の 1 周の整数で持ち越す
constexpr int PHASE_WIDTH = 5, BINS = 257;
constexpr float PHASE_START = 500, PHASE_FULL = 2000;

// ---------------------------------------------------------------- 乱数（torch.randn と同じ列）
FAST void box_muller(const float *u, float *out) {
    for (int i = 0; i < 8; i++) {
        float r = std::sqrt(-2 * std::log(1 - u[i])), t = TAU * u[i + 8];
        out[i] = r * std::cos(t);
        out[i + 8] = r * std::sin(t);
    }
}

class Randn {      // 16 個ずつ Box-Muller。端数があれば最後の 16 個を引き直す
public:
    Randn(uint32_t seed, int64_t size) : state_(seed), body_(size / 16), tail_(size % 16) {}
    void read(float *out, int n) {
        while (n) {
            if (at_ == count_) refill();
            int m = std::min(n, count_ - at_);
            std::memcpy(out, ready_ + at_, m * sizeof(float));
            at_ += m, out += m, n -= m;
        }
    }

private:
    void draw(float *out) {
        float u[16];
        for (float &x : u) x = (state_() & 0xFFFFFF) * (1.f / (1 << 24));
        box_muller(u, out);
    }
    void refill() {
        draw(ready_);
        at_ = 0, count_ = 16;
        if (--body_ == 0 && tail_) {
            for (int i = 0; i < tail_; i++) state_();
            draw(ready_ + tail_);
            count_ += tail_;
        }
    }
    std::mt19937 state_;
    int64_t body_;
    int tail_, at_ = 0, count_ = 0;
    float ready_[32];
};

// ---------------------------------------------------------------- FFT（N 点、8 本並列）
template <int N> struct Fft {
    float c[N / 2], s[N / 2];
    int swap[N];
    Fft() {
        for (int i = 0; i < N / 2; i++) c[i] = (float)std::cos(2 * M_PI * i / N), s[i] = (float)-std::sin(2 * M_PI * i / N);
        for (int i = 0, j = 0; i < N; i++) {
            swap[i] = j;
            int bit = N >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j |= bit;
        }
    }
};

template <int N> struct Batch { alignas(32) float re[N][LANES], im[N][LANES]; };

template <int N> inline __attribute__((always_inline)) void transform(const Fft<N> &t, Batch<N> &x) {
    for (int i = 0; i < N; i++)
        if (i < t.swap[i])
            for (int l = 0; l < LANES; l++) std::swap(x.re[i][l], x.re[t.swap[i]][l]), std::swap(x.im[i][l], x.im[t.swap[i]][l]);
    for (int half = 1; half < N; half *= 2) {
        for (int k = 0; k < half; k++) {
            float c = t.c[k * (N / 2 / half)], s = t.s[k * (N / 2 / half)];
            for (int i = k; i < N; i += 2 * half) {
                float *ar = x.re[i], *ai = x.im[i], *br = x.re[i + half], *bi = x.im[i + half];
#pragma GCC ivdep
                for (int l = 0; l < LANES; l++) {
                    float r = br[l] * c - bi[l] * s, j = br[l] * s + bi[l] * c;
                    br[l] = ar[l] - r, bi[l] = ai[l] - j;
                    ar[l] += r, ai[l] += j;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 時間で変わるフィルタ（STFT に応答を掛けて戻す。窓長 = 4 hop）
// cepstrum: [本][N] 因果の係数は前から、反因果の係数は後ろから。phase: 応答に足す位相 [本][N/2+1]（無ければ nullptr）
template <int N> struct Filter {
    Fft<N> fft;
    float window[N], source[N + BLOCK * HOP + N], sum[N] = {}, weight[N] = {}, cepstrum[WAYS][N];
    Batch<N> x, h;
    int held = N / 2, skip = N / 2;
    int64_t left, at = 0;

    explicit Filter(int64_t samples) : left(samples) {
        for (int i = 0; i < N; i++) window[i] = (float)(0.5 - 0.5 * std::cos(2 * M_PI * i / N));
        std::fill(source, source + held, 0.f);
    }

    inline __attribute__((always_inline)) void batch(const float *in, const float (*phase)[BINS]) {
        for (int i = 0; i < N; i++)
            for (int l = 0; l < LANES; l++) {
                x.re[i][l] = in[2 * l * (N / 4) + i] * window[i], x.im[i][l] = in[(2 * l + 1) * (N / 4) + i] * window[i];
                h.re[i][l] = cepstrum[2 * l][i], h.im[i][l] = cepstrum[2 * l + 1][i];
            }
        transform(fft, x);
        transform(fft, h);
        for (int k = 0; k <= N / 2; k++) {
            int m = (N - k) % N;
            float p[2][LANES] = {}, yr[2][LANES], yi[2][LANES];
            if (phase)
                for (int l = 0; l < LANES; l++) p[0][l] = phase[2 * l][k], p[1][l] = phase[2 * l + 1][k];
#pragma GCC ivdep
            for (int l = 0; l < LANES; l++) {      // 2 本ぶんの実信号のスペクトルをほどいて掛け、1 本の複素数に戻す
                float ar = x.re[k][l], ai = x.im[k][l], br = x.re[m][l], bi = x.im[m][l];
                float cr = h.re[k][l], ci = h.im[k][l], dr = h.re[m][l], di = h.im[m][l];
                float g0 = std::exp(std::min(std::max(0.5f * (cr + dr), -14.f), 6.f)), t0 = 0.5f * (ci - di) + p[0][l];
                float g1 = std::exp(std::min(std::max(0.5f * (ci + di), -14.f), 6.f)), t1 = 0.5f * (dr - cr) + p[1][l];
                float r0 = 0.5f * (ar + br), i0 = 0.5f * (ai - bi), r1 = 0.5f * (ai + bi), i1 = 0.5f * (br - ar);
                float c0 = g0 * std::cos(t0), s0 = g0 * std::sin(t0), c1 = g1 * std::cos(t1), s1 = g1 * std::sin(t1);
                yr[0][l] = r0 * c0 - i0 * s0, yi[0][l] = r0 * s0 + i0 * c0;
                yr[1][l] = r1 * c1 - i1 * s1, yi[1][l] = r1 * s1 + i1 * c1;
            }
            if (k == 0 || k == N / 2) std::memset(yi, 0, sizeof yi);      // 実信号なので直流と折り返しの虚部は無い
#pragma GCC ivdep
            for (int l = 0; l < LANES; l++) {      // 逆変換は、虚部の符号を変えて順変換に通す
                x.re[k][l] = yr[0][l] - yi[1][l], x.im[k][l] = -(yi[0][l] + yr[1][l]);
                x.re[m][l] = yr[0][l] + yi[1][l], x.im[m][l] = -(yr[1][l] - yi[0][l]);
            }
        }
        transform(fft, x);
    }

    // 入力の続き → 確定した出力の続き（個数を返す）。fill(a, b) はサブフレーム a〜b のケプストラムを書き、位相を返す
    template <class Fill> inline __attribute__((always_inline)) int push(const float *in, int n, bool end, float *out, Fill fill) {
        constexpr int hop = N / 4;
        std::memcpy(source + held, in, n * sizeof(float));
        held += n;
        if (end) std::fill(source + held, source + held + N, 0.f), held += N;
        int count = std::max((held - N) / hop + 1, 0), made = 0;
        float padded[N + WAYS * hop];
        for (int a = 0; a < count; a += WAYS) {
            int b = std::min(a + WAYS, count);
            const float *from = source + a * hop;
            if (b - a < WAYS) {      // 足りない分は 0 で埋めて捨てる
                int have = std::min(held - a * hop, N + WAYS * hop);
                std::memcpy(padded, from, have * sizeof(float));
                std::fill(padded + have, padded + N + WAYS * hop, 0.f);
                from = padded;
            }
            batch(from, fill(at + a, at + b));
            for (int j = 0; j < b - a; j++) {
                const float (*y)[LANES] = j % 2 ? x.im : x.re;
                const float scale = (j % 2 ? -1.f : 1.f) / N;
                for (int i = 0; i < N; i++) sum[i] += y[i][j / 2] * scale * window[i], weight[i] += window[i] * window[i];
                for (int i = skip ? hop : 0; i < hop && left; i++, left--) out[made++] = sum[i] / weight[i];
                skip -= skip ? hop : 0;
                std::memmove(sum, sum + hop, (N - hop) * sizeof(float));
                std::memmove(weight, weight + hop, (N - hop) * sizeof(float));
                std::fill(sum + N - hop, sum + N, 0.f);
                std::fill(weight + N - hop, weight + N, 0.f);
            }
        }
        at += count;
        held -= count * hop;
        std::memmove(source, source + count * hop, held * sizeof(float));
        return made;
    }
};

float lifter(int i) { return i ? 1 / (1 + i / 4.f) : 2; }

// 帯域制限パルス列: 0.47 × 標本化周波数までの全倍音の和を閉じた式で作る（平均パワー 1）
FAST void pulses(const float *f0, float following, int frames, int64_t &phase, float *out) {
    float frequency[HOP], cycles[HOP];
    for (int t = 0; t < frames; t++, out += HOP) {
        float a = std::log(std::max(f0[t], 1.f)), b = std::log(std::max(t + 1 < frames ? f0[t + 1] : following, 1.f));
        for (int i = 0; i < HOP; i++) frequency[i] = std::exp(a * (1 - i / (float)HOP) + b * (i / (float)HOP));
        double sum = 0;
        for (int i = 0; i < HOP; i++) cycles[i] = (float)(sum += frequency[i] / RATE);      // フレームの中は倍精度で足し、フレームの間は整数で持ち越す
        float start = phase / (float)STEPS, last = cycles[HOP - 1];
        phase = (phase + (int64_t)std::nearbyint((last - std::floor(last)) * STEPS)) % STEPS;
        for (int i = 0; i < HOP; i++) {
            float c = cycles[i] + start, theta = TAU * (c - std::floor(c));
            float harmonics = std::max(LIMIT * RATE / frequency[i], 1.f), whole = std::floor(harmonics);
            float d = 2 * std::sin(theta / 2);
            bool tiny = std::fabs(d) < 1e-6f;
            float core = std::sin((whole + 0.5f) * theta) / (tiny ? 1.f : d) - 0.5f;
            out[i] = ((tiny ? whole : core) + (harmonics - whole) * std::cos((whole + 1) * theta)) * std::sqrt(2 / harmonics);
        }
    }
}

struct Vocoder {
    const ncnn::Mat &harmonic, &noise;
    int frames;
    Filter<512> voiced;
    Filter<256> breath;
    Randn random, jitter;
    float depth, kernel[PHASE_WIDTH], ramp[BINS], white[PHASE_WIDTH - 1 + WAYS][BINS], phase[WAYS][BINS];
    float source[BLOCK * HOP], ready[2][(BLOCK + 4) * HOP];
    int64_t cycle = 0;

    Vocoder(const ncnn::Mat &h, const ncnn::Mat &n, int frames, uint32_t seed, float depth)
        : harmonic(h), noise(n), frames(frames), voiced((int64_t)frames * HOP), breath((int64_t)frames * HOP), random(seed, (int64_t)frames * HOP),
          jitter(seed + 104729, (int64_t)(2 * frames + 3 + PHASE_WIDTH - 1) * BINS), depth(depth) {
        double norm = 0;
        for (int i = 0; i < PHASE_WIDTH; i++) kernel[i] = 0.5 - 0.5 * std::cos(2 * M_PI * (i + 1) / (PHASE_WIDTH + 2)), norm += kernel[i] * kernel[i];
        for (float &k : kernel) k /= std::sqrt(norm);
        for (int i = 0; i < BINS; i++) ramp[i] = depth * std::min(std::max((i * (RATE / 512.f) - PHASE_START) / (PHASE_FULL - PHASE_START), 0.f), 1.f);
        if (depth > 0) jitter.read(white[0], (PHASE_WIDTH - 1) * BINS);
    }

    inline __attribute__((always_inline)) const float (*harmonic_filter(int64_t a, int64_t b))[BINS] {
        for (int64_t j = a; j < b; j++) {      // 包絡は隣のフレームとの間を補間し、ゲインはサブフレームごと。末尾の 3 つは最後の繰り返し
            int sub = (int)std::min<int64_t>(j, 2 * frames - 1), next = std::min((sub + 1) / 2, frames - 1);
            const float *p = harmonic.row(sub / 2), *q = harmonic.row(next);
            float *c = voiced.cepstrum[j - a];
            std::fill(c, c + 512, 0.f);
            for (int i = 0; i < CAUSAL; i++) c[i] = 0.5f * (p[i] + q[i]) * lifter(i);
            for (int i = 1; i <= ANTI; i++) c[512 - i] = 0.5f * (p[CAUSAL + i - 1] + q[CAUSAL + i - 1]) * lifter(i);
            c[0] += p[CAUSAL + ANTI + sub % 2];
        }
        if (depth <= 0) return nullptr;
        int n = (int)(b - a);      // 位相の揺らぎ: 乱数を時間方向に平滑化する
        jitter.read(white[PHASE_WIDTH - 1], n * BINS);
        for (int j = 0; j < n; j++)
            for (int i = 0; i < BINS; i++) {
                float y = 0;
                for (int w = 0; w < PHASE_WIDTH; w++) y += kernel[w] * white[j + w][i];
                phase[j][i] = y * ramp[i];
            }
        std::memmove(white[0], white[n], (PHASE_WIDTH - 1) * BINS * sizeof(float));
        return phase;
    }

    inline __attribute__((always_inline)) const float (*noise_filter(int64_t a, int64_t b))[BINS] {
        for (int64_t j = a; j < b; j++) {
            int sub = (int)std::min<int64_t>(j, 4 * frames - 1);
            const float *p = noise.row(sub / 4);
            float *c = breath.cepstrum[j - a];
            std::fill(c, c + 256, 0.f);
            for (int i = 0; i < NOISE_CEP; i++) c[i] = p[i] * lifter(i);
            c[0] += p[NOISE_CEP + sub % 4];
        }
        return nullptr;
    }

    void run(const float *f0, const Sink &sink);
};

FAST int push_voiced(Vocoder &v, int n, bool end, float *out) {
    return v.voiced.push(v.source, n, end, out, [&](int64_t a, int64_t b) __attribute__((always_inline)) { return v.harmonic_filter(a, b); });
}
FAST int push_breath(Vocoder &v, int n, bool end, float *out) {
    return v.breath.push(v.source, n, end, out, [&](int64_t a, int64_t b) __attribute__((always_inline)) { return v.noise_filter(a, b); });
}

void Vocoder::run(const float *f0, const Sink &sink) {
    int held[2] = {};      // 2 つの枝は確定する位置が少し違うので、そろった分だけ足して渡す
    for (int a = 0; a < frames; a += BLOCK) {
        int b = std::min(a + BLOCK, frames), n = (b - a) * HOP;
        pulses(f0 + a, f0[std::min(b, frames - 1)], b - a, cycle, source);
        held[0] += push_voiced(*this, n, b == frames, ready[0] + held[0]);
        random.read(source, n);
        held[1] += push_breath(*this, n, b == frames, ready[1] + held[1]);
        int size = std::min(held[0], held[1]);
        float out[(BLOCK + 4) * HOP];
        for (int i = 0; i < size; i++) out[i] = ready[0][i] + ready[1][i];
        sink(out, size);
        for (int k = 0; k < 2; k++) {
            held[k] -= size;
            std::memmove(ready[k], ready[k] + size, held[k] * sizeof(float));
        }
    }
}

}  // namespace

void vocode(const float *f0, const ncnn::Mat &harmonic, const ncnn::Mat &noise, int frames, uint32_t seed, float phase_depth, const Sink &sink) {
    std::make_unique<Vocoder>(harmonic, noise, frames, seed, phase_depth)->run(f0, sink);
}

}  // namespace chibi
