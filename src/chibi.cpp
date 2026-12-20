#include "chibi/chibi.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>

namespace chibi {
namespace {

constexpr int MAX_CHARS = 512, MAX_MORAS = 1024, MAX_TOKENS = 512 - 12, MAX_FRAMES = 3000, SLOTS = 6, ROTARY = 24;
constexpr float F0_MIN = 50, F0_MAX = 1100, F0_REFERENCE = 200, PEAK = 0.99f;

ncnn::Mat ints(const std::vector<int> &v) {
    ncnn::Mat m((int)v.size());
    std::copy(v.begin(), v.end(), (int *)m.data);
    return m;
}
ncnn::Mat positions(int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = i;
    return ints(v);
}

void rotary(int n, ncnn::Mat &cos, ncnn::Mat &sin) {      // 回転位置埋め込みの表 [n, 24]
    cos.create(ROTARY, n);
    sin.create(ROTARY, n);
    for (int t = 0; t < n; t++)
        for (int i = 0; i < ROTARY; i++) {
            float angle = t * (1.f / std::pow(10000.f, 2 * i / (2.f * ROTARY)));
            cos.row(t)[i] = std::cos(angle);
            sin.row(t)[i] = std::sin(angle);
        }
}

std::vector<int> argmax(const ncnn::Mat &m) {
    std::vector<int> out(m.h);
    for (int i = 0; i < m.h; i++) out[i] = std::max_element(m.row(i), m.row(i) + m.w) - m.row(i);
    return out;
}

void check(int status, const char *what) {
    if (status) throw std::runtime_error(std::string("ncnn: ") + what);
}

// ncnn のネットを 1 回動かす。中間の blob は使い終わった時点で解放される（light mode）
std::vector<ncnn::Mat> run(const ncnn::Net &net, const std::vector<std::pair<const char *, ncnn::Mat>> &inputs, const std::vector<const char *> &outputs) {
    ncnn::Extractor e = net.create_extractor();
    for (auto &i : inputs) check(e.input(i.first, i.second), i.first);
    std::vector<ncnn::Mat> out(outputs.size());
    for (size_t i = 0; i < out.size(); i++) check(e.extract(outputs[i], out[i]), outputs[i]);
    return out;
}

float rise(float x) { return 0.5f - 0.5f * std::cos((float)M_PI * std::min(std::max(x, 0.f), 1.f)); }

}  // namespace

int ChibiTTS::Codes::operator()(const std::u32string &key) const {
    auto it = std::lower_bound(table.begin(), table.end(), key, [](const auto &a, const std::u32string &k) { return a.first < k; });
    return it != table.end() && it->first == key ? it->second : 1;      // 1 は <unk>
}

ChibiTTS::ChibiTTS(const std::string &models, int threads, bool integer_yomi, bool integer_voice) {
    std::ifstream f(models + "/config.tsv");
    if (!f) throw std::runtime_error("開けない: " + models + "/config.tsv");
    std::map<std::string, std::vector<std::string>> config;
    for (std::string line; std::getline(f, line);) {
        size_t tab = line.find('\t');
        auto &values = config[line.substr(0, tab)];
        while (tab != line.npos) {
            size_t next = line.find('\t', tab + 1);
            values.push_back(line.substr(tab + 1, next == line.npos ? next : next - tab - 1));
            tab = next;
        }
    }
    for (auto &[key, expected] : std::map<std::string, int>{{"sample_rate", RATE}, {"hop", HOP}, {"cep_causal", CAUSAL}, {"cep_anti", ANTI}, {"noise_cep", NOISE_CEP}, {"max_frames", MAX_FRAMES}})
        if (config[key].empty() || std::stoi(config[key][0]) != expected) throw std::runtime_error("config.tsv の " + key + " がこのプログラムと違う");
    for (auto &s : config["symbols"])
        if (s != symbol_name(&s - config["symbols"].data())) throw std::runtime_error("config.tsv の記号表がこのプログラムと違う");
    for (auto &s : config["tokens"]) tokens_.push_back(decode(s));
    for (auto &s : config["boundaries"]) boundaries_.push_back(decode(s));
    for (auto &s : config["phase_noise"]) phase_noise_.push_back(std::stof(s));
    voices_ = config["voices"];
    for (auto [codes, name] : {std::make_pair(&chars_, "chars"), std::make_pair(&moras_, "moras")}) {
        for (auto &s : config[name]) codes->table.emplace_back(decode(s), codes->table.size());
        std::sort(codes->table.begin(), codes->table.end());
    }
    words.load(models + "/words.tsv");

    for (auto [net, name, integer] : {std::make_tuple(&reader_, "reader", integer_yomi), std::make_tuple(&accent_, "accent", integer_yomi), std::make_tuple(&encoder_, "encoder", integer_voice),
                                      std::make_tuple(&prosody_, "prosody", integer_voice), std::make_tuple(&acoustic_, "acoustic", integer_voice)}) {
        net->opt.num_threads = threads;
        net->opt.use_int8_inference = integer;              // false なら、int8 の重みに小数の入力を掛ける
        net->opt.use_local_pool_allocator = false;          // 作業領域を抱え込まず、使い終わるたびに返す
        net->opt.use_fp16_storage = net->opt.use_fp16_packed = net->opt.use_fp16_arithmetic = false;
        std::string path = models + "/" + name;
        check(net->load_param((path + ".param").c_str()), name);
        check(net->load_model((path + ".bin").c_str()), name);
    }
}

Layer1 ChibiTTS::read(const std::u32string &sentence, std::u32string *reading) const {
    std::u32string text = words.substitute(normalize(sentence));
    if (text.size() > MAX_CHARS) throw TooLong("文字が多すぎる");
    if (text.empty()) throw NothingToRead("空の文");
    std::vector<int> ids;
    for (char32_t c : text) ids.push_back(chars_(std::u32string(1, c)));
    auto out = run(reader_, {{"chars", ints(ids)}, {"position", positions((int)ids.size())}}, {"memory", "kana"});
    std::u32string kana;
    int previous = 0;
    for (int token : argmax(out[1])) {      // CTC: 空白と繰り返しを除く
        if (token && token != previous) kana += tokens_[token];
        previous = token;
    }
    auto moras = split_moras(kana);
    if (moras.empty()) throw NothingToRead("読むかなが無い");
    if (moras.size() > MAX_MORAS) throw TooLong("モーラが多すぎる");
    ids.clear();
    for (auto &m : moras) ids.push_back(moras_(m));
    auto heads = run(accent_, {{"moras", ints(ids)}, {"position", positions((int)ids.size())}, {"memory", out[0]}}, {"fall", "boundary", "long"});
    auto fall = argmax(heads[0]), boundary = argmax(heads[1]), longs = argmax(heads[2]);
    std::u32string marked;
    for (size_t i = 0; i < moras.size(); i++) {
        marked += moras[i];
        if (fall[i]) marked += U'\'';
        if (i + 1 < moras.size() && boundary[i]) marked += boundaries_[boundary[i]];
    }
    if (reading) *reading = marked;
    return layer1(text, marked, std::vector<bool>(longs.begin(), longs.end()));
}

void ChibiTTS::synthesize(const Layer1 &x, const Options &o, const Sink &sink) const {
    if (!(o.speed >= 0.25f && o.speed <= 4) || !std::isfinite(o.pitch_shift) || !(o.pitch_range >= 0 && o.pitch_range <= 3))
        throw std::invalid_argument("speed は 0.25〜4、pitch_shift は有限、pitch_range は 0〜3");
    auto found = std::find(voices_.begin(), voices_.end(), o.voice);
    if (found == voices_.end()) throw std::invalid_argument("声が無い: " + o.voice);
    const int voice = found - voices_.begin();
    auto symbols = devoice(x);
    const int n = symbols.size();
    if (n > MAX_TOKENS) throw TooLong("音素が多すぎる");

    ncnn::Mat cos, sin;
    rotary(n, cos, sin);
    auto out = run(encoder_, {{"tokens", ints({symbols.begin(), symbols.end()})}, {"stress", ints({x.pitch.begin(), x.pitch.end()})}, {"voice", ints({voice})}, {"cos", cos}, {"sin", sin}},
                   {"hidden", "duration"});

    // 長さ。音素と文頭・文末は必ず 1 フレーム以上、ポーズ類は「ある」と予測されたときだけ
    std::vector<int> length(n);
    int frames = 0;
    for (int i = 0; i < n; i++) {
        const float *p = out[1].row(i);
        if (is_phone(symbols[i]) || is_edge(symbols[i]) || p[1] > 0)
            length[i] = std::max((int)std::nearbyint(std::expm1(std::min(std::max(p[0], 0.f), std::log1p(400.f))) / o.speed), 1);
        frames += length[i];
    }
    if (frames > MAX_FRAMES) throw TooLong("フレームが多すぎる");

    // フレームに展開し、音素の中での位置を添える
    ncnn::Mat hidden(out[0].w, frames), offset(3, frames);
    std::vector<bool> vowel(frames);
    for (int i = 0, t = 0; i < n; i++)
        for (int j = 0; j < length[i]; j++, t++) {
            std::copy(out[0].row(i), out[0].row(i) + hidden.w, hidden.row(t));
            float at = (j + 0.5f) / length[i], *p = offset.row(t);
            p[0] = at, p[1] = 1 - at, p[2] = std::log1p((float)length[i]) / 4;
            vowel[t] = is_vowel(symbols[i]);
        }
    out.clear();
    rotary(frames, cos, sin);
    out = run(prosody_, {{"frames", std::move(hidden)}, {"offset", offset}, {"voice", ints({voice})}, {"cos", cos}, {"sin", sin}}, {"hidden", "prosody"});

    // 韻律: 母音はいつも有声。抑揚は有声のフレームの平均のまわりで伸び縮みさせる
    std::vector<float> f0(frames);
    double sum = 0;      // 単精度で順に足すと、誤差が F0 のずれ（= 位相のずれ）になって積もる
    int count = 0;
    for (int t = 0; t < frames; t++) {
        const float *p = out[1].row(t);
        if (vowel[t] || p[1] > 0) sum += p[0], count++;
    }
    float mean = (float)(sum / std::max(count, 1));
    for (int t = 0; t < frames; t++) {
        float *p = out[1].row(t);
        float pitch = mean + (p[0] - mean) * o.pitch_range;
        f0[t] = std::min(std::max(F0_REFERENCE * std::exp(pitch + o.pitch_shift), F0_MIN), F0_MAX);
        p[0] = std::min(std::max(pitch, -2.f), 1.8f);
        p[1] = vowel[t] || p[1] > 0;
        p[2] = std::min(std::max(p[2], -4.5f), 3.f);
    }
    {
        auto in = std::move(out);
        out = run(acoustic_, {{"hidden", std::move(in[0])}, {"condition", std::move(in[1])}, {"cos", cos}, {"sin", sin}}, {"harmonic", "noise"});
    }

    // 文頭と文末の無音区間を消す（各区間の 1/4 が無音、次の 1/4 が余弦の立ち上がり）
    const float lead = is_edge(symbols[0]) ? length[0] * HOP / 4.f : 0, trail = is_edge(symbols[n - 1]) ? length[n - 1] * HOP / 4.f : 0;
    const int64_t samples = (int64_t)frames * HOP;
    int64_t at = 0;
    std::vector<float> wave;
    vocode(f0.data(), out[0], out[1], frames, o.seed, phase_noise_[voice], [&](const float *block, int size) {
        wave.assign(block, block + size);
        for (int i = 0; i < size; i++, at++) {
            if (lead && at < 2 * lead) wave[i] *= rise((at - lead) / lead);
            if (trail && at >= samples - 2 * trail) wave[i] *= rise((samples - trail - at) / trail);
        }
        sink(wave.data(), size);
    });
}

void ChibiTTS::speak_stream(const std::string &text, const Options &o, const Sink &sink) const {
    auto pieces = sentences(finished(decode(text)));
    std::reverse(pieces.begin(), pieces.end());
    Options one = o;      // n 番目の文の seed は seed + n
    int count = 0;
    while (!pieces.empty()) {
        std::u32string piece = pieces.back();
        pieces.pop_back();
        try {
            synthesize(read(piece), one, sink);
        } catch (const NothingToRead &) {
            continue;
        } catch (const TooLong &) {
            auto parts = shorter(piece);
            if (parts.empty()) throw;
            pieces.insert(pieces.end(), parts.rbegin(), parts.rend());
            continue;
        }
        one.seed++;
        count++;
    }
    if (!count) throw NothingToRead("読める文がない");
}

std::vector<float> ChibiTTS::speak(const std::string &text, const Options &o) const {
    std::vector<float> wave;
    speak_stream(text, o, [&](const float *block, int size) { wave.insert(wave.end(), block, block + size); });
    float loudest = 0;
    for (float v : wave) loudest = std::max(loudest, std::fabs(v));
    if (loudest > PEAK)
        for (float &v : wave) v *= PEAK / loudest;
    return wave;
}

}  // namespace chibi
