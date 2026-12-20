// Author: @nnn112358
// 突き合わせ用の C の窓口（verify.py が ctypes で呼ぶ）。文字列の戻り値は次の呼び出しまで有効。
#include <cstring>

#include "chibi/chibi.h"

#define API extern "C" __attribute__((visibility("default")))
static thread_local std::string text_, error_;
template <class F> static const char *guard(F f) {
    try {
        text_ = f();
        return text_.c_str();
    } catch (const std::exception &e) {
        error_ = e.what();
        return nullptr;
    }
}

API const char *chibi_error() { return error_.c_str(); }
API chibi::ChibiTTS *chibi_open(const char *models, int threads, int integer_yomi, int integer_voice) {
    chibi::ChibiTTS *t = nullptr;
    guard([&] { t = new chibi::ChibiTTS(models, threads, integer_yomi, integer_voice); return ""; });
    return t;
}
API const char *chibi_prepare(chibi::ChibiTTS *t, const char *text) {      // 文に分け、正規化と英単語の置き換えまで
    return guard([&] {
        std::string out;
        for (auto &s : chibi::sentences(chibi::finished(chibi::decode(text)))) out += chibi::encode(s) + "\n" + chibi::encode(t->words.substitute(chibi::normalize(s))) + "\n";
        return out;
    });
}
API const char *chibi_normalize(const char *text) { return guard([&] { return chibi::encode(chibi::normalize(chibi::decode(text))); }); }
API const char *chibi_read(chibi::ChibiTTS *t, const char *text) {      // 読み \t 音素 \t ピッチ \t 無声化した音素
    return guard([&] {
        std::u32string reading;
        auto x = t->read(chibi::decode(text), &reading);
        std::string a, b, c;
        for (int s : x.symbols) a += std::string(a.empty() ? "" : " ") + chibi::symbol_name(s);
        for (int p : x.pitch) b += std::to_string(p);
        for (int s : chibi::devoice(x)) c += std::string(c.empty() ? "" : " ") + chibi::symbol_name(s);
        return chibi::encode(reading) + "\t" + a + "\t" + b + "\t" + c;
    });
}
API long chibi_speak(chibi::ChibiTTS *t, const char *text, const char *voice, float speed, float shift, float range, unsigned seed, float *out, long capacity) {
    long n = -1;
    guard([&] {
        auto w = t->speak(text, {voice, speed, shift, range, seed});
        n = (long)w.size();
        std::memcpy(out, w.data(), std::min(n, capacity) * sizeof(float));
        return "";
    });
    return n;
}
