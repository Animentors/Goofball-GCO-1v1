// The halfway chat's sound: quick_chat.mp3 next to GoofballBot.exe (the export copies goofball_rlbot\assets\ there),
// played through Windows' MCI. Without the file, a short two-note ping made here instead. It plays on the computer the
// bot runs on (the game's, in a local match). Windows only.
#include "QuickChatSound.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace QuickChatSound {

namespace {

std::vector<uint8_t> MakePing() {
    constexpr int RATE = 44100;
    // Two quick notes, the second higher (C6 then G6), each with a fast attack and a soft decay.
    struct Note { double freq, start, length; };
    constexpr Note NOTES[] = {{1046.5, 0.00, 0.11}, {1568.0, 0.08, 0.20}};
    constexpr double TOTAL = 0.30, VOLUME = 0.22;
    const int samples = static_cast<int>(TOTAL * RATE);

    std::vector<int16_t> pcm(samples, 0);
    for (const Note& note : NOTES) {
        const int begin = static_cast<int>(note.start * RATE);
        const int count = static_cast<int>(note.length * RATE);
        for (int i = 0; i < count && begin + i < samples; i++) {
            const double t = static_cast<double>(i) / RATE;
            const double attack = std::fmin(1.0, t / 0.004);
            const double decay = std::exp(-t / (note.length * 0.35));
            // A touch of the octave above for a brighter, chat-like tone.
            const double wave = std::sin(2.0 * 3.14159265358979 * note.freq * t)
                              + 0.25 * std::sin(4.0 * 3.14159265358979 * note.freq * t);
            const double v = pcm[begin + i] + VOLUME * 32767.0 * attack * decay * wave / 1.25;
            pcm[begin + i] = static_cast<int16_t>(std::fmax(-32768.0, std::fmin(32767.0, v)));
        }
    }

    // A 16-bit mono PCM WAV.
    const uint32_t dataBytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    std::vector<uint8_t> wav(44 + dataBytes);
    uint8_t* p = wav.data();
    const auto put32 = [&](uint32_t v) { std::memcpy(p, &v, 4); p += 4; };
    const auto put16 = [&](uint16_t v) { std::memcpy(p, &v, 2); p += 2; };
    const auto tag = [&](const char* s) { std::memcpy(p, s, 4); p += 4; };
    tag("RIFF"); put32(36 + dataBytes); tag("WAVE");
    tag("fmt "); put32(16); put16(1); put16(1); put32(RATE); put32(RATE * 2); put16(2); put16(16);
    tag("data"); put32(dataBytes);
    std::memcpy(p, pcm.data(), dataBytes);
    return wav;
}

// Opens quick_chat.mp3 next to the exe under an MCI alias, once. False when it's missing or won't open.
bool OpenMp3() {
    static const bool opened = [] {
        wchar_t exe[MAX_PATH] = {};
        if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0) return false;
        const std::filesystem::path mp3 = std::filesystem::path(exe).parent_path() / L"quick_chat.mp3";
        if (!std::filesystem::exists(mp3)) return false;
        const std::wstring open = L"open \"" + mp3.wstring() + L"\" type mpegvideo alias goofball_quick_chat";
        return mciSendStringW(open.c_str(), nullptr, 0, nullptr) == 0;
    }();
    return opened;
}

} // namespace

void Play() {
    if (OpenMp3() && mciSendStringW(L"play goofball_quick_chat from 0", nullptr, 0, nullptr) == 0) return;
    static const std::vector<uint8_t> ping = MakePing(); // Kept alive while it plays.
    PlaySoundA(reinterpret_cast<LPCSTR>(ping.data()), nullptr, SND_MEMORY | SND_ASYNC | SND_NODEFAULT);
}

} // namespace QuickChatSound

#else

namespace QuickChatSound {
void Play() {}
} // namespace QuickChatSound

#endif
