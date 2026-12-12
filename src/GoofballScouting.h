#pragma once

// The scouting report (buta/src/compat/scouting_report.hpp, copied as ScoutingReport.h) for the RLBot bot: one per
// process, fed once per packet during play, the way buta's training envs feed theirs every physics tick. A model trained
// with compat::Config::scouting_obs (243 floats) reads the report on the other team after its 227 obs floats.

#include "ScoutingReport.h"

#include <mutex>

namespace GoofballScouting {

using Report = buta_ppo::compat::scouting::ScoutingReport;
using Car = buta_ppo::compat::scouting::Car;
constexpr int SIZE = static_cast<int>(buta_ppo::compat::scouting::REPORT_SIZE);

struct State {
    std::mutex mutex;
    Report report;
    unsigned lastFrame = 0;
    bool started = false;
    float lastTouch[buta_ppo::compat::scouting::MAX_CARS] = {};
    int carCount = -1;
    unsigned matchId = 0;      // Counts the matches this process has seen, so each bot can tell a new one.
    double liveSeconds = 0.0;  // Seconds of play this match (kickoffs and active play only).
    float matchLength = 0.f;   // The most game time remaining seen this match: the clock it started from.
};

inline State& Get() {
    static State state;
    return state;
}

} // namespace GoofballScouting
