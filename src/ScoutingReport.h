#pragma once

// The scouting report is buta's own (buta/src/compat/scouting_report.hpp), so the bot and training can never build it
// differently. Inside the buta repo it's included from there; bob's Docker build only sees goofball_rlbot, so it uses
// the copy in src/vendor, which CMakeLists.txt checks is identical whenever buta's is there.
#if __has_include("../../src/compat/scouting_report.hpp")
#include "../../src/compat/scouting_report.hpp"
#else
#include "vendor/scouting_report.hpp"
#endif
