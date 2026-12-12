// buta-ppo/src/compat/scouting_report.hpp
// The scouting report: running statistics of how the other team plays, appended to goofball's obs
// (compat::Config::scouting_obs), so the policy and critic can adapt to an opponent's style: an aerial bot, a
// demo/bump bot, one that sits back, one that dribbles. Every float is from the opponents' play alone, the same in a
// left-right mirrored game, and roughly 0 to 1.
//
// Header-only with no dependencies, so the exported RLBot bot (goofball_rlbot) builds the exact same report from its
// packets. Both feed it the same per-car fields; bumps and demos are inferred from the cars' motion in both, since RLBot's
// packet has no bump events.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace buta_ppo::compat::scouting {

inline constexpr size_t REPORT_SIZE = 16;
inline constexpr size_t MAX_CARS = 8;
// The report's memory: each moment's weight halves in about 31 s (e^-1 at 45 s), so it follows an opponent through a
// match and forgets an old one in a minute or two.
inline constexpr double TAU_SECONDS = 45.0;
// The floats' names, in order, for logging.
inline constexpr std::array<const char*, 16> FEATURE_NAMES = {
    "Air", "High Air", "Wall", "Speed", "Supersonic", "Boost", "Boosting", "Ball Distance", "Depth", "Dribble",
    "Touch Rate", "Touch Height", "Aerial Touch Share", "Bump Rate", "Demo Rate", "Seen",
};

/**
 * @brief One car in one packet (or physics tick).
 */
struct Car {
    int team = 0; // 0 blue, 1 orange
    float pos[3] = {};
    float vel[3] = {};
    float boost = 0.0f; // 0 to 100
    bool on_ground = false;
    bool demoed = false;
    bool touched = false; // Touched the ball since the last update.
};

/**
 * @brief The report on both teams, updated every packet. `write` gives a car the report on the other team.
 */
class ScoutingReport {
public:
    void reset() { *this = ScoutingReport{}; }

    /**
     * @param dt Seconds since the last update (1/120 a physics tick).
     */
    void update(const Car* cars, size_t count, const float ball_pos[3], double dt) {
        if (count > MAX_CARS || dt <= 0.0) return;
        const double decay = std::exp(-dt / TAU_SECONDS);
        for (Team& t : teams_) t.decay(decay);

        for (int team = 0; team < 2; team++) {
            Team& t = teams_[team];
            std::array<double, STATE_FEATURES> sums{};
            int live = 0;
            double touches = 0.0, touch_height = 0.0, aerial_touches = 0.0, bumps = 0.0, demos = 0.0;
            for (size_t c = 0; c < count; c++) {
                const Car& car = cars[c];
                if (car.team == team) {
                    if (car.demoed) continue;
                    live++;
                    const double speed = norm(car.vel);
                    const double z = car.pos[2];
                    const double dx = ball_pos[0] - car.pos[0], dy = ball_pos[1] - car.pos[1];
                    const double dz = ball_pos[2] - car.pos[2];
                    const double ball_dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double own_goal_dist = team == 0 ? car.pos[1] + 5120.0 : 5120.0 - car.pos[1];
                    const bool boosting = has_prev_[c] && prev_[c].boost - car.boost > 0.01f;
                    const bool dribbling = car.on_ground && std::sqrt(dx * dx + dy * dy) < 140.0 && dz > 100.0 && dz < 260.0;
                    sums[AIR] += !car.on_ground && z > 150.0;
                    sums[HIGH_AIR] += z > 600.0;
                    sums[WALL] += car.on_ground && z > 250.0;
                    sums[SPEED] += speed / 2300.0;
                    sums[SUPERSONIC] += speed > 2200.0;
                    sums[BOOST] += car.boost / 100.0;
                    sums[BOOSTING] += boosting;
                    sums[BALL_DIST] += ball_dist / 6000.0;
                    sums[DEPTH] += own_goal_dist / 10240.0;
                    sums[DRIBBLE] += dribbling;
                    if (car.touched) {
                        touches += 1.0;
                        touch_height += ball_pos[2] / 1500.0;
                        aerial_touches += ball_pos[2] > 300.0;
                    }
                } else if (has_prev_[c]) {
                    // A bump or demo on this car by `team`: a car of `team` close to it as it's knocked or blown up.
                    const double near = nearest(cars, count, team, car.pos);
                    if (car.demoed && !prev_[c].demoed && near < 400.0) {
                        demos += 1.0;
                    } else if (!car.demoed && !prev_[c].demoed && near < 220.0) {
                        const double dv[3] = {car.vel[0] - prev_[c].vel[0], car.vel[1] - prev_[c].vel[1],
                                              car.vel[2] - prev_[c].vel[2]};
                        if (std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]) > 500.0) bumps += 1.0;
                    }
                }
            }
            if (live > 0) {
                for (size_t f = 0; f < STATE_FEATURES; f++) t.state[f] += sums[f] / live;
                t.state_weight += 1.0;
            }
            t.time += dt;
            t.elapsed += dt;
            t.touches += touches;
            t.touch_height += touch_height;
            t.aerial_touches += aerial_touches;
            t.bumps += bumps;
            t.demos += demos;
        }
        for (size_t c = 0; c < count; c++) {
            prev_[c] = cars[c];
            has_prev_[c] = true;
        }
        for (size_t c = count; c < MAX_CARS; c++) has_prev_[c] = false;
    }

    /**
     * @brief Writes the `REPORT_SIZE` floats on the team that isn't `team`.
     */
    void write(int team, float* out) const {
        const Team& t = teams_[team == 0 ? 1 : 0];
        for (size_t f = 0; f < STATE_FEATURES; f++) {
            out[f] = t.state_weight > 0.0 ? static_cast<float>(t.state[f] / t.state_weight) : 0.0f;
        }
        const double seconds = t.time;
        out[STATE_FEATURES + 0] = seconds > 0.0 ? static_cast<float>(t.touches / seconds / 5.0) : 0.0f; // Contact ticks, per 5 a second
        out[STATE_FEATURES + 1] = t.touches > 0.0 ? static_cast<float>(t.touch_height / t.touches) : 0.0f;
        out[STATE_FEATURES + 2] = t.touches > 0.0 ? static_cast<float>(t.aerial_touches / t.touches) : 0.0f;
        out[STATE_FEATURES + 3] = seconds > 0.0 ? static_cast<float>(t.bumps / seconds * 60.0 / 6.0) : 0.0f; // Per 10 s
        out[STATE_FEATURES + 4] = seconds > 0.0 ? static_cast<float>(t.demos / seconds * 60.0 / 3.0) : 0.0f; // Per 20 s
        // How much the report has seen: 0 at the start of a match, near 1 after a couple of minutes.
        out[STATE_FEATURES + 5] = static_cast<float>(1.0 - std::exp(-t.elapsed / TAU_SECONDS));
    }

private:
    enum StateFeature : size_t {
        AIR, HIGH_AIR, WALL, SPEED, SUPERSONIC, BOOST, BOOSTING, BALL_DIST, DEPTH, DRIBBLE, STATE_FEATURES
    };
    static_assert(STATE_FEATURES + 6 == REPORT_SIZE);

    // Exponentially forgetting sums: each average is a sum over its weight, both decayed alike.
    struct Team {
        std::array<double, STATE_FEATURES> state{};
        double state_weight = 0.0;
        double time = 0.0;
        double touches = 0.0, touch_height = 0.0, aerial_touches = 0.0, bumps = 0.0, demos = 0.0;
        double elapsed = 0.0; // Undecayed, for the confidence.
        void decay(double d) {
            for (double& s : state) s *= d;
            state_weight *= d;
            time *= d;
            touches *= d;
            touch_height *= d;
            aerial_touches *= d;
            bumps *= d;
            demos *= d;
        }
    };

    static double norm(const float* v) { return std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + double(v[2]) * v[2]); }

    static double nearest(const Car* cars, size_t count, int team, const float* pos) {
        double best = 1e9;
        for (size_t c = 0; c < count; c++) {
            if (cars[c].team != team || cars[c].demoed) continue;
            const double dx = cars[c].pos[0] - pos[0], dy = cars[c].pos[1] - pos[1], dz = cars[c].pos[2] - pos[2];
            best = std::fmin(best, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        return best;
    }

    std::array<Team, 2> teams_{};
    std::array<Car, MAX_CARS> prev_{};
    std::array<bool, MAX_CARS> has_prev_{};

};

} // namespace buta_ppo::compat::scouting
