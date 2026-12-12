#pragma once

#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/GameStates/StateUtil.h>
#include "GoofballScouting.h"

#include <algorithm>
#include <cmath>
#include <vector>

// buta's goofball obs with compat::Config::advanced_obs (buta/src/compat/goofball.cpp, build_obs): DefaultObsPadded(3)
// with GigaLearn AdvancedObs' other 10 floats after each car's 19: its angular velocity in its own frame (x 1/3), the
// ball's offset from it in its frame (x 1/5000), the ball's velocity relative to it in its frame (x 1/2300), and
// whether it has jumped. 225 floats. DefaultObsPadded::BuildObs with the ball passed down, so nothing is shared
// between calls. With `landing` (compat::Config::landing_obs, 227 floats), 2 more at the end about the bot's own car, as
// compat::write_landing_obs: the 8-tick steps until its wheels would reach the floor falling freely, over 16 (0 on the
// ground), and 1 in the air with a dodge left. With `scouting` (compat::Config::scouting_obs, 243 floats), the scouting
// report on the other team after those (GoofballScouting.h).
class GoofballAdvancedObsPadded : public RLGC::DefaultObsPadded {
public:
    explicit GoofballAdvancedObsPadded(bool landing = false, bool scouting = false)
        : DefaultObsPadded(3), landing(landing), scouting(scouting) {}

    RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
        RLGC::FList result = {};
        const bool inv = player.team == Team::ORANGE;

        const auto ball = RLGC::InvertPhys(state.ball, inv);
        auto& pads = state.GetBoostPads(inv);

        result += ball.pos * posCoef;
        result += ball.vel * velCoef;
        result += ball.angVel * angVelCoef;

        for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
            result += player.prevAction[i];

        for (int i = 0; i < RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT; i++)
            result += (float)pads[i];

        AddCar(result, player, inv, state.ball);

        std::vector<RLGC::FList> teammates, opponents;
        for (auto& other : state.players) {
            if (other.carId == player.carId)
                continue;
            RLGC::FList carObs = {};
            AddCar(carObs, other, inv, state.ball);
            ((other.team == player.team) ? teammates : opponents).push_back(carObs);
        }

        // As DefaultObsPadded: zero slots up to 2 teammates and 3 opponents, then both lists shuffled.
        while ((int)teammates.size() < maxPlayers - 1) teammates.push_back(RLGC::FList(CAR_SIZE));
        while ((int)opponents.size() < maxPlayers) opponents.push_back(RLGC::FList(CAR_SIZE));
        std::shuffle(teammates.begin(), teammates.end(), ::Math::GetRandEngine());
        std::shuffle(opponents.begin(), opponents.end(), ::Math::GetRandEngine());

        for (auto& teammate : teammates)
            result += teammate;
        for (auto& opponent : opponents)
            result += opponent;
        if (landing) {
            constexpr float GRAVITY = 650.f, REST_Z = 17.f, STEP_SECONDS = 8.f / 120.f, MAX_STEPS = 16.f;
            float steps = 0.f;
            if (!player.isOnGround) {
                const float drop = std::max(player.pos.z - REST_Z, 0.f);
                const float vz = player.vel.z;
                steps = std::min((vz + std::sqrt(vz * vz + 2.f * GRAVITY * drop)) / GRAVITY / STEP_SECONDS, MAX_STEPS);
            }
            result += steps / MAX_STEPS;
            result += (!player.isOnGround && player.HasFlipOrJump()) ? 1.f : 0.f;
        }
        if (scouting) {
            float report[GoofballScouting::SIZE] = {};
            {
                auto& s = GoofballScouting::Get();
                std::lock_guard lock(s.mutex);
                s.report.write(player.team == Team::ORANGE ? 1 : 0, report);
            }
            for (float x : report) result += x;
        }
        return result;
    }

private:
    bool landing;
    bool scouting;
    static constexpr int CAR_SIZE = 29;

    void AddCar(RLGC::FList& obs, const RLGC::Player& player, bool inv, const RocketSim::BallState& ball) {
        DefaultObs::AddPlayerToObs(obs, player, inv);
        // Dot products don't change when orange's view rotates the field 180 degrees, so these use the raw state.
        obs += player.rotMat.Dot(player.angVel) * (1 / 3.f);
        obs += player.rotMat.Dot(ball.pos - player.pos) * (1 / 5000.f);
        obs += player.rotMat.Dot(ball.vel - player.vel) * (1 / 2300.f);
        obs += player.hasJumped;
    }
};
