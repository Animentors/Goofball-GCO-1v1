#pragma once

#include <rlbot/Bot.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include "GoofballTapAction.h"
#include "GoofballSearch.h"
#include "GoofballTracker.h"
#include <GigaLearnCPP/InferUnit.h>

#include <algorithm>
#include <chrono>
#include <array>

namespace GGL { class InferUnit; }

struct RLBotParams {
    int tickSkip;
    int actionDelay;
};

struct SharedBotContext {
    // DefaultObsPadded(3) (165 floats) and buta's advanced obs (225); each model plays with the one its input size
    // matches. Kept alive here, since the InferUnits only point at them.
    std::shared_ptr<RLGC::ObsBuilder> obs;
    std::shared_ptr<RLGC::ObsBuilder> advancedObs;
    std::shared_ptr<RLGC::ObsBuilder> landingObs; // The advanced obs plus the 2 landing floats (227).
    std::shared_ptr<RLGC::ObsBuilder> scoutingObs; // Those plus the scouting report on the other team (243).
    std::shared_ptr<RLGC::ActionParser> act;
    std::shared_ptr<RLGC::ActionParser> tapAct; // GoofballTapAction, for a model with 99 outputs.
    // The model for each mode: [0] 1v1, [1] 2v2, [2] 3v3 (models\1v1 and so on). Modes can share one.
    std::array<std::shared_ptr<GGL::InferUnit>, 3> inferUnits;
    // Each mode's model's ticks of a step played with the previous action, from its ACTION_DELAY.txt (7 without one,
    // as every goofball model before buta stored it; GCO runs train with 0).
    std::array<int, 3> actionDelays{7, 7, 7};
    RLBotParams params;

    // Players per team of the model for a match: the team size when both teams are the same size (4v4 and up get
    // 3v3's), else the bigger team's, at least 2, so 1v2 plays the 2v2 model and 2v3 or 1v3 the 3v3 one.
    static int ModeFor(int blue, int orange) {
        if (blue == orange) return std::clamp(blue, 1, 3);
        return std::clamp(std::max(blue, orange), 2, 3);
    }

    GGL::InferUnit& UnitFor(int blue, int orange) const { return *inferUnits[ModeFor(blue, orange) - 1]; }
};

struct PlayerTimingState {
    float airTime = 0.f;
    float airTimeSinceJump = 0.f;
    bool  lastOnGround = true;
};

class RLBotBot : public rlbot::Bot {
public:
    struct PerBotState {
        bool initialized = false;

        // Queued action and current action
        RLGC::Action
            action = {},
            controls = {};
        // Set when `action` was just inferred, cleared once it's applied. A tap jump (GoofballTapAction) presses jump
        // only on the first tick it's applied: `tapJumpNow` is that tick.
        bool freshAction = false;
        bool tapJumpNow = false;

    };


    // Persistent info
    bool updateAction = true;
    int ticks = -1;
    float prevTime = 0;

    RLBotBot() noexcept = delete;
    ~RLBotBot() noexcept override;

    RLBotBot(std::unordered_set<unsigned> indices_,
        unsigned team_,
        std::string name_,
        std::shared_ptr<const SharedBotContext> ctx_) noexcept;

    void initialize(rlbot::flat::ControllableTeamInfo const* controllableTeamInfo_,
        rlbot::flat::FieldInfo const* fieldInfo_,
        rlbot::flat::MatchConfiguration const* matchConfiguration_) noexcept override;

    void update(rlbot::flat::GamePacket const* packet_,
        rlbot::flat::BallPrediction const* ballPrediction_) noexcept override;

private:
    std::shared_ptr<const SharedBotContext> ctx_;
    std::unordered_map<unsigned, PerBotState> m_botState;
    std::vector<PlayerTimingState> m_playerTiming;
    int m_mode = 0; // The mode whose model plays, logged when it changes.
    // The rollout search (GoofballSearch.h) for every car this bot drives, on the game the tracker follows.
    GoofballTracker m_tracker;
    GoofballSearch m_search;

    // The halfway chat (see MaybeSendHalfwayChat in RLBotClient.cpp): the match it was last tried in.
    unsigned m_chatMatch = 0;
    bool m_chatSent = false;
    void MaybeSendHalfwayChat(rlbot::flat::GamePacket const* packet);
    // The chat on screen: its text, when it appeared, and whether it's still showing (RenderChat draws and fades it).
    std::string m_chatClock, m_chatName, m_chatMessage; // "[2:30]", the speaker, the line.
    std::chrono::steady_clock::time_point m_chatStart{};
    bool m_chatShowing = false;
    void RenderChat();


    // For each pad in the packet, its index in CommonValues::BOOST_LOCATIONS (the order goofball was trained with),
    // matched by position. Empty when the field's pads don't match, e.g. on a non-standard map.
    std::vector<int> m_padIndices;
};
