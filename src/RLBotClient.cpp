#include "RLBotClient.h"
#include "GoofballScouting.h"
#include "QuickChatSound.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using namespace RLGC;

namespace
{
    Vec ToVec(const rlbot::flat::Vector3 rlbotVec) {
        return Vec(rlbotVec.x(), rlbotVec.y(), rlbotVec.z());
    }

    PhysState ToPhysObj(const rlbot::flat::Physics* phys) {
        PhysState obj = {};
        obj.pos = ToVec(phys->location());

        Angle ang = Angle(phys->rotation().yaw(), phys->rotation().pitch(), phys->rotation().roll());
        obj.rotMat = ang.ToRotMat();

        obj.vel = ToVec(phys->velocity());
        obj.angVel = ToVec(phys->angular_velocity());
        return obj;
    }

    Player ToPlayer(const rlbot::flat::PlayerInfo* playerInfo, float dtSec, PlayerTimingState& timing)
    {
        Player pd = {};

        static_cast<PhysState&>(pd) = ToPhysObj(playerInfo->physics());

        pd.carId = playerInfo->player_id();
        pd.team = (Team)playerInfo->team();

        pd.boost = playerInfo->boost();

        pd.isOnGround = (playerInfo->air_state() == rlbot::flat::AirState::OnGround);
        pd.hasJumped = playerInfo->has_jumped();
        pd.hasDoubleJumped = playerInfo->has_double_jumped();
        pd.hasFlipped = playerInfo->has_dodged();
        pd.isDemoed = playerInfo->demolished_timeout() >= 0.f;

        // The packet has no world contact, so as buta's action mask does in training: a car in the air near the
        // ground with its roof pointing down is turtled, which lets it jump (RocketSim auto-flips it back).
        if (!pd.isOnGround && pd.rotMat.up.z < -0.2f && pd.pos.z < 50.f) {
            pd.worldContact.hasContact = true;
            pd.worldContact.contactNormal = Vec(0, 0, 1);
        }

        // Approximate airtime timers (used for HasFlipOrJump behavior)
        if (pd.isOnGround) {
            timing.airTime = 0.f;
            timing.airTimeSinceJump = 0.f;
        }
        else {
            timing.airTime += dtSec;

            timing.airTimeSinceJump = pd.hasJumped ? timing.airTime : 0.f;
        }

        pd.airTime = timing.airTime;
        pd.airTimeSinceJump = timing.airTimeSinceJump;

        return pd;
    }

    GameState ToGameState(rlbot::flat::GamePacket const* packet, float dtSec, std::vector<PlayerTimingState>& playerTiming,
        const std::vector<int>& padIndices) {
        GameState gs = {};

        auto players = packet->players();
        if (players) {
            const int n = (int)players->size();
            if ((int)playerTiming.size() < n)
                playerTiming.resize(n);

            gs.players.reserve(n);
            for (int i = 0; i < n; i++) {
                gs.players.push_back(ToPlayer(players->Get(i), dtSec, playerTiming[i]));
            }
        }

        static_cast<PhysState&>(gs.ball) = ToPhysObj(packet->balls()->Get(0)->physics());

        auto boostPadStates = packet->boost_pads();
        if (boostPadStates->size() != CommonValues::BOOST_LOCATIONS_AMOUNT || padIndices.size() != boostPadStates->size()) {
            if (boostPadStates->size() != CommonValues::BOOST_LOCATIONS_AMOUNT && rand() % 20 == 0) { // Don't spam-log as that will lag the bot
                RG_LOG(
                    "RLBotClient ToGameState(): Bad boost pad amount, expected "
                    << CommonValues::BOOST_LOCATIONS_AMOUNT << " but got " << boostPadStates->size()
                );
            }

            // Just set all boost pads to on
            std::fill(gs.boostPads.begin(), gs.boostPads.end(), 1);
        }
        else {
            for (int j = 0; j < CommonValues::BOOST_LOCATIONS_AMOUNT; j++) {
                const int i = padIndices[j];
                gs.boostPads[i] = boostPadStates->Get(j)->is_active();
                gs.boostPadsInv[CommonValues::BOOST_LOCATIONS_AMOUNT - i - 1] = gs.boostPads[i];

                gs.boostPadTimers[i] = boostPadStates->Get(j)->timer();
                gs.boostPadTimersInv[CommonValues::BOOST_LOCATIONS_AMOUNT - i - 1] = gs.boostPadTimers[i];
            }
        }

        return gs;
    }
} // anonymous namespace

// Feeds the process's scouting report once per packet frame, during play only (training's episodes have no countdown,
// goal replay or pause). A new match (the game clock going back, or a different car count) starts it over.
static void UpdateScouting(rlbot::flat::GamePacket const* packet, const GameState& gs) {
    namespace sc = buta_ppo::compat::scouting;
    auto& s = GoofballScouting::Get();
    std::lock_guard lock(s.mutex);
    const unsigned frame = packet->match_info()->frame_num();
    if (s.started && frame == s.lastFrame) return; // Another bot in this process already fed this packet.
    const bool newMatch = !s.started || frame < s.lastFrame || (int)gs.players.size() != s.carCount;
    const unsigned elapsedFrames = s.started && !newMatch ? frame - s.lastFrame : 0;
    if (newMatch) {
        s.report.reset();
        s.matchId++;
        s.liveSeconds = 0.0;
        s.matchLength = 0.f;
        s.carCount = (int)gs.players.size();
        std::fill(std::begin(s.lastTouch), std::end(s.lastTouch), -1.f);
    }
    s.started = true;
    s.lastFrame = frame;

    const auto phase = packet->match_info()->match_phase();
    const bool live = phase == rlbot::flat::MatchPhase::Active || phase == rlbot::flat::MatchPhase::Kickoff;
    auto players = packet->players();
    const size_t count = std::min<size_t>(gs.players.size(), sc::MAX_CARS);
    sc::Car cars[sc::MAX_CARS] = {};
    for (size_t i = 0; i < count; i++) {
        const Player& p = gs.players[i];
        sc::Car& c = cars[i];
        c.team = p.team == Team::ORANGE ? 1 : 0;
        c.pos[0] = p.pos.x; c.pos[1] = p.pos.y; c.pos[2] = p.pos.z;
        c.vel[0] = p.vel.x; c.vel[1] = p.vel.y; c.vel[2] = p.vel.z;
        c.boost = p.boost;
        c.on_ground = p.isOnGround;
        c.demoed = p.isDemoed;
        const auto* touch = players ? players->Get((int)i)->latest_touch() : nullptr;
        const float touchTime = touch ? touch->game_seconds() : -1.f;
        // A new touch: its time changed since the last packet. The first packet of a match only takes note.
        c.touched = !newMatch && touchTime >= 0.f && touchTime != s.lastTouch[i];
        s.lastTouch[i] = touchTime;
    }
    if (!packet->match_info()->is_unlimited_time() && !packet->match_info()->is_overtime()) {
        s.matchLength = std::max(s.matchLength, packet->match_info()->game_time_remaining());
    }
    if (!live || elapsedFrames == 0) return;
    s.liveSeconds += elapsedFrames / 120.0;
    const float ball[3] = {gs.ball.pos.x, gs.ball.pos.y, gs.ball.pos.z};
    s.report.update(cars, count, ball, elapsedFrames / 120.0);
}

// The halfway chat: once a match, at half time on the clock (2:30 of a 5 minute game; 150 s of play in an unlimited
// one), the bot tells the other team what stood out in its scouting report, as a quick chat: "Goofball: I understand your
// playstyle now. Adapting to your dribbles." It's drawn on screen like the game's chat feed with the quick chat sound
// (quick_chat.mp3 next to the exe), and fades out after 6 s (RenderChat). RLBot only shows it with rendering on.
// Only a habit well past these levels counts, and if none does it says nothing. The levels are set from what
// `--check-ripple` showed (Ripple dribbles at 0.106 and demos at 0.47, Nexto 0.010 and 0) and are rough for bumps and
// aerials; raise one if its line comes too easily.
namespace {
struct Habit {
    int feature;      // Index in the scouting report.
    float level;      // The report value that counts as standing out.
    const char* word; // "... Adapting to your <word>."
};
constexpr Habit HABITS[] = {
    {9, 0.05f, "dribbles"},  // Share of the time dribbling.
    {14, 0.25f, "demos"},   // Demos per 20 s: one every 80 s.
    {13, 0.35f, "bumps"},   // Bumps per 10 s: one every 30 s.
    {12, 0.35f, "air dribbles"},  // Share of touches above 300 uu.
};
constexpr float HALFWAY_UNLIMITED_SECONDS = 150.f;
constexpr float MIN_SEEN = 0.9f; // About 100 s of play watched.

// How the chat shows, like the game's feed: in at once, held, then faded out, in seconds (real time, so a goal replay
// doesn't stretch it).
constexpr double CHAT_HOLD_SECONDS = 6.0;
constexpr double CHAT_FADE_SECONDS = 0.5;
// The text's scale, and a character's width at it as a share of the screen's width (a guess: RLBot can't measure
// text). Raise the width if the message overlaps the name, lower it if there's a gap.
constexpr float CHAT_SCALE = 1.0f;
constexpr float CHAT_CHAR_WIDTH = 0.0058f; // Measured about 10.7 px a character at 1920 wide, plus a little room.
// Lines wrap before this share of the screen's width, which is left of the scoreboard, and step down by this much.
constexpr float CHAT_MAX_X = 0.40f;
constexpr float CHAT_LINE_HEIGHT = 22.f / 1080.f;
constexpr int CHAT_RENDER_GROUP = 4242;
} // namespace

void RLBotBot::MaybeSendHalfwayChat(rlbot::flat::GamePacket const* packet) {
    auto& s = GoofballScouting::Get();
    float report[GoofballScouting::SIZE];
    {
        std::lock_guard lock(s.mutex);
        if (s.matchId != m_chatMatch) {
            m_chatMatch = s.matchId;
            m_chatSent = false;
        }
        if (m_chatSent || indices.empty()) return;
        const auto* info = packet->match_info();
        const bool timed = !info->is_unlimited_time() && s.matchLength > 0.f;
        const bool halfway = timed ? !info->is_overtime() && info->game_time_remaining() <= s.matchLength * 0.5f
                                   : s.liveSeconds >= HALFWAY_UNLIMITED_SECONDS;
        if (!halfway) return;
        m_chatSent = true; // One try a match, whether or not anything stood out.
        s.report.write((int)team, report);
        // The feed's time stamp: the game clock, or the time played in an unlimited match.
        const int seconds = timed ? static_cast<int>(std::ceil(info->game_time_remaining()))
                                  : static_cast<int>(s.liveSeconds);
        char clock[16];
        std::snprintf(clock, sizeof(clock), "[%d:%02d]", seconds / 60, seconds % 60);
        m_chatClock = clock;
    }
    if (report[GoofballScouting::SIZE - 1] < MIN_SEEN) return;

    const Habit* best = nullptr;
    float bestScore = 1.f;
    for (const Habit& habit : HABITS) {
        const float score = report[habit.feature] / habit.level;
        if (score >= bestScore) {
            bestScore = score;
            best = &habit;
        }
    }
    if (!best) return;

    // Said by the first car this bot drives, under its in-game name.
    const unsigned speaker = *std::min_element(indices.begin(), indices.end());
    std::string name = "Goofball";
    if (const auto* players = packet->players(); players && speaker < players->size()) {
        if (const auto* n = players->Get(speaker)->name(); n && n->size() > 0) name = n->str();
    }
    m_chatName = name;
    m_chatMessage = std::string("I understand your playstyle now. Adapting to your ") + best->word + ".";
    m_chatStart = std::chrono::steady_clock::now();
    m_chatShowing = true;
    QuickChatSound::Play();
    std::printf("Team %u halfway chat: %s %s: %s\n", team, m_chatClock.c_str(), m_chatName.c_str(),
                m_chatMessage.c_str());
}

void RLBotBot::RenderChat() {
    if (!m_chatShowing) return;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_chatStart).count();
    if (t >= CHAT_HOLD_SECONDS + CHAT_FADE_SECONDS) {
        clearRenderGroup(CHAT_RENDER_GROUP);
        m_chatShowing = false;
        return;
    }
    const double fade = t < CHAT_HOLD_SECONDS ? 1.0 : 1.0 - (t - CHAT_HOLD_SECONDS) / CHAT_FADE_SECONDS;
    const auto alpha = [&](double a) { return static_cast<uint8_t>(std::lround(a * fade)); };

    // Like the game's chat feed (QUICK_CHAT.cmd previews it): top left, "Name: " in the team's color, the message in
    // white, a hard black drop shadow at 85%, no background. RLBot draws with its own font, not the feed's Arial
    // Narrow, and can't measure text, so the message starts after the name by an estimated width (CHAT_CHAR_WIDTH).
    const float x = 26.f / 1920.f, y = 24.f / 1080.f;
    const float shadowX = 2.f / 1920.f, shadowY = 2.f / 1080.f;
    // "[2:30] Name: message", the time stamp in white as in the feed.
    const std::string clockPart = m_chatClock + " ";
    const std::string namePart = m_chatName + ": ";
    const float nameX = x + CHAT_CHAR_WIDTH * static_cast<float>(clockPart.size());
    const float messageX = nameX + CHAT_CHAR_WIDTH * static_cast<float>(namePart.size());
    const uint8_t r = team == 0 ? 0x3D : 0xFF, g = team == 0 ? 0x9E : 0x8C, b = team == 0 ? 0xFF : 0x24;

    const auto draw = [&](const std::string& text, float px, float py, uint8_t cr, uint8_t cg, uint8_t cb, double a) {
        rlbot::flat::String2DT s;
        s.text = text;
        s.x = px;
        s.y = py;
        s.scale = CHAT_SCALE;
        s.foreground = std::make_unique<rlbot::flat::Color>(cr, cg, cb, alpha(a));
        s.background = std::make_unique<rlbot::flat::Color>(0, 0, 0, 0);
        s.h_align = rlbot::flat::TextHAlign::Left;
        s.v_align = rlbot::flat::TextVAlign::Top;
        rlbot::flat::RenderMessageT message;
        message.variety.Set(std::move(s));
        sendRenderMessage(CHAT_RENDER_GROUP, std::move(message)); // The group's messages replace its last frame's.
    };
    // The message wraps by words so it stays left of the scoreboard: the first line after the name, the rest from the
    // left edge as in the feed.
    std::vector<std::pair<std::string, float>> lines; // Text and x.
    {
        std::string line;
        float lineX = messageX;
        size_t pos = 0;
        while (pos < m_chatMessage.size()) {
            size_t end = m_chatMessage.find(' ', pos);
            if (end == std::string::npos) end = m_chatMessage.size();
            const std::string word = m_chatMessage.substr(pos, end - pos);
            const std::string next = line.empty() ? word : line + " " + word;
            const size_t fits = static_cast<size_t>(std::max(1.f, (CHAT_MAX_X - lineX) / CHAT_CHAR_WIDTH));
            if (!line.empty() && next.size() > fits) {
                lines.emplace_back(line, lineX);
                line = word;
                lineX = x;
            } else {
                line = next;
            }
            pos = end + 1;
        }
        if (!line.empty()) lines.emplace_back(line, lineX);
    }

    draw(clockPart, x + shadowX, y + shadowY, 0, 0, 0, 217);
    draw(namePart, nameX + shadowX, y + shadowY, 0, 0, 0, 217);
    for (size_t i = 0; i < lines.size(); ++i)
        draw(lines[i].first, lines[i].second + shadowX, y + CHAT_LINE_HEIGHT * i + shadowY, 0, 0, 0, 217);
    draw(clockPart, x, y, 255, 255, 255, 255);
    draw(namePart, nameX, y, r, g, b, 255);
    for (size_t i = 0; i < lines.size(); ++i)
        draw(lines[i].first, lines[i].second, y + CHAT_LINE_HEIGHT * i, 255, 255, 255, 255);
}


RLBotBot::RLBotBot(std::unordered_set<unsigned> indices_,
    unsigned const team_,
    std::string name_,
    std::shared_ptr<const SharedBotContext> ctx) noexcept
    : rlbot::Bot(std::move(indices_), team_, std::move(name_))
    , ctx_(std::move(ctx))
{
    std::set<unsigned> sorted(std::begin(indices), std::end(indices));
    for (auto const& index : sorted)
        std::printf("Team %u Index %u: %s created\n", team_, index, name_.c_str());
}

RLBotBot::~RLBotBot() {}

void RLBotBot::initialize(rlbot::flat::ControllableTeamInfo const* controllableTeamInfo_,
    rlbot::flat::FieldInfo const* fieldInfo_,
    rlbot::flat::MatchConfiguration const* matchConfiguration_) noexcept
{
    m_padIndices.clear();
    auto pads = fieldInfo_ ? fieldInfo_->boost_pads() : nullptr;
    if (!pads || pads->size() != CommonValues::BOOST_LOCATIONS_AMOUNT) {
        RG_LOG("RLBotClient: The field doesn't have the standard " << CommonValues::BOOST_LOCATIONS_AMOUNT
            << " boost pads, so all pads are seen as active");
        return;
    }

    // Pair each packet pad with the nearest of goofball's pad locations. Each location must be used once.
    std::vector<int> indices(pads->size(), -1);
    std::array<bool, CommonValues::BOOST_LOCATIONS_AMOUNT> used = {};
    for (int j = 0; j < (int)pads->size(); j++) {
        Vec pos = ToVec(*pads->Get(j)->location());
        float bestDistSq = 200.f * 200.f;
        for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
            Vec delta = CommonValues::BOOST_LOCATIONS[i] - pos;
            float distSq = delta.x * delta.x + delta.y * delta.y;
            if (distSq < bestDistSq) {
                bestDistSq = distSq;
                indices[j] = i;
            }
        }
        if (indices[j] < 0 || used[indices[j]]) {
            RG_LOG("RLBotClient: Boost pad " << j << " doesn't match goofball's pad locations, so all pads are seen as active");
            return;
        }
        used[indices[j]] = true;
    }
    m_padIndices = std::move(indices);
}

void RLBotBot::update(rlbot::flat::GamePacket const* packet,
    rlbot::flat::BallPrediction const* ballPrediction_) noexcept
{
    if (!packet || !packet->match_info() || !packet->balls() || packet->balls()->size() == 0) {
        return;
    }

    float curTime = packet->match_info()->seconds_elapsed();
    float deltaTime = curTime - prevTime;
    prevTime = curTime;

    int ticksElapsed = roundf(deltaTime * 120);
    ticks += ticksElapsed;

    GameState gs = ToGameState(packet, deltaTime, m_playerTiming, m_padIndices);
    UpdateScouting(packet, gs);
    MaybeSendHalfwayChat(packet);
    RenderChat();

    // The model for this match's team sizes. Demoed cars still count, since they're still in the match.
    int blue = 0, orange = 0;
    for (const auto& player : gs.players)
        (player.team == Team::BLUE ? blue : orange)++;
    GGL::InferUnit& inferUnit = ctx_->UnitFor(blue, orange);
    if (const int mode = SharedBotContext::ModeFor(blue, orange); mode != m_mode) {
        m_mode = mode;
        std::printf("%dv%d match: playing with the %dv%d model\n", blue, orange, mode, mode);
    }

    // The rollout search, when the package has the critic and RocketSim's meshes: the tracker follows every packet.
    const bool search = inferUnit.valueModel && GoofballSearch::SimReady();
    std::vector<Action> inputs; // Every car's last inputs from the packet, as actions.
    if (search) {
        const auto* players = packet->players();
        inputs.resize(gs.players.size());
        std::vector<CarControls> controls(gs.players.size());
        for (size_t i = 0; players && i < inputs.size() && i < players->size(); i++) {
            const auto* in = players->Get((int)i)->last_input();
            if (!in) continue;
            Action& a = inputs[i];
            a.throttle = in->throttle();
            a.steer = in->steer();
            a.pitch = in->pitch();
            a.yaw = in->yaw();
            a.roll = in->roll();
            a.jump = in->jump() ? 1.f : 0.f;
            a.boost = in->boost() ? 1.f : 0.f;
            a.handbrake = in->handbrake() ? 1.f : 0.f;
            CarControls& c = controls[i];
            c.throttle = a.throttle;
            c.steer = a.steer;
            c.pitch = a.pitch;
            c.yaw = a.yaw;
            c.roll = a.roll;
            c.jump = in->jump();
            c.boost = in->boost();
            c.handbrake = in->handbrake();
        }
        const auto phase = packet->match_info()->match_phase();
        const bool live = phase == rlbot::flat::MatchPhase::Active || phase == rlbot::flat::MatchPhase::Kickoff;
        m_tracker.Update(gs, controls, ticksElapsed, live);
    }

    for (auto const& index : this->indices)
    {
        auto& st = m_botState[index];
        if (!st.initialized) {
            st.initialized = true;

            st.action = RLGC::Action{};
            st.controls = RLGC::Action{};
        }

        auto& localPlayer = gs.players[index];
        localPlayer.prevAction = st.controls;
        // A tap jump is a jump in the obs, as in buta's training.
        localPlayer.prevAction.jump = std::min(localPlayer.prevAction.jump, 1.0f);

        if (updateAction) {
            // Kickoffs are played plain, until the ball is first touched: the policy's kickoff is a timed sequence that the
            // search's late actions and noisy rollouts only spoil (in game the search kicked off much worse).
            const bool kickoff = std::abs(gs.ball.pos.x) < 1.f && std::abs(gs.ball.pos.y) < 1.f &&
                gs.ball.vel.LengthSq() < 1.f;
            if (search && m_tracker.Ready() && !kickoff) {
                // The controls in effect now: this bot's own actions for its cars, the packet's for the others.
                std::vector<Action> current = inputs;
                for (auto const& own : this->indices)
                    if (own < current.size() && m_botState[own].initialized) current[own] = m_botState[own].controls;
                st.action = m_search.Choose(inferUnit, m_tracker, gs, (int)index, current,
                    ctx_->actionDelays[m_mode - 1], ctx_->params.tickSkip);
            }
            else {
                st.action = inferUnit.InferAction(localPlayer, gs, true);
            }
            st.freshAction = true;
        }

        if (ticks >= ctx_->actionDelays[m_mode - 1] || ticks == -1) {
            // Apply new action
            st.controls = st.action;
            if (st.freshAction) {
                st.freshAction = false;
                st.tapJumpNow = GoofballTapAction::IsTap(st.controls);
            }
        }

        const auto& c = st.controls;
        bool jump = c.jump > 0.5f;
        if (GoofballTapAction::IsTap(c)) {
            jump = st.tapJumpNow;
            st.tapJumpNow = false;
        }
        setOutput(index, {
            c.throttle,
            c.steer,
            c.pitch,
            c.yaw,
            c.roll,
            jump,
            c.boost > 0.5f,
            c.handbrake > 0.5f,
            false,
            });
    }

    if (updateAction) {
        updateAction = false;
        if (m_search.decisions > 0 && m_search.decisions % 9000 == 0) { // About every 10 minutes of play.
            std::printf("Rollout search changed %.1f%% of %lld decisions, last %.1f ms, playing %d ticks ahead; "
                "tracker snapped %lld times in %lld packets\n",
                100.0 * m_search.changed / m_search.decisions, m_search.decisions, m_search.lastMs,
                m_search.DelayTicks(), m_tracker.snaps, m_tracker.followed);
        }
    }

    if (ticks >= ctx_->params.tickSkip || ticks == -1) {
        // Trigger action update next tick
        ticks = 0;
        updateAction = true;
    }
}

