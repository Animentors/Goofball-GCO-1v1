#include <exception>
#include "GoofballEncoder.h"
#include "RLBotClient.h"
#include "GoofballAdvancedObs.h"

#include <rlbot/BotManager.h>

#include <torch/torch.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <cmath>

namespace
{
    // Helper functions used to read bot.toml
    inline void ltrim(std::string& s) {
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
        s.erase(0, i);
    }
    inline void rtrim(std::string& s) {
        while (!s.empty()) {
            char c = s.back();
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') s.pop_back();
            else break;
        }
    }
    inline void trim(std::string& s) { ltrim(s); rtrim(s); }

    inline bool starts_with(const std::string& s, const char* prefix) {
        const size_t n = std::char_traits<char>::length(prefix);
        return s.size() >= n && s.compare(0, n, prefix) == 0;
    }

    // Reads [settings] agent_id = "..." from bot.toml
    std::optional<std::string> ReadAgentIdFromBotToml(const std::filesystem::path& botTomlPath)
    {
        std::ifstream f(botTomlPath);
        if (!f.is_open())
            return std::nullopt;

        bool inSettings = false;
        std::string line;

        while (std::getline(f, line)) {
            // Strip TOML comments (# ...)
            if (auto hash = line.find('#'); hash != std::string::npos)
                line.erase(hash);

            trim(line);
            if (line.empty()) continue;

            // Section headers
            if (line.front() == '[' && line.back() == ']') {
                inSettings = (line == "[settings]");
                continue;
            }

            if (!inSettings) continue;

            // Look for agent_id = "..."
            // Check key at start after trimming.
            if (starts_with(line, "agent_id")) {
                auto eq = line.find('=');
                if (eq == std::string::npos) continue;

                std::string rhs = line.substr(eq + 1);
                trim(rhs);

                if (rhs.empty()) continue;

                char quote = rhs.front();
                if (quote != '"' && quote != '\'') continue;

                auto endq = rhs.find(quote, 1);
                if (endq == std::string::npos) continue;

                return rhs.substr(1, endq - 1);
            }
        }

        return std::nullopt;
    }

    // The layer sizes stored in an exported model file, so the bot plays any network buta trained. Each Linear's weight
    // is [out, in]; LayerNorm's has one dimension and the activations have none.
    std::vector<int> ReadLayerSizes(const std::filesystem::path& file, bool hasOutputLayer)
    {
        torch::serialize::InputArchive archive;
        archive.load_from(file.string(), torch::kCPU);

        std::vector<int> sizes;
        for (int i = 0;; i++) {
            torch::serialize::InputArchive layer;
            if (!archive.try_read(std::to_string(i), layer)) break;
            torch::Tensor weight;
            if (layer.try_read("weight", weight) && weight.dim() == 2) sizes.push_back(static_cast<int>(weight.size(0)));
        }
        if (hasOutputLayer && !sizes.empty()) sizes.pop_back();
        return sizes;
    }

    // The ticks of each step a model plays with the previous action, from the ACTION_DELAY.txt buta's export writes
    // next to it. A model exported before buta wrote it was trained with 7.
    int ReadActionDelay(const std::filesystem::path& dir, int tickSkip)
    {
        int delay = 7;
        std::ifstream file(dir / "ACTION_DELAY.txt");
        if (file && !(file >> delay)) delay = 7;
        return std::clamp(delay, 0, tickSkip - 1);
    }

    // The output size of an exported policy file's last Linear: its action count, 90 or 99 with the tap jumps.
    int ReadOutputSize(const std::filesystem::path& file)
    {
        torch::serialize::InputArchive archive;
        archive.load_from(file.string(), torch::kCPU);
        int size = 0;
        for (int i = 0;; i++) {
            torch::serialize::InputArchive layer;
            if (!archive.try_read(std::to_string(i), layer)) break;
            torch::Tensor weight;
            if (layer.try_read("weight", weight) && weight.dim() == 2) size = static_cast<int>(weight.size(0));
        }
        return size;
    }

    // The input size of an exported model file's first Linear, its weight being [out, in]: the obs size it was
    // trained on.
    int ReadInputSize(const std::filesystem::path& file)
    {
        torch::serialize::InputArchive archive;
        archive.load_from(file.string(), torch::kCPU);
        for (int i = 0;; i++) {
            torch::serialize::InputArchive layer;
            if (!archive.try_read(std::to_string(i), layer)) break;
            torch::Tensor weight;
            if (layer.try_read("weight", weight) && weight.dim() == 2) return static_cast<int>(weight.size(1));
        }
        return 0;
    }

    std::shared_ptr<const SharedBotContext>& SpawnContext() noexcept
    {
        static std::shared_ptr<const SharedBotContext> ctx;
        return ctx;
    }

    void SetSpawnContext(std::shared_ptr<const SharedBotContext> ctx) noexcept
    {
        SpawnContext() = std::move(ctx);
    }

    std::unique_ptr<rlbot::Bot> SpawnBot(std::unordered_set<unsigned> indices,
        unsigned team,
        std::string name) noexcept
    {
        auto ctx = SpawnContext();
        if (!ctx)
            return {};

        return std::make_unique<RLBotBot>(std::move(indices), team, std::move(name), std::move(ctx));
    }

    // Runs the packaged models on kickoffs without RLBot, so a package whose models, obs size or LibTorch runtime don't
    // match fails here instead of in a match: 1v1, 2v2 and 3v3 with their own models, and uneven teams with the model
    // they get.
    int RunSmokeTest(const SharedBotContext& ctx)
    {
        try {
            constexpr int LAYOUTS[][2] = { {1, 1}, {2, 2}, {3, 3}, {1, 2}, {3, 2}, {1, 3} };
            for (const auto& [blue, orange] : LAYOUTS) {
                RLGC::GameState gs = {};
                gs.ball.pos = Vec(0, 0, RLGC::CommonValues::BALL_RADIUS);
                std::fill(gs.boostPads.begin(), gs.boostPads.end(), 1);
                std::fill(gs.boostPadsInv.begin(), gs.boostPadsInv.end(), 1);

                for (int i = 0; i < blue + orange; i++) {
                    RLGC::Player player = {};
                    player.carId = i + 1;
                    player.team = (i < blue) ? Team::BLUE : Team::ORANGE;
                    const int slot = (i < blue) ? i : i - blue;
                    const int teamSize = (i < blue) ? blue : orange;
                    float side = (player.team == Team::BLUE) ? -1.f : 1.f;
                    player.pos = Vec((slot - (teamSize - 1) * 0.5f) * 2048.f, side * 2560.f, 17.f);
                    player.rotMat = Angle(-side * 1.5707964f, 0, 0).ToRotMat(); // Facing the ball.
                    player.boost = 33.3f;
                    player.isOnGround = true;
                    gs.players.push_back(player);
                }

                const int mode = SharedBotContext::ModeFor(blue, orange);
                for (auto& player : gs.players) {
                    RLGC::Action action = ctx.UnitFor(blue, orange).InferAction(player, gs, true);
                    std::printf("Smoke test %dv%d (%dv%d model), car %u: throttle %.0f steer %.0f jump %.0f boost %.0f\n",
                        blue, orange, mode, mode, player.carId, action.throttle, action.steer, action.jump, action.boost);
                }
                // The rollout search on the same kickoff, when it's on, from a tracker started on it.
                GGL::InferUnit& unit = ctx.UnitFor(blue, orange);
                if (unit.valueModel && GoofballSearch::SimReady()) {
                    GoofballTracker tracker;
                    tracker.Update(gs, std::vector<CarControls>(gs.players.size()), 1, true);
                    GoofballSearch search;
                    const std::vector<RLGC::Action> current(gs.players.size());
                    for (int i = 0; i < (int)gs.players.size(); i++) {
                        const RLGC::Action action = search.Choose(unit, tracker, gs, i, current, ctx.actionDelays[mode - 1],
                            ctx.params.tickSkip);
                        std::printf("Smoke test %dv%d search, car %u: throttle %.0f steer %.0f jump %.0f boost %.0f\n",
                            blue, orange, gs.players[i].carId, action.throttle, action.steer, action.jump, action.boost);
                    }
                    // What a decision costs, with the search and without.
                    constexpr int RUNS = 20;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < RUNS; r++)
                        (void)unit.InferAction(gs.players[0], gs, true);
                    const auto t1 = std::chrono::steady_clock::now();
                    for (int r = 0; r < RUNS; r++)
                        (void)search.Choose(unit, tracker, gs, 0, current, ctx.actionDelays[mode - 1], ctx.params.tickSkip);
                    const auto t2 = std::chrono::steady_clock::now();
                    std::printf("Smoke test %dv%d decision time: %.2f ms plain, %.2f ms with the search (plays %d ticks "
                        "ahead)\n", blue, orange,
                        std::chrono::duration<double, std::milli>(t1 - t0).count() / RUNS,
                        std::chrono::duration<double, std::milli>(t2 - t1).count() / RUNS, search.DelayTicks());
                }
            }
        }
        catch (const std::exception& e) {
            std::fprintf(stderr, "Smoke test failed: %s\n", e.what());
            return EXIT_FAILURE;
        }

        std::printf("Smoke test passed.\n");
        return EXIT_SUCCESS;
    }

    // Checks the tracker against a game it follows: RocketSim plays 1v1 with random inputs, held 8 ticks, and the
    // tracker gets only what a packet shows (bodies rounded to 0.01, whole boost, the jump and flip flags, the inputs),
    // every tick or every other. Prints how often its hidden timers match the game's. Same simulator, so this checks
    // the tracker's own code, not RocketSim against Rocket League.
    int RunTrackerCheck()
    {
        if (!GoofballSearch::SimReady()) {
            std::printf("Tracker check skipped: no collision meshes.\n");
            return EXIT_SUCCESS;
        }
        Arena* truth = Arena::Create(GameMode::SOCCAR);
        std::vector<Car*> cars = { truth->AddCar(Team::BLUE), truth->AddCar(Team::ORANGE) };
        truth->ResetToRandomKickoff(7);
        GoofballTracker tracker;
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> axis(-1.f, 1.f);
        std::bernoulli_distribution press(0.3);
        const auto round2 = [](float v) { return std::round(v * 100.f) / 100.f; };
        long long checked = 0, timers = 0, flags = 0;
        double posErr = 0;
        std::vector<CarControls> inputs(2);
        int tick = 0;
        while (tick < 3600) {
            if (tick % 8 == 0) {
                for (auto& c : inputs) {
                    c.throttle = axis(rng); c.steer = axis(rng); c.pitch = axis(rng); c.yaw = axis(rng); c.roll = axis(rng);
                    c.jump = press(rng); c.boost = press(rng); c.handbrake = press(rng);
                }
            }
            const int step = (tick % 24 == 5) ? 2 : 1; // Now and then a packet skips a frame.
            for (size_t i = 0; i < cars.size(); i++) cars[i]->controls = inputs[i];
            truth->Step(step);
            tick += step;
            if (truth->IsBallScored()) {
                truth->ResetToRandomKickoff((int)tick);
                tracker.Update(RLGC::GameState{}, {}, 0, false);
            }
            RLGC::GameState packet;
            static_cast<PhysState&>(packet.ball) = truth->ball->GetState();
            for (size_t i = 0; i < cars.size(); i++) {
                const CarState cs = cars[i]->GetState();
                RLGC::Player p = {};
                static_cast<PhysState&>(p) = cs;
                p.pos = Vec(round2(cs.pos.x), round2(cs.pos.y), round2(cs.pos.z));
                p.vel = Vec(round2(cs.vel.x), round2(cs.vel.y), round2(cs.vel.z));
                p.boost = std::round(cs.boost);
                p.isOnGround = cs.isOnGround;
                p.hasJumped = cs.hasJumped;
                p.hasDoubleJumped = cs.hasDoubleJumped;
                p.hasFlipped = cs.hasFlipped;
                p.isDemoed = cs.isDemoed;
                p.carId = (uint32_t)i + 1;
                p.team = cars[i]->team;
                packet.players.push_back(p);
            }
            tracker.Update(packet, inputs, step, true);
            if (!tracker.Ready()) continue;
            for (size_t i = 0; i < cars.size(); i++) {
                const CarState t = cars[i]->GetState(), k = tracker.Cars()[i]->GetState();
                checked++;
                posErr += t.pos.Dist(k.pos);
                timers += std::abs(t.jumpTime - k.jumpTime) < 1e-3f && std::abs(t.flipTime - k.flipTime) < 1e-3f &&
                    std::abs(t.boostingTime - k.boostingTime) < 1e-3f && std::abs(t.handbrakeVal - k.handbrakeVal) < 1e-3f &&
                    std::abs(t.airTimeSinceJump - k.airTimeSinceJump) < 1e-3f;
                flags += t.isJumping == k.isJumping && t.isFlipping == k.isFlipping && t.isOnGround == k.isOnGround &&
                    t.isAutoFlipping == k.isAutoFlipping;
            }
        }
        delete truth;
        std::printf("Tracker check: %lld car-packets, timers right %.1f%%, flags right %.1f%%, mean position error %.3f uu, "
            "%lld snaps, %lld restarts\n", checked, 100.0 * timers / std::max(1LL, checked),
            100.0 * flags / std::max(1LL, checked), posErr / std::max(1LL, checked), tracker.snaps, tracker.restarts);
        return EXIT_SUCCESS;
    }

    class RLBotBotManager final : public rlbot::BotManagerBase
    {
    public:
        explicit RLBotBotManager(bool batchHivemind = false) noexcept
            : rlbot::BotManagerBase(batchHivemind, SpawnBot)
        {
        }
    };
} // anonymous namespace


int main(int argc, char** argv)
{
    // Unbuffered, so what it printed survives a crash when RLBot (or a log) captures the output.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // An exception nothing caught: say what it was before the process ends.
    std::set_terminate([] {
        if (auto e = std::current_exception()) {
            try { std::rethrow_exception(e); }
            catch (const std::exception& ex) { std::fprintf(stderr, "Goofball: unhandled exception: %s\n", ex.what()); }
            catch (...) { std::fprintf(stderr, "Goofball: unhandled exception.\n"); }
        }
        std::abort();
    });
    auto ctx = std::make_shared<SharedBotContext>();

    // ------------------------------------------------------------------------
    // Set the following to match the configuration your model was trained with
    // ------------------------------------------------------------------------
    // goofball, as trained in buta's goofball mode (buta/src/main.cpp): DefaultObsPadded(3), or with each car's
    // AdvancedObs values too for runs trained with compat::Config::advanced_obs, DefaultAction, 8 ticks per step with 7
    // of them played with the previous action. The layer sizes and obs are read from each model's files.
    ctx->obs = std::make_shared<RLGC::DefaultObsPadded>(3);
    ctx->advancedObs = std::make_shared<GoofballAdvancedObsPadded>();
    ctx->landingObs = std::make_shared<GoofballAdvancedObsPadded>(true);
    ctx->scoutingObs = std::make_shared<GoofballAdvancedObsPadded>(true, true);
    ctx->act = std::make_shared<RLGC::DefaultAction>();
    ctx->tapAct = std::make_shared<GoofballTapAction>();

    ctx->params.tickSkip = 8;
    ctx->params.actionDelay = ctx->params.tickSkip - 1;

    constexpr int OBS_SIZE = 165;
    constexpr int ADVANCED_OBS_SIZE = 225;
    constexpr int LANDING_OBS_SIZE = 227;
    constexpr int SCOUTING_OBS_SIZE = LANDING_OBS_SIZE + GoofballScouting::SIZE; // 243

    // Shared head config, for a model with a SHARED_HEAD.lt
    GGL::InferPartialModelConfig sharedHeadCfg;
    sharedHeadCfg.addLayerNorm = true;
    sharedHeadCfg.activationType = GGL::ModelActivationType::LEAKY_RELU;
    sharedHeadCfg.addOutputLayer = false; // <- leave this false

    // Policy config
    GGL::InferPartialModelConfig policyCfg;
    policyCfg.addLayerNorm = true;
    policyCfg.activationType = GGL::ModelActivationType::LEAKY_RELU;
    policyCfg.addOutputLayer = true;


    // ------------------------------------------
    // Everything below can usually be left as is
    // ------------------------------------------
    std::filesystem::path exeDir;
    if (!argv[0]) {
        exeDir = std::filesystem::current_path();
    }
    else {
        std::filesystem::path p(argv[0]);
        exeDir = p.parent_path();
    }

    bool useGPU = false;

    // RocketSim, for the rollout search's tracker and copies of the game (collision_meshes next to the exe).
    GoofballSearch::InitSim(exeDir / "collision_meshes");

    auto makeUnit = [&](const std::filesystem::path& dir) {
        // Without a SHARED_HEAD.lt (buta's runs\<mode>_512), the shared config stays empty and the policy reads the obs.
        GGL::InferPartialModelConfig shared;
        if (std::filesystem::exists(dir / "SHARED_HEAD.lt")) {
            shared = sharedHeadCfg;
            shared.layerSizes = ReadLayerSizes(dir / "SHARED_HEAD.lt", false);
        }
        GGL::InferPartialModelConfig policy = policyCfg;
        policy.layerSizes = ReadLayerSizes(dir / "POLICY.lt", true);
        // An attention model (2v2, 3v3 and uneven since 2026-12-12): ENCODER.pt reads the obs, POLICY.lt its output.
        std::shared_ptr<GoofballEncoder> encoder;
        if (std::filesystem::exists(dir / "ENCODER.pt")) {
            encoder = std::make_shared<GoofballEncoder>();
            encoder->Load(dir / "ENCODER.pt"); // A SHARED_HEAD.lt then reads the encoder's output.
        }
        const int obsSize = encoder ? (int)encoder->ObsSize()
            : ReadInputSize(dir / (shared.layerSizes.empty() ? "POLICY.lt" : "SHARED_HEAD.lt"));
        RLGC::ObsBuilder* obs = nullptr;
        if (obsSize == OBS_SIZE) obs = ctx->obs.get();
        else if (obsSize == ADVANCED_OBS_SIZE) obs = ctx->advancedObs.get();
        else if (obsSize == LANDING_OBS_SIZE) obs = ctx->landingObs.get();
        else if (obsSize == SCOUTING_OBS_SIZE) obs = ctx->scoutingObs.get();
        else {
            std::fprintf(stderr, "The model in %s takes %d obs floats; this bot builds %d, %d, %d or %d.\n", dir.string().c_str(),
                obsSize, OBS_SIZE, ADVANCED_OBS_SIZE, LANDING_OBS_SIZE, SCOUTING_OBS_SIZE);
            std::exit(1);
        }
        const int actions = ReadOutputSize(dir / "POLICY.lt");
        RLGC::ActionParser* act = nullptr;
        if (actions == GoofballTapAction::BASE_ACTIONS) act = ctx->act.get();
        else if (actions == GoofballTapAction::BASE_ACTIONS + GoofballTapAction::TAP_JUMPS) act = ctx->tapAct.get();
        else {
            std::fprintf(stderr, "The model in %s has %d actions; this bot plays %d, or %d with the tap jumps.\n",
                dir.string().c_str(), actions, GoofballTapAction::BASE_ACTIONS,
                GoofballTapAction::BASE_ACTIONS + GoofballTapAction::TAP_JUMPS);
            std::exit(1);
        }
        std::printf("%s: %d obs floats (%s), %d actions\n", dir.string().c_str(), obsSize,
            obs == ctx->obs.get() ? "DefaultObsPadded" : obs == ctx->advancedObs.get() ? "advanced"
                : obs == ctx->landingObs.get() ? "advanced + landing" : "advanced + landing + scouting report",
            actions);
        auto unit = std::make_shared<GGL::InferUnit>(obs, obsSize, act, shared, policy, dir, useGPU,
            encoder ? (int)encoder->OutSize() : 0);
        if (encoder) {
            unit->encoder = [encoder](const torch::Tensor& x) { return encoder->Forward(x); };
            std::printf("%s: attention model, d_model %lld, %lld heads\n", dir.string().c_str(),
                (long long)encoder->dModel, (long long)encoder->heads);
        }
        // The critic, for the rollout search (GoofballSearch.h), when buta's export wrote one.
        if (std::filesystem::exists(dir / "VALUE.lt")) {
            GGL::InferPartialModelConfig value = policyCfg;
            unit->LoadValue(dir, ReadLayerSizes(dir / "VALUE.lt", true), value);
        }
        std::printf("%s: rollout search %s\n", dir.string().c_str(),
            unit->valueModel && GoofballSearch::SimReady() ? "on"
                : unit->valueModel ? "off (no collision meshes)" : "off (no VALUE.lt)");
        return unit;
    };

    // A model per mode, in models\1v1, models\2v2 and models\3v3 next to the exe. A package from before there was a
    // model per mode has one model next to the exe instead, which then plays every mode.
    std::shared_ptr<GGL::InferUnit> sharedUnit;
    for (int size = 1; size <= 3; size++) {
        const std::string mode = std::to_string(size) + "v" + std::to_string(size);
        const std::filesystem::path modelDir = exeDir / "models" / mode;
        if (std::filesystem::exists(modelDir / "POLICY.lt")) {
            ctx->inferUnits[size - 1] = makeUnit(modelDir);
            ctx->actionDelays[size - 1] = ReadActionDelay(modelDir, ctx->params.tickSkip);
            std::printf("Loaded the %s model from %s (action delay %d)\n", mode.c_str(), modelDir.string().c_str(),
                ctx->actionDelays[size - 1]);
        }
        else if (std::filesystem::exists(exeDir / "POLICY.lt")) {
            if (!sharedUnit) {
                sharedUnit = makeUnit(exeDir);
            }
            ctx->inferUnits[size - 1] = sharedUnit;
            ctx->actionDelays[size - 1] = ReadActionDelay(exeDir, ctx->params.tickSkip);
            std::printf("No %s model in %s, so %s plays the model next to the exe\n", mode.c_str(),
                modelDir.string().c_str(), mode.c_str());
        }
    }
    // A package with fewer modes (Goofball GCO 1v1 ships only 1v1's): a mode with no model of its own plays the
    // nearest mode's that it has.
    for (int size = 1; size <= 3; size++) {
        if (ctx->inferUnits[size - 1]) continue;
        for (int distance = 1; distance <= 2 && !ctx->inferUnits[size - 1]; distance++) {
            for (int candidate : { size - distance, size + distance }) {
                if (candidate >= 1 && candidate <= 3 && ctx->inferUnits[candidate - 1]) {
                    ctx->inferUnits[size - 1] = ctx->inferUnits[candidate - 1];
                    ctx->actionDelays[size - 1] = ctx->actionDelays[candidate - 1];
                    std::printf("No %dv%d model, so %dv%d plays the %dv%d model\n", size, size, size, size, candidate, candidate);
                    break;
                }
            }
        }
        if (!ctx->inferUnits[size - 1]) {
            std::fprintf(stderr, "Goofball: no model found in %s.\n", (exeDir / "models").string().c_str());
            return EXIT_FAILURE;
        }
    }

    if (argc > 1 && std::strcmp(argv[1], "--smoke-test") == 0) {
        const int result = RunSmokeTest(*ctx);
        return result == EXIT_SUCCESS ? RunTrackerCheck() : result;
    }

    SetSpawnContext(ctx);

    auto const serverHost = []() -> char const* {
        auto const env = std::getenv("RLBOT_SERVER_IP");
        return env ? env : "127.0.0.1";
        }();

    auto const serverPort = []() -> char const* {
        auto const env = std::getenv("RLBOT_SERVER_PORT");
        return env ? env : "23234";
        }();

    // Read agent_id from bot.toml next to the exe
    const std::filesystem::path botTomlPath = exeDir / "bot.toml";
    std::string agentIdStr = "GigaLearn/GGLBot"; // fallback default
    // RLBot v5 gives each bot its agent id in RLBOT_AGENT_ID; a botpack build keeps bot.toml two folders up.
    if (const char* envId = std::getenv("RLBOT_AGENT_ID"); envId && *envId) {
        agentIdStr = envId;
    } else if (auto maybeId = ReadAgentIdFromBotToml(botTomlPath)) {
        agentIdStr = *maybeId;
    } else if (auto upId = ReadAgentIdFromBotToml(exeDir.parent_path().parent_path() / "bot.toml")) {
        agentIdStr = *upId;
    }

    RLBotBotManager manager(false);

    if (!manager.connect(serverHost, serverPort, agentIdStr.c_str(), false)) {
        return EXIT_FAILURE;
    }

    return 0;
}
