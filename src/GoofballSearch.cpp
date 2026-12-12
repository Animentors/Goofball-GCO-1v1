#include "GoofballSearch.h"
#include "GoofballTapAction.h"

#include <RLGymCPP/CommonValues.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <mutex>
#include <thread>

using namespace RLGC;

namespace {
std::atomic<bool> g_simReady{ false };
std::once_flag g_simOnce;

CarControls ToControls(const Action& a, bool jump) {
	CarControls c = {};
	c.throttle = a.throttle;
	c.steer = a.steer;
	c.pitch = a.pitch;
	c.yaw = a.yaw;
	c.roll = a.roll;
	c.jump = jump;
	c.boost = a.boost > 0.5f;
	c.handbrake = a.handbrake > 0.5f;
	return c;
}

// Controls in effect: a tap jump in effect has had its tick of jump already.
CarControls Holding(const Action& a) { return ToControls(a, a.jump > 0.5f && !GoofballTapAction::IsTap(a)); }

// Runs `job(i)` for i in [0, count) on a few threads.
template <typename F>
void ParallelFor(size_t count, F job) {
	static const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency() / 2, 1, 6);
	if (count < 4 || threads == 1) {
		for (size_t i = 0; i < count; i++) job(i);
		return;
	}
	const size_t workers = std::min(threads, count);
	std::vector<std::future<void>> futures;
	futures.reserve(workers - 1);
	for (size_t w = 1; w < workers; w++) {
		futures.push_back(std::async(std::launch::async, [&, w] {
			for (size_t i = w; i < count; i += workers) job(i);
		}));
	}
	for (size_t i = 0; i < count; i += workers) job(i);
	for (auto& f : futures) f.get();
}

// A copy of the arena `src` (its cars `srcCars`) in `dst`, which is made the first time with the same cars.
void CopyArena(Arena*& dst, std::vector<Car*>& dstCars, Arena* src, const std::vector<Car*>& srcCars) {
	bool rebuild = !dst || dstCars.size() != srcCars.size();
	for (size_t i = 0; !rebuild && i < srcCars.size(); i++) rebuild = dstCars[i]->team != srcCars[i]->team;
	if (rebuild) {
		delete dst;
		dst = Arena::Create(GameMode::SOCCAR);
		dstCars.clear();
		for (Car* c : srcCars) dstCars.push_back(dst->AddCar(c->team));
	}
	for (size_t i = 0; i < srcCars.size(); i++) {
		dstCars[i]->SetState(srcCars[i]->GetState());
		dstCars[i]->controls = srcCars[i]->controls;
	}
	dst->ball->SetState(src->ball->GetState());
	const std::vector<BoostPad*>& from = src->GetBoostPads();
	const std::vector<BoostPad*>& to = dst->GetBoostPads();
	for (size_t k = 0; k < from.size() && k < to.size(); k++) to[k]->SetState(from[k]->GetState());
}
} // namespace

bool GoofballSearch::InitSim(const std::filesystem::path& meshes) {
	std::call_once(g_simOnce, [&] {
		// RocketSim closes the process on a bad folder, so check there are meshes first.
		const std::filesystem::path soccar = meshes / "soccar";
		std::error_code ec;
		if (!std::filesystem::is_directory(soccar, ec) || std::filesystem::is_empty(soccar, ec)) {
			std::printf("Rollout search off: no collision meshes in %s\n", soccar.string().c_str());
			return;
		}
		RocketSim::Init(meshes, true);
		g_simReady = true;
	});
	return g_simReady;
}

bool GoofballSearch::SimReady() { return g_simReady; }

GoofballSearch::~GoofballSearch() {
	delete m_base.arena;
	for (Branch& b : m_branches) delete b.arena;
}

int GoofballSearch::DelayTicks() const {
	if (m_times.size() < 5) return START_DELAY_TICKS;
	// The slow end of the recent searches (the 90th percentile), not the slowest: one stall shouldn't push every action
	// far ahead.
	std::vector<double> times(m_times.begin(), m_times.end());
	const size_t at = std::min(times.size() - 1, static_cast<size_t>(std::ceil(times.size() * 0.9)) - 1);
	std::nth_element(times.begin(), times.begin() + at, times.end());
	return std::clamp(static_cast<int>(std::ceil(times[at] * 120.0 / 1000.0)) + 1, 1, MAX_DELAY_TICKS);
}

void GoofballSearch::Fill(const Branch& b, const GoofballTracker& tracker, GameState& state) const {
	for (size_t i = 0; i < state.players.size() && i < b.cars.size(); i++) {
		Player& p = state.players[i];
		const uint32_t id = p.carId;
		const Team team = p.team;
		static_cast<CarState&>(p) = b.cars[i]->GetState();
		p.carId = id;
		p.team = team;
		p.prevAction = b.prev[i];
		p.prevAction.jump = std::min(p.prevAction.jump, 1.0f); // A tap jump is a jump in the obs.
	}
	static_cast<PhysState&>(state.ball) = b.arena->ball->GetState();
	const std::vector<BoostPad*>& pads = b.arena->GetBoostPads();
	const std::vector<int>& order = tracker.PadOrder();
	const int count = CommonValues::BOOST_LOCATIONS_AMOUNT;
	for (size_t k = 0; k < pads.size() && k < order.size(); k++) {
		const int i = order[k];
		if (i < 0 || i >= count) continue;
		const BoostPadState ps = pads[k]->GetState();
		const float full = pads[k]->config.isBig ? RLConst::BoostPads::COOLDOWN_BIG : RLConst::BoostPads::COOLDOWN_SMALL;
		state.boostPads[i] = ps.isActive;
		state.boostPadsInv[count - i - 1] = ps.isActive;
		state.boostPadTimers[i] = ps.isActive ? 0.f : full - ps.cooldown;
		state.boostPadTimersInv[count - i - 1] = state.boostPadTimers[i];
	}
}

GoofballSearch::Branch& GoofballSearch::BranchAt(size_t i) {
	if (m_branches.size() <= i) m_branches.resize(i + 1);
	Branch& b = m_branches[i];
	CopyArena(b.arena, b.cars, m_base.arena, m_base.cars);
	b.done = false;
	b.decided = 0.f;
	return b;
}

void GoofballSearch::Decide(GGL::InferUnit& unit, const GoofballTracker& tracker, const GameState& state,
	const std::vector<size_t>& which) {
	std::vector<size_t> open;
	for (const size_t w : which) if (!m_branches[w].done) open.push_back(w);
	if (open.empty()) return;
	const int n = (int)state.players.size();
	const int obsSize = unit.obsSize;
	const int actions = unit.actionParser->GetActionAmount();
	m_rows.resize(open.size() * n * obsSize);
	m_masks.resize(open.size() * n * actions);
	std::vector<GameState> states(open.size(), state);
	for (size_t o = 0; o < open.size(); o++) {
		Fill(m_branches[open[o]], tracker, states[o]);
		for (int i = 0; i < n; i++) {
			const size_t r = o * n + i;
			const FList obs = unit.obsBuilder->BuildObs(states[o].players[i], states[o]);
			std::copy(obs.begin(), obs.end(), m_rows.begin() + r * obsSize);
			const std::vector<uint8_t> mask = unit.actionParser->GetActionMask(states[o].players[i], states[o]);
			std::copy(mask.begin(), mask.end(), m_masks.begin() + r * actions);
		}
	}
	const std::vector<float> probs = unit.ProbsRows(m_rows, m_masks, (int)(open.size() * n));
	for (size_t o = 0; o < open.size(); o++) {
		Branch& b = m_branches[open[o]];
		for (int i = 0; i < n; i++) {
			const float* p = probs.data() + (o * n + i) * actions;
			const int idx = std::discrete_distribution<int>(p, p + actions)(b.rng);
			b.actions[i] = unit.actionParser->ParseAction(idx, states[o].players[i], states[o]);
		}
	}
}

void GoofballSearch::Rollout(GGL::InferUnit& unit, const GoofballTracker& tracker, const GameState& state,
	const std::vector<size_t>& which, int ticks, int actionDelay, int tickSkip, bool blue) {
	const int n = (int)state.players.size();
	for (int step = 0; step * tickSkip < ticks; step++) {
		if (step > 0) Decide(unit, tracker, state, which);
		ParallelFor(which.size(), [&](size_t w) {
			Branch& b = m_branches[which[w]];
			if (b.done) return;
			for (int t = 0; t < tickSkip; t++) {
				if (t == actionDelay) {
					for (int i = 0; i < n; i++) b.cars[i]->controls = ToControls(b.actions[i], b.actions[i].jump > 0.5f);
				}
				else if (t == actionDelay + 1) {
					for (int i = 0; i < n; i++)
						if (GoofballTapAction::IsTap(b.actions[i])) b.cars[i]->controls.jump = false;
				}
				b.arena->Step(1);
				if (b.arena->IsBallScored()) {
					b.done = true;
					b.decided = (b.arena->ball->GetState().pos.y > 0) == blue ? GOAL_FOR : GOAL_AGAINST;
					return;
				}
			}
			b.prev = b.actions;
		});
	}
}

std::vector<float> GoofballSearch::Score(GGL::InferUnit& unit, const GoofballTracker& tracker, const GameState& state,
	int local, const std::vector<size_t>& which) {
	const int obsSize = unit.obsSize;
	m_rows.resize(which.size() * obsSize);
	GameState s = state;
	for (size_t w = 0; w < which.size(); w++) {
		Fill(m_branches[which[w]], tracker, s);
		const FList obs = unit.obsBuilder->BuildObs(s.players[local], s);
		std::copy(obs.begin(), obs.end(), m_rows.begin() + w * obsSize);
	}
	std::vector<float> v = unit.Values(m_rows, (int)which.size());
	for (size_t w = 0; w < which.size(); w++)
		if (m_branches[which[w]].done) v[w] = m_branches[which[w]].decided;
	return v;
}

Action GoofballSearch::Choose(GGL::InferUnit& unit, const GoofballTracker& tracker, const GameState& state, int local,
	const std::vector<Action>& current, int actionDelay, int tickSkip) {
	const auto start = std::chrono::steady_clock::now();
	decisions++;
	ActionParser& parser = *unit.actionParser;
	const int n = (int)state.players.size();
	if (!tracker.Ready() || !unit.valueModel || !g_simReady || (int)tracker.Cars().size() != n ||
		(int)current.size() != n) {
		return unit.InferAction(state.players[local], state, true);
	}
	const bool blue = state.players[local].team == Team::BLUE;

	// Where the action lands: the search's delay in, or the model's action delay if that's later. The policy reads the
	// game `actionDelay` ticks before that, as in training.
	const int land = std::max(DelayTicks(), actionDelay);
	const int read = land - actionDelay;
	CopyArena(m_base.arena, m_base.cars, tracker.GetArena(), tracker.Cars());
	m_base.prev = current;
	m_base.actions = current;
	for (int i = 0; i < n; i++) m_base.cars[i]->controls = Holding(current[i]);
	for (int t = 0; t < read; t++) {
		m_base.arena->Step(1);
		if (m_base.arena->IsBallScored()) return unit.InferAction(state.players[local], state, true);
	}
	GameState now = state;
	Fill(m_base, tracker, now);
	for (int t = read; t < land; t++) {
		m_base.arena->Step(1);
		if (m_base.arena->IsBallScored()) return unit.InferAction(state.players[local], state, true);
	}

	// The policy for every car where it reads the game.
	const int obsSize = unit.obsSize;
	const int actions = parser.GetActionAmount();
	m_rows.resize(n * obsSize);
	m_masks.resize(n * actions);
	for (int i = 0; i < n; i++) {
		const FList obs = unit.obsBuilder->BuildObs(now.players[i], now);
		std::copy(obs.begin(), obs.end(), m_rows.begin() + i * obsSize);
		const std::vector<uint8_t> mask = parser.GetActionMask(now.players[i], now);
		std::copy(mask.begin(), mask.end(), m_masks.begin() + i * actions);
	}
	const std::vector<float> probs = unit.ProbsRows(m_rows, m_masks, n);
	const std::vector<uint8_t> masks = m_masks;

	// Candidates: the policy's best, then distinct draws from it.
	const float* pl = probs.data() + local * actions;
	const uint8_t* ml = masks.data() + local * actions;
	int best = -1;
	for (int a = 0; a < actions; a++)
		if (ml[a] && (best < 0 || pl[a] > pl[best])) best = a;
	if (best < 0) return unit.InferAction(state.players[local], state, true);
	std::vector<int> cand{ best };
	std::discrete_distribution<int> draw(pl, pl + actions);
	for (int tries = 0; tries < SAMPLED * 8 && (int)cand.size() < SAMPLED; tries++) {
		const int a = draw(m_rng);
		if (ml[a] && std::find(cand.begin(), cand.end(), a) == cand.end()) cand.push_back(a);
	}
	const auto finish = [&](int pick) {
		lastMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		m_times.push_back(lastMs);
		while (m_times.size() > 30) m_times.pop_front();
		return parser.ParseAction(pick, now.players[local], now);
	};
	if (cand.size() <= 1) return finish(best);

	// Starts branch `i` with the local car on `action`, the others on their own draws from the policy.
	const auto begin = [&](size_t i, int action, uint32_t seed) {
		Branch& b = BranchAt(i);
		b.rng.seed(seed);
		b.prev = current;
		b.actions.resize(n);
		for (int c = 0; c < n; c++) {
			const float* p = probs.data() + c * actions;
			const int idx = std::discrete_distribution<int>(p, p + actions)(b.rng);
			b.actions[c] = parser.ParseAction(c == local ? action : idx, now.players[c], now);
		}
	};

	// Stage 1: one short rollout per candidate.
	std::vector<size_t> which(cand.size());
	for (size_t c = 0; c < cand.size(); c++) {
		which[c] = c;
		begin(c, cand[c], (uint32_t)m_rng());
	}
	Rollout(unit, tracker, state, which, SHORT_TICKS, actionDelay, tickSkip, blue);
	const std::vector<float> shortValue = Score(unit, tracker, state, local, which);

	// Stage 2: the TOP best (the policy's best, candidate 0, always), LONG_ROLLOUTS each with shared draws.
	std::vector<size_t> order(cand.size());
	for (size_t i = 0; i < order.size(); i++) order[i] = i;
	std::sort(order.begin() + 1, order.end(), [&](size_t x, size_t y) { return shortValue[x] > shortValue[y]; });
	if ((int)order.size() > TOP) order.resize(TOP);
	uint32_t shared[LONG_ROLLOUTS];
	for (uint32_t& s : shared) s = (uint32_t)m_rng();
	std::vector<size_t> longWhich;
	for (size_t t = 0; t < order.size(); t++) {
		for (int r = 0; r < LONG_ROLLOUTS; r++) {
			const size_t i = longWhich.size();
			longWhich.push_back(i);
			begin(i, cand[order[t]], shared[r]);
		}
	}
	Rollout(unit, tracker, state, longWhich, LONG_TICKS, actionDelay, tickSkip, blue);
	const std::vector<float> longValue = Score(unit, tracker, state, local, longWhich);
	std::vector<float> mean(order.size(), 0.f);
	for (size_t t = 0; t < order.size(); t++)
		for (int r = 0; r < LONG_ROLLOUTS; r++) mean[t] += longValue[t * LONG_ROLLOUTS + r] / LONG_ROLLOUTS;
	size_t pick = 0;
	for (size_t t = 1; t < order.size(); t++)
		if (mean[t] > mean[0] + MARGIN && mean[t] > mean[pick]) pick = t;
	changed += pick != 0;
	return finish(cand[order[pick]]);
}
