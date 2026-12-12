#include "GoofballTracker.h"

#include <RLGymCPP/CommonValues.h>

#include <algorithm>
#include <cmath>

using namespace RLGC;

namespace {
// The packet's body for a car or the ball, onto `into` (everything else kept).
void TakeBody(PhysState& into, const PhysState& packet) {
	into.pos = packet.pos;
	into.vel = packet.vel;
	into.angVel = packet.angVel;
	into.rotMat = packet.rotMat;
}

bool Drifted(const PhysState& sim, const PhysState& packet) {
	return sim.pos.Dist(packet.pos) > GoofballTracker::SNAP_POS || sim.vel.Dist(packet.vel) > GoofballTracker::SNAP_VEL ||
		sim.angVel.Dist(packet.angVel) > GoofballTracker::SNAP_ANG_VEL ||
		sim.rotMat.forward.Dot(packet.rotMat.forward) < GoofballTracker::SNAP_ROT_DOT ||
		sim.rotMat.up.Dot(packet.rotMat.up) < GoofballTracker::SNAP_ROT_DOT;
}
} // namespace

GoofballTracker::~GoofballTracker() { delete m_arena; }

void GoofballTracker::Restart(const GameState& state) {
	const int n = (int)state.players.size();
	bool rebuild = !m_arena || (int)m_cars.size() != n;
	for (int i = 0; !rebuild && i < n; i++) rebuild = m_teams[i] != state.players[i].team;
	if (rebuild) {
		delete m_arena;
		m_arena = Arena::Create(GameMode::SOCCAR);
		m_cars.clear();
		m_teams.clear();
		for (const Player& p : state.players) {
			m_cars.push_back(m_arena->AddCar(p.team));
			m_teams.push_back(p.team);
		}
		// Goofball's pad order for each of the arena's pads.
		const std::vector<BoostPad*>& pads = m_arena->GetBoostPads();
		m_padOrder.assign(pads.size(), -1);
		for (size_t k = 0; k < pads.size(); k++) {
			float best = 1e9f;
			for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
				const Vec d = CommonValues::BOOST_LOCATIONS[i] - pads[k]->config.pos;
				const float dist = d.x * d.x + d.y * d.y;
				if (dist < best) {
					best = dist;
					m_padOrder[k] = i;
				}
			}
		}
	}
	// The packet as it is: no timers, and each car's grounding found on the first tick.
	for (int i = 0; i < n; i++) {
		CarState cs = static_cast<const CarState&>(state.players[i]);
		cs.isJumping = false;
		cs.isFlipping = false;
		cs.jumpTime = cs.flipTime = 0.f;
		cs.isAutoFlipping = false;
		m_cars[i]->SetState(cs);
	}
	m_arena->ball->SetState(state.ball);
	SetPads(state);
	restarts++;
}

void GoofballTracker::SetPads(const GameState& state) {
	const std::vector<BoostPad*>& pads = m_arena->GetBoostPads();
	for (size_t k = 0; k < pads.size(); k++) {
		const int i = m_padOrder[k];
		if (i < 0 || i >= (int)state.boostPads.size()) continue;
		BoostPadState ps = pads[k]->GetState();
		const bool active = state.boostPads[i];
		if (ps.isActive == active) continue;
		ps.isActive = active;
		// RLBot's timer counts up from the pickup; RocketSim's cooldown counts down.
		const float full = pads[k]->config.isBig ? RLConst::BoostPads::COOLDOWN_BIG : RLConst::BoostPads::COOLDOWN_SMALL;
		ps.cooldown = active ? 0.f : std::clamp(full - state.boostPadTimers[i], 0.01f, full);
		pads[k]->SetState(ps);
	}
}

void GoofballTracker::Update(const GameState& state, const std::vector<CarControls>& inputs, int ticks, bool live) {
	const int n = (int)state.players.size();
	bool same = m_arena && (int)m_cars.size() == n;
	for (int i = 0; same && i < n; i++) same = m_teams[i] == state.players[i].team;
	if (!live || !same || !m_ready || ticks <= 0 || ticks > MAX_GAP_TICKS) {
		if (!live || !same || !m_ready || ticks > MAX_GAP_TICKS) {
			Restart(state);
			m_ready = live;
		}
		return; // A repeated packet (0 ticks) has nothing new.
	}

	// Step to this packet's frame with the inputs it shows.
	for (int i = 0; i < n; i++) m_cars[i]->controls = i < (int)inputs.size() ? inputs[i] : CarControls{};
	m_arena->Step(ticks);
	followed++;

	// Check every body against the packet.
	for (int i = 0; i < n; i++) {
		const Player& p = state.players[i];
		CarState cs = m_cars[i]->GetState();
		bool set = false;
		if (p.isDemoed != cs.isDemoed) {
			// A demo or a respawn the tracker didn't see: the packet's car as it is.
			cs = static_cast<const CarState&>(p);
			cs.isJumping = cs.isFlipping = cs.isAutoFlipping = false;
			cs.jumpTime = cs.flipTime = 0.f;
			set = true;
		}
		else if (!p.isDemoed && Drifted(cs, p)) {
			TakeBody(cs, p);
			set = true;
			snaps++;
		}
		if (std::abs(cs.boost - p.boost) > 1.f) {
			cs.boost = p.boost;
			set = true;
		}
		if (set) m_cars[i]->SetState(cs);
	}
	BallState bs = m_arena->ball->GetState();
	if (Drifted(bs, state.ball)) {
		TakeBody(bs, state.ball);
		m_arena->ball->SetState(bs);
	}
	SetPads(state);
}

void GoofballTracker::Fill(GameState& state) const {
	if (!m_arena) return;
	for (size_t i = 0; i < state.players.size() && i < m_cars.size(); i++) {
		Player& p = state.players[i];
		const uint32_t id = p.carId;
		const Team team = p.team;
		static_cast<CarState&>(p) = m_cars[i]->GetState();
		p.carId = id;
		p.team = team;
	}
	static_cast<PhysState&>(state.ball) = m_arena->ball->GetState();
}
