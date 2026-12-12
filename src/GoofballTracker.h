#pragma once

#include <RLGymCPP/GameStates/GameState.h>

#include <RocketSim/src/RocketSim.h>

#include <array>
#include <vector>

// A RocketSim arena that follows the match packet by packet, so it knows what a packet doesn't say: jump, flip, air and
// boost timers, the minimum-boost lock, the handbrake ramp, auto-flips, wheel contacts and the bump cooldown. Rebuilding
// the game from each packet loses all of those, which made the rollout search lose (buta's `--search-test`: a copy
// with them beat plain against Nexto, Ducky and Ripple; one rebuilt from a v5 packet lost to all of them).
//
// Each packet it steps from the last packet's frame to this one with every car's `last_input`, then checks each body
// against the packet: within the packet's rounding the tracked body is kept, beyond it the body is snapped to the
// packet (its timers and flags kept). It starts over from the packet when there's nothing to follow: the first packet,
// a kickoff countdown, a goal, a pause, a gap of more than MAX_GAP_TICKS, or a different set of cars.
//
// The idea is catSim's input corrector's (github.com/adventure-gpt/catsim-better-inputs, MIT), done with RocketSim.
class GoofballTracker {
public:
	static constexpr int MAX_GAP_TICKS = 24;
	// A body further than this from the packet is snapped to it.
	static constexpr float SNAP_POS = 0.5f, SNAP_VEL = 3.f, SNAP_ANG_VEL = 0.05f, SNAP_ROT_DOT = 0.9999f;

	GoofballTracker() = default;
	~GoofballTracker();
	GoofballTracker(const GoofballTracker&) = delete;
	GoofballTracker& operator=(const GoofballTracker&) = delete;

	// Takes in a packet: `state` as the bot reads it (the packet's values, pads in goofball's order), `inputs` every car's
	// `last_input` in the packet's player order, `ticks` the frames since the last packet, `live` whether the game is
	// playing (RLBot's Kickoff or Active phase).
	void Update(const RLGC::GameState& state, const std::vector<CarControls>& inputs, int ticks, bool live);

	// Whether it's following the match (false before the first live packet).
	bool Ready() const { return m_arena && m_ready; }

	// The tracked arena, its cars in the packet's player order. Null until the first packet.
	Arena* GetArena() const { return m_arena; }
	const std::vector<Car*>& Cars() const { return m_cars; }

	// Each car's tracked state, in the packet's player order, written into `state`'s players (keeping their ids, teams
	// and previous actions), and the ball and pads.
	void Fill(RLGC::GameState& state) const;

	// For every arena pad, its index in goofball's pad order (CommonValues::BOOST_LOCATIONS), matched by position.
	const std::vector<int>& PadOrder() const { return m_padOrder; }

	// Counts since the start: packets followed, and snaps of a car's body to the packet.
	long long followed = 0, snaps = 0, restarts = 0;

private:
	void Restart(const RLGC::GameState& state);
	void SetPads(const RLGC::GameState& state);

	Arena* m_arena = nullptr;
	std::vector<Car*> m_cars;
	std::vector<Team> m_teams;
	std::vector<int> m_padOrder;
	bool m_ready = false;
};
