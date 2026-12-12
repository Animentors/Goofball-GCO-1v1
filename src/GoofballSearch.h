#pragma once

#include "GoofballTracker.h"

#include <GigaLearnCPP/InferUnit.h>
#include <RLGymCPP/BasicTypes/Action.h>
#include <RLGymCPP/GameStates/GameState.h>

#include <deque>
#include <filesystem>
#include <random>
#include <vector>

// The rollout search, PC_Screen's design as buta's `--search-test` tests it (SampledSearch there): a one-step search on
// the policy, from the tracked game (GoofballTracker), not one rebuilt from the packet.
//
// Each decision it first plays the game ahead by the delay the search itself adds (measured, see DelayTicks), every car
// holding its current inputs, since that's where its action will land. From there it samples SAMPLED candidate actions
// from the policy (its best always among them), plays each for one step on its own copy of the game, then lets the
// policy play every car, sampling, until SHORT_TICKS in, and the critic scores the end. The best TOP (the policy's best
// always kept) each get LONG_ROLLOUTS fresh rollouts to LONG_TICKS, with the same random draws for every candidate,
// averaged. The policy's best is played unless another beats it by MARGIN (0.05, not PC_Screen's 0.02: see MARGIN). A
// goal scores 1 for and -0.6 against (the 1v1 GCO rewards).
//
// It needs VALUE.lt next to the model and RocketSim's collision meshes next to the exe (export with -Search). Without
// either the bot plays its best action as before.
class GoofballSearch {
public:
	static constexpr int SAMPLED = 16, SHORT_TICKS = 48, TOP = 4, LONG_ROLLOUTS = 3, LONG_TICKS = 128;
	// buta's --search-test (16.93B, 4 ticks late, 100 games a bot) at 0.02 / 0.05 / 0.1 against plain: Nexto 82 / 93 / 89%
	// (plain 79), Ripple 67 / 76 / 76% (71), Ducky 89 / 92 / 86% (80), Chronos 52 / 59 / 54% (70).
	static constexpr float MARGIN = 0.05f;
	static constexpr float GOAL_FOR = 1.f, GOAL_AGAINST = -0.6f;
	// The delay assumed before any search is timed, and the most it plays ahead.
	static constexpr int START_DELAY_TICKS = 4, MAX_DELAY_TICKS = 16;

	// Loads RocketSim's meshes from `meshes` (collision_meshes\soccar\*.cmf) once. False when they're missing.
	static bool InitSim(const std::filesystem::path& meshes);
	static bool SimReady();

	GoofballSearch() = default;
	~GoofballSearch();
	GoofballSearch(const GoofballSearch&) = delete;
	GoofballSearch& operator=(const GoofballSearch&) = delete;

	// The action for `state.players[local]`, from the tracked game. `state` is the bot's game state (ids, teams and
	// previous actions; its pads, ball and car bodies are taken from the tracker). `current` is every car's controls in
	// effect now, in the packet's player order: the bot's own action for its cars, the packet's `last_input` for others.
	// `actionDelay` is the model's ticks of a step played with the previous action, `tickSkip` its ticks per step.
	RLGC::Action Choose(GGL::InferUnit& unit, const GoofballTracker& tracker, const RLGC::GameState& state, int local,
		const std::vector<RLGC::Action>& current, int actionDelay, int tickSkip);

	// The ticks the search's own time delays an action, from the slow end of the last 30 searches (90th percentile): a
	// tick for each 1/120 s it took, rounded up, plus the tick RLBot always adds. START_DELAY_TICKS until 5 are timed.
	int DelayTicks() const;

	long long decisions = 0, changed = 0; // Decisions, and those that didn't play the policy's best action.
	double lastMs = 0;                    // The last search's time.

private:
	struct Branch {
		Arena* arena = nullptr;
		std::vector<Car*> cars;
		std::vector<RLGC::Action> actions, prev; // This step's actions, and the last step's (the obs's previous action).
		std::mt19937 rng;
		bool done = false;
		float decided = 0.f;
	};

	// Branch `i`, a fresh copy of the base.
	Branch& BranchAt(size_t i);
	// Plays the branches `which` on to `ticks`, a step at a time, the policy deciding for every car after the first.
	void Rollout(GGL::InferUnit& unit, const GoofballTracker& tracker, const RLGC::GameState& state,
		const std::vector<size_t>& which, int ticks, int actionDelay, int tickSkip, bool blue);
	// Every car's policy draw in each branch of `which` (its own generator, in car order), into its actions.
	void Decide(GGL::InferUnit& unit, const GoofballTracker& tracker, const RLGC::GameState& state,
		const std::vector<size_t>& which);
	// The critic's value of each branch's end for `local`, or its goal.
	std::vector<float> Score(GGL::InferUnit& unit, const GoofballTracker& tracker, const RLGC::GameState& state, int local,
		const std::vector<size_t>& which);
	// `state` with a branch's game (bodies, timers, ball, pads) and its cars' previous actions.
	void Fill(const Branch& b, const GoofballTracker& tracker, RLGC::GameState& state) const;

	Branch m_base; // The tracked game played ahead by the delay.
	std::vector<Branch> m_branches;
	std::vector<float> m_rows;
	std::vector<uint8_t> m_masks;
	std::deque<double> m_times; // The last searches' times, in ms.
	std::mt19937 m_rng{ 20261205 };
};
