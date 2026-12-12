#pragma once

#include <RLGymCPP/ActionParsers/DefaultAction.h>

// buta's DefaultAction with tap jumps (buta/src/action/default_action.cpp, compat::Config::tap_jumps): GigaLearn's 90
// actions, then one more per jump action without boost (9), in their order, with the same controls. A tap presses jump
// for only the first tick its action is applied, then releases it, so the car barely leaves the floor (chain dashes).
// Taps are valid only on the ground with a jump left. The bot plays a model with 99 outputs with this parser.
//
// A tap's Action has jump = TAP_JUMP, which RLBotBot::update turns into one tick of jump. The obs reads its previous
// action with jump as 1, as buta's training does.
class GoofballTapAction : public RLGC::DefaultAction {
public:
	static constexpr float TAP_JUMP = 2.0f;
	static constexpr int BASE_ACTIONS = 90;
	static constexpr int TAP_JUMPS = 9;

	GoofballTapAction() {
		const int base = static_cast<int>(actions.size());
		for (int i = 0; i < base; i++) {
			if (actions[i].jump == 0 || actions[i].boost != 0) continue;
			RLGC::Action tap = actions[i];
			tap.jump = TAP_JUMP;
			actions.push_back(tap);
		}
		// The base mask code reads every mask for every action: the taps' stay 0, and GetActionMask sets them.
		groundMask.resize(actions.size(), 0);
		airMask.resize(actions.size(), 0);
		jumpMask.resize(actions.size(), 0);
		boostMask.resize(actions.size(), 0);
	}

	static bool IsTap(const RLGC::Action& action) { return action.jump > 1.5f; }

	std::vector<uint8_t> GetActionMask(const RLGC::Player& player, const RLGC::GameState& state) override {
		std::vector<uint8_t> result = RLGC::DefaultAction::GetActionMask(player, state);
		const uint8_t tap = player.isOnGround && player.HasFlipOrJump();
		for (int i = BASE_ACTIONS; i < static_cast<int>(actions.size()); i++) result[i] = tap;
		return result;
	}
};
