#pragma once

#include <RLGymCPP/GameStates/GameState.h>
#include <RLGymCPP/BasicTypes/Action.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>

#include "InferenceModelConfig.h"
#include <memory>
#include <filesystem>
#include <functional>
#include <torch/torch.h>

namespace RLGC {
	class ObsBuilder;
	class ActionParser;
	struct Player;
	struct GameState;
	struct Action;
}

namespace GGL {

	struct ModelSet;
	class Model;

	struct RG_IMEXPORT InferUnit {
		int obsSize = 0;
		RLGC::ObsBuilder* obsBuilder = nullptr;      // not owned
		RLGC::ActionParser* actionParser = nullptr;  // not owned
		std::unique_ptr<ModelSet> models;
		bool useGPU = false;

		// NOTE: Reset() will never be called on your obs builder here.
		InferUnit(
			RLGC::ObsBuilder* obsBuilder, int obsSize, RLGC::ActionParser* actionParser,
			InferPartialModelConfig sharedHeadConfig, InferPartialModelConfig policyConfig,
			std::filesystem::path modelsFolder, bool useGPU, int policyInputs = 0);

		// The features the policy and critic read: `encoder` (an attention model's, GoofballEncoder.h) or the shared
		// head on the obs, else the obs. policyInputs: the policy's input size with an encoder (0: the obs or shared head).
		std::function<torch::Tensor(const torch::Tensor&)> encoder;
		int featureSize = 0;
		torch::Tensor Features(torch::Tensor obs);

		~InferUnit(); // frees models

		// The critic (VALUE.lt from buta's export), for the bot's critic lookahead. Null without one.
		std::unique_ptr<Model> valueModel;

		// Loads VALUE.lt from `folder` with these hidden layer sizes. False if there's none.
		bool LoadValue(const std::filesystem::path& folder, const std::vector<int>& layerSizes, const InferPartialModelConfig& config);

		// The policy's masked action probabilities for one player, and the obs it read (into `obsOut`).
		std::vector<float> ActionProbs(const RLGC::Player& player, const RLGC::GameState& state, std::vector<float>* obsOut);

		// The policy's masked action probabilities for `rows` obs and their action masks, laid end to end.
		std::vector<float> ProbsRows(const std::vector<float>& obs, const std::vector<uint8_t>& masks, int rows);

		// The critic's value of `rows` obs, laid end to end.
		std::vector<float> Values(const std::vector<float>& obs, int rows);

		RLGC::Action InferAction(const RLGC::Player& player, const RLGC::GameState& state, bool deterministic, float temperature = 1);
		std::vector<RLGC::Action> BatchInferActions(const std::vector<RLGC::Player>& players, const std::vector<RLGC::GameState>& states, bool deterministic, float temperature = 1);
	};
}
