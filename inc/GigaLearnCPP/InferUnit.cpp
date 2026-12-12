#include "InferUnit.h"

#include <GigaLearnCPP/Models.h>
#include <GigaLearnCPP/InferenceModels.h>

GGL::InferUnit::InferUnit(
	RLGC::ObsBuilder* obsBuilder, int obsSize, RLGC::ActionParser* actionParser,
	InferPartialModelConfig sharedHeadConfig, InferPartialModelConfig policyConfig,
	std::filesystem::path modelsFolder, bool useGPU, int policyInputs) :
	obsBuilder(obsBuilder), obsSize(obsSize), actionParser(actionParser), useGPU(useGPU) {
	featureSize = sharedHeadConfig.IsValid() ? sharedHeadConfig.layerSizes.back() : policyInputs > 0 ? policyInputs : obsSize;

	this->models = std::make_unique<ModelSet>();

	try {
		GGL::Infer::MakeInferenceModels(
			policyInputs > 0 ? policyInputs : obsSize,
			actionParser->GetActionAmount(),
			sharedHeadConfig,
			policyConfig,
			useGPU ? torch::kCUDA : torch::kCPU,
			*this->models
		);
	}
	catch (std::exception& e) {
		RG_ERR_CLOSE("InferUnit: Exception when trying to construct models: " << e.what());
	}

	try {
		this->models->Load(modelsFolder, false, false); // loadOptims=false already
	}
	catch (std::exception& e) {
		RG_ERR_CLOSE("InferUnit: Exception when trying to load models: " << e.what());
	}
}

RLGC::Action GGL::InferUnit::InferAction(
	const RLGC::Player& player,
	const RLGC::GameState& state,
	bool deterministic,
	float temperature
) {
	return BatchInferActions({ player }, { state }, deterministic, temperature)[0];
}

std::vector<RLGC::Action> GGL::InferUnit::BatchInferActions(
	const std::vector<RLGC::Player>& players,
	const std::vector<RLGC::GameState>& states,
	bool deterministic,
	float temperature
) {
	RG_ASSERT(players.size() > 0 && states.size() > 0);
	RG_ASSERT(players.size() == states.size());

	int batchSize = (int)players.size();
	std::vector<float> allObs;
	std::vector<uint8_t> allActionMasks;

	for (int i = 0; i < batchSize; i++) {
		FList curObs = obsBuilder->BuildObs(players[i], states[i]);
		if ((int)curObs.size() != obsSize) {
			RG_ERR_CLOSE(
				"InferUnit: Obs builder produced an obs that differs from the provided size (expected: " << obsSize << ", got: " << curObs.size() << ")\n"
				"Make sure you provided the correct obs size to the InferUnit constructor.\n"
				"Also, make sure there aren't an incorrect number of players (there are " << states[i].players.size() << " in this state)"
			);
		}
		allObs += curObs;
		allActionMasks += actionParser->GetActionMask(players[i], states[i]);
	}

	std::vector<RLGC::Action> results;

	try {
		RG_NO_GRAD;

		auto device = useGPU ? torch::kCUDA : torch::kCPU;

		auto tObs = torch::tensor(allObs).reshape({ (int64_t)batchSize, (int64_t)obsSize }).to(device);
		auto tMasks = torch::tensor(allActionMasks).reshape({ (int64_t)batchSize, (int64_t)actionParser->GetActionAmount() }).to(device);

		torch::Tensor tActions, tLogProbs;

		GGL::Infer::InferActions(
			*models,
			encoder ? encoder(tObs) : tObs, // InferActions runs the shared head itself.
			tMasks,
			deterministic,
			temperature,
			/*halfPrec*/ false,
			&tActions,
			&tLogProbs
		);

		auto actionIndices = TENSOR_TO_VEC<int>(tActions);

		for (int i = 0; i < batchSize; i++)
			results.push_back(actionParser->ParseAction(actionIndices[i], players[i], states[i]));

	}
	catch (std::exception& e) {
		RG_ERR_CLOSE("InferUnit: Exception when inferring model: " << e.what());
	}

	return results;
}


bool GGL::InferUnit::LoadValue(
	const std::filesystem::path& folder, const std::vector<int>& layerSizes, const InferPartialModelConfig& config) {
	if (!std::filesystem::exists(folder / "VALUE.lt")) return false;
	ModelConfig full = config;
	full.layerSizes = layerSizes;
	full.addOutputLayer = true;
	full.numInputs = featureSize;
	full.numOutputs = 1;
	valueModel = std::make_unique<Model>("value", full, useGPU ? torch::kCUDA : torch::kCPU);
	valueModel->Load(folder, false);
	return true;
}

std::vector<float> GGL::InferUnit::ActionProbs(
	const RLGC::Player& player, const RLGC::GameState& state, std::vector<float>* obsOut) {
	FList obs = obsBuilder->BuildObs(player, state);
	if ((int)obs.size() != obsSize)
		RG_ERR_CLOSE("InferUnit: the obs builder made " << obs.size() << " floats, expected " << obsSize);
	const std::vector<uint8_t> mask = actionParser->GetActionMask(player, state);
	RG_NO_GRAD;
	torch::Tensor x = Features(torch::tensor(obs).reshape({ 1, (int64_t)obsSize }));
	torch::Tensor logits = (*models)["policy"]->Forward(x, false).reshape({ -1 });
	const torch::Tensor allowed = torch::tensor(mask).to(torch::kBool);
	const torch::Tensor probs = torch::softmax(logits + -1e10f * allowed.logical_not(), -1).contiguous();
	if (obsOut) *obsOut = obs;
	return std::vector<float>(probs.data_ptr<float>(), probs.data_ptr<float>() + probs.numel());
}

std::vector<float> GGL::InferUnit::ProbsRows(
	const std::vector<float>& obs, const std::vector<uint8_t>& masks, int rows) {
	RG_NO_GRAD;
	const int64_t actions = (int64_t)masks.size() / rows;
	torch::Tensor x = Features(torch::from_blob(const_cast<float*>(obs.data()), { (int64_t)rows, (int64_t)obsSize }).clone());
	torch::Tensor logits = (*models)["policy"]->Forward(x, false).reshape({ (int64_t)rows, actions });
	const torch::Tensor allowed =
		torch::from_blob(const_cast<uint8_t*>(masks.data()), { (int64_t)rows, actions }, torch::kUInt8).to(torch::kBool);
	const torch::Tensor probs = torch::softmax(logits.masked_fill(allowed.logical_not(), -1e10f), -1).contiguous();
	return std::vector<float>(probs.data_ptr<float>(), probs.data_ptr<float>() + probs.numel());
}

std::vector<float> GGL::InferUnit::Values(const std::vector<float>& obs, int rows) {
	RG_ASSERT(valueModel);
	RG_NO_GRAD;
	torch::Tensor x = Features(torch::tensor(obs).reshape({ (int64_t)rows, (int64_t)obsSize }));
	const torch::Tensor v = valueModel->Forward(x, false).reshape({ -1 }).contiguous();
	return std::vector<float>(v.data_ptr<float>(), v.data_ptr<float>() + v.numel());
}

torch::Tensor GGL::InferUnit::Features(torch::Tensor obs) {
	if (encoder) obs = encoder(obs);
	if ((*models)["shared_head"]) obs = (*models)["shared_head"]->Forward(obs, false);
	return obs;
}

GGL::InferUnit::~InferUnit() = default;
