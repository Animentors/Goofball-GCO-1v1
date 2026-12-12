#pragma once

// buta's attention encoder (src/rl/attention_encoder.cpp) for the bot, in plain LibTorch ops: 2v2, 3v3 and uneven
// models since 2026-12-12 read the frame through it instead of a shared MLP head. buta's export writes ENCODER.pt (the
// weights and the token layout) next to POLICY.lt, and checks this file's output against the model's, so the two stay
// the same. Header only, so buta's export includes it too.
//
// The frame is cut into tokens by kind (ball, pads, the own car, teammates, opponents), each kind with its own input
// Linear; a kind with at most one car is summed into one token. LayerNorm and LeakyReLU, then the own car's token
// attends over all of them (empty car slots masked). Out: the own car's token, what it attended to, then the obs floats
// after the frame (the scouting report), unchanged.

#include <torch/torch.h>
#include <ATen/ops/scaled_dot_product_attention.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct GoofballEncoder {
	int64_t dModel = 0, heads = 0, selfKind = 0, frameSize = 0, passthrough = 0;
	std::vector<int64_t> kindWidth, kindSlots, kindMerge, kindMaskable;
	std::vector<torch::Tensor> kindColumns, embedW, embedB;
	torch::Tensor lnW, lnB, queryW, queryB, kvW, kvB, projW, projB;

	int64_t ObsSize() const { return frameSize + passthrough; }
	int64_t OutSize() const { return 2 * dModel + passthrough; }

	static std::vector<int64_t> ToVec(const torch::Tensor& t) {
		const torch::Tensor c = t.to(torch::kInt64).contiguous();
		return std::vector<int64_t>(c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel());
	}

	// ENCODER.pt: a tensor archive. Layout tensors (int64): d_model, heads, self_kind, frame_size, passthrough,
	// columns, kind_width, kind_slots, kind_merge, kind_maskable. Weights: embeds.<k>.weight/bias, embed_ln.weight/bias,
	// query.*, key_value.*, proj.*, as buta names them.
	void Load(const std::filesystem::path& file) {
		torch::serialize::InputArchive a;
		a.load_from(file.string(), torch::kCPU);
		const auto get = [&](const std::string& key) {
			torch::Tensor t;
			a.read(key, t);
			return t;
		};
		dModel = get("d_model").item<int64_t>();
		heads = get("heads").item<int64_t>();
		selfKind = get("self_kind").item<int64_t>();
		frameSize = get("frame_size").item<int64_t>();
		passthrough = get("passthrough").item<int64_t>();
		const std::vector<int64_t> columns = ToVec(get("columns"));
		kindWidth = ToVec(get("kind_width"));
		kindSlots = ToVec(get("kind_slots"));
		kindMerge = ToVec(get("kind_merge"));
		kindMaskable = ToVec(get("kind_maskable"));
		size_t next = 0;
		kindColumns.clear(), embedW.clear(), embedB.clear();
		for (size_t k = 0; k < kindWidth.size(); k++) {
			const size_t n = (size_t)(kindWidth[k] * kindSlots[k]);
			kindColumns.push_back(torch::tensor(std::vector<int64_t>(columns.begin() + next, columns.begin() + next + n)));
			next += n;
			embedW.push_back(get("embeds." + std::to_string(k) + ".weight"));
			embedB.push_back(get("embeds." + std::to_string(k) + ".bias"));
		}
		lnW = get("embed_ln.weight"), lnB = get("embed_ln.bias");
		queryW = get("query.weight"), queryB = get("query.bias");
		kvW = get("key_value.weight"), kvB = get("key_value.bias");
		projW = get("proj.weight"), projB = get("proj.bias");
	}

	// obs [batch, ObsSize()] -> [batch, OutSize()].
	torch::Tensor Forward(const torch::Tensor& obs) const {
		const int64_t batch = obs.size(0), d = dModel, headDim = dModel / heads;
		std::vector<torch::Tensor> embedded, present;
		int64_t selfPos = 0, tokens = 0;
		bool anyMaskable = false;
		for (size_t k = 0; k < kindWidth.size(); k++) {
			torch::Tensor raw = obs.index_select(1, kindColumns[k]).reshape({ batch, kindSlots[k], kindWidth[k] });
			if (kindMerge[k] != 0 && kindSlots[k] > 1) raw = raw.sum(1, true);
			if ((int64_t)k == selfKind) selfPos = tokens;
			tokens += raw.size(1);
			embedded.push_back(torch::linear(raw, embedW[k], embedB[k]));
			const bool maskable = kindMaskable[k] != 0 && (int64_t)k != selfKind;
			anyMaskable = anyMaskable || maskable;
			present.push_back(maskable ? raw.abs().amax(-1) > 0 : torch::ones({ batch, raw.size(1) }, torch::kBool));
		}
		const torch::Tensor x = torch::leaky_relu(torch::layer_norm(torch::cat(embedded, 1), { d }, lnW, lnB, 1e-5), 0.01);
		const torch::Tensor self = x.select(1, selfPos);
		const torch::Tensor q = torch::linear(self, queryW, queryB).view({ batch, heads, 1, headDim });
		const torch::Tensor kv = torch::linear(x, kvW, kvB).view({ batch, tokens, 2, heads, headDim }).permute({ 2, 0, 3, 1, 4 });
		std::optional<torch::Tensor> mask;
		if (anyMaskable) mask = torch::cat(present, 1).view({ batch, 1, 1, tokens });
		const torch::Tensor attended = at::scaled_dot_product_attention(q, kv[0], kv[1], mask).reshape({ batch, d });
		std::vector<torch::Tensor> out = { self, torch::linear(attended, projW, projB) };
		if (passthrough > 0) out.push_back(obs.narrow(1, frameSize, passthrough));
		return torch::cat(out, -1);
	}
};
