#pragma once

#include "model.h"

#include <ATen/core/Dict.h>
#include <mlx/array.h>

namespace deformer {
struct Model::MlxNetwork {
    using Array = mlx::core::array;

    MlxNetwork(Model& model, const c10::impl::GenericDict& weights);
    ~MlxNetwork();
    static bool available();
    at::Tensor separate(const at::Tensor& spectrum, const at::Tensor& window, const std::vector<int>& stems) const;

private:
    struct Level {
        Array skip;
        std::array<int, 3> bins;
        std::array<int, 3> reduced;
    };

    const Array& param(const std::string& key) const;
    Array linear(const std::string& layer, const Array& x) const;
    Array mixBand(const std::string& layer, Array rows, int depth) const;
    Array attention(const std::string& layer, const Array& rows, int tokensPerStream, bool mlp) const;
    Array encode(Array x, std::vector<Level>& levels) const;
    Array decode(Array x, const std::vector<Level>& levels, int stem) const;

    Model& m_model;
    std::unordered_map<std::string, Array> m_weights;
};
}
