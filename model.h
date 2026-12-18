#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <ATen/core/Tensor.h>

namespace deformer {
// A release checkpoint operates on exactly one stereo window at 44.1 kHz.
class Model
{
public:
    explicit Model(const std::string& path, const std::string& backend);
    ~Model();
    int64_t window() const { return m_length; }
    at::Tensor separate(const at::Tensor& stereo, const std::vector<int>& stems);
    std::atomic<double> progress{ 0 };
    std::atomic_bool cancelled{ false };

private:
    static constexpr int slots = 12;
    static constexpr double bandRatios[] = { 0.175, 0.392, 0.433 };
    static constexpr int strides[] = { 1, 4, 16 };
    static constexpr int depths[] = { 3, 2, 1 };
    static std::array<int, 3> bandSizes(int bins);
    static int padding(int band, int size);
    at::Tensor synthesize(const at::Tensor& packed, const at::Tensor& window) const;

    const at::Tensor& param(const std::string& key) const;
    at::Tensor linear(const std::string& layer, const at::Tensor& input) const;
    at::Tensor normalize(const std::string& layer, const at::Tensor& input) const;
    at::Tensor mixBand(const std::string& layer, at::Tensor input, int depth) const;
    void attention(const std::string& layer, at::Tensor rows, int64_t tokensPerStream, bool mlp) const;
    void checkCancelled() const;

    std::unordered_map<std::string, at::Tensor> m_weights;
#ifdef DEFORMER_MLX
    struct MlxNetwork;
    std::unique_ptr<MlxNetwork> m_mlx;
#endif
    c10::Device m_device{ at::kCPU };
    int64_t m_length = 0;
    int64_t m_levels = 0;
    int64_t m_blocks = 0;
};
}
