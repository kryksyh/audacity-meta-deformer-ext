// DeFormer v1 for Apple Silicon. MLX stores channels on the last axis.
#include "mlxnetwork.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <ATen/ATen.h>
#include <mlx/device.h>
#include <mlx/fast.h>
#include <mlx/memory.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

namespace deformer {
namespace mx = mlx::core;
using mx::array;
using std::string;
using std::to_string;

namespace {
array toHalf(const at::Tensor& tensor)
{
    auto data = tensor.contiguous();
    mx::Shape shape(data.sizes().begin(), data.sizes().end());
    return mx::astype(array(data.data_ptr<float>(), shape), mx::float16);
}

array gelu(const array& x)
{
    return x * (array(1.f, x.dtype()) + mx::erf(x / array(std::sqrt(2.f), x.dtype()))) / array(2.f, x.dtype());
}

array rowRange(const array& x, int start, int count)
{
    return mx::slice(x, { start, 0, 0 }, { start + count, x.shape(1), x.shape(2) });
}
}

bool Model::MlxNetwork::available()
{
    return mx::is_available(mx::Device::gpu);
}

Model::MlxNetwork::MlxNetwork(Model& model, const c10::impl::GenericDict& weights)
    : m_model(model)
{
    std::vector<array> pending;
    for (const auto& item : weights) {
        const auto& name = item.key().toStringRef();
        auto value = toHalf(item.value().toTensor().to(at::kFloat));
        if (name.ends_with(".weight")) {
            if (value.ndim() == 4) {
                value = name.starts_with("upsamplers.") ? mx::transpose(value, { 1, 2, 3, 0 })
                                                        : mx::transpose(value, { 0, 2, 3, 1 });
            } else if (value.ndim() == 3) {
                value = mx::transpose(value, { 0, 2, 1 });
            }
        }
        m_weights.emplace(name, value);
        pending.push_back(value);
    }
    // Audacity can use a different worker for the first window.
    mx::eval(std::move(pending));
}

Model::MlxNetwork::~MlxNetwork()
{
    m_weights.clear();
    mx::clear_cache();
}

const array& Model::MlxNetwork::param(const string& key) const
{
    const auto it = m_weights.find(key);
    if (it == m_weights.end()) {
        throw std::runtime_error("Missing DeFormer parameter: " + key);
    }
    return it->second;
}

array Model::MlxNetwork::linear(const string& layer, const array& x) const
{
    return mx::addmm(param(layer + ".bias"), x, mx::transpose(param(layer + ".weight")));
}

array Model::MlxNetwork::mixBand(const string& layer, array rows, int depth) const
{
    for (int i = 0; i < depth; ++i) {
        m_model.checkCancelled();
        const auto prefix = layer + ".layers." + to_string(i) + ".";
        const auto norm = [&](const string& id, const array& x) {
            auto flat = mx::reshape(x, { x.shape(0), -1 });
            auto y = mx::fast::layer_norm(flat, std::nullopt, std::nullopt, 1e-5f);
            return mx::reshape(y, x.shape()) * param(prefix + id + ".weight") + param(prefix + id + ".bias");
        };
        const auto conv = [&](const string& id, const array& x, int groups = 1) {
            const auto& w = param(prefix + id + ".weight");
            return mx::conv1d(x, w, 1, w.shape(1) / 2, 1, groups) + param(prefix + id + ".bias");
        };
        auto gate = mx::split(conv("expand", norm("norm_in", rows)), 2, -1);
        auto filtered = conv("depthwise", gate[0] * mx::sigmoid(gate[1]), gate[0].shape(-1));
        auto hidden = norm("norm_hidden", filtered);
        rows = rows + conv("project", hidden * mx::sigmoid(hidden));
    }
    return gelu(rows);
}

array Model::MlxNetwork::attention(const string& layer, const array& rows, int tokensPerStream, bool mlp) const
{
    const string prefix = layer + ".attn.";
    const string ff = layer.substr(0, layer.rfind('.')) + ".mlp.";
    const int width = rows.shape(2);
    const int length = rows.shape(1);
    const int head = param(prefix + "q_norm.scale").size();
    if (head <= 0 || head % 4 || width % head) {
        throw std::runtime_error("Invalid DeFormer attention dimensions.");
    }

    const auto norm = [&](const string& key, const array& x) {
        return mx::fast::layer_norm(x, param(key + ".weight"), param(key + ".bias"), 1e-5f);
    };
    const auto rotate = [&](const array& x, const string& scale) {
        // The second half of each head restarts at each stream boundary.
        auto halves = mx::split(mx::fast::rms_norm(x, param(prefix + scale), 1e-6f), 2, -1);
        auto local = mx::reshape(halves[1], { -1, tokensPerStream, head / 2 });
        auto absolute = mx::fast::rope(halves[0], head / 2, true, 10000.f, 1.f, 0);
        local = mx::fast::rope(local, head / 2, true, 10000.f, 1.f, 0);
        return mx::concatenate({ absolute, mx::reshape(local, halves[1].shape()) }, -1);
    };

    const int batch = std::max(1, 16384 / length);
    std::vector<array> parts;
    for (int start = 0; start < rows.shape(0); start += batch) {
        m_model.checkCancelled();
        auto part = rowRange(rows, start, std::min(batch, rows.shape(0) - start));
        auto qkv = linear(prefix + "qkv", norm(layer + ".norm", part));
        qkv = mx::reshape(qkv, { part.shape(0), length, 3, width / head, head });
        auto values = mx::unstack(mx::transpose(qkv, { 2, 0, 3, 1, 4 }), 0);
        auto q = rotate(values[0], "q_norm.scale");
        auto k = rotate(values[1], "k_norm.scale");
        auto out = mx::fast::scaled_dot_product_attention(q, k, values[2], 1.f / std::sqrt(float(head)));
        part = part + linear(prefix + "out", mx::reshape(mx::swapaxes(out, 1, 2), part.shape()));
        if (mlp) {
            auto hidden = linear(ff + "mlp.0", norm(ff + "norm", part));
            part = part + linear(ff + "mlp.2", gelu(hidden));
        }
        mx::async_eval(part);
        parts.push_back(part);
    }
    auto result = mx::concatenate(parts, 0);
    mx::eval(result);
    // Release unused Metal buffers without changing the process-wide cache limit.
    if (mx::get_cache_memory() > (1ULL << 30)) {
        mx::clear_cache();
    }
    return result;
}

array Model::MlxNetwork::encode(array x, std::vector<Level>& levels) const
{
    for (int i = 0; i < m_model.m_levels; ++i) {
        const auto encoder = "encoder." + to_string(i) + ".";
        auto bins = bandSizes(x.shape(0));
        std::array<int, 3> reduced;
        std::vector<array> bands;
        int start = 0;
        for (int j = 0; j < 3; ++j) {
            const auto conv = encoder + "band_convs." + to_string(j);
            const int pad = padding(j, bins[j]);
            auto band = mx::pad(rowRange(x, start, bins[j]), { 0 }, { pad / 2 }, { pad - pad / 2 });
            auto filtered = mx::conv2d(mx::expand_dims(band, 0), param(conv + ".weight"), { strides[j], 1 });
            auto rows = mx::squeeze(filtered, 0) + param(conv + ".bias");
            reduced[j] = rows.shape(0);
            bands.push_back(mixBand(encoder + "band_mixers." + to_string(j), rows, depths[j]));
            start += bins[j];
        }
        auto skip = mx::concatenate(bands, 0);
        levels.push_back({ skip, bins, reduced });
        auto merged = mx::conv2d(mx::expand_dims(skip, 0), param(encoder + "merge.weight"), { 1, 1 }, { 1, 1 });
        x = mx::squeeze(merged, 0) + param(encoder + "merge.bias");
        mx::eval(skip, x);
    }
    return x;
}

array Model::MlxNetwork::decode(array x, const std::vector<Level>& levels, int stem) const
{
    x = linear("bottleneck.contract", x) * mx::take(param("bottleneck.affine_scale"), stem, 0)
        + mx::take(param("bottleneck.affine_shift"), stem, 0);
    for (int i = 0; i < m_model.m_levels; ++i) {
        const auto& level = levels[m_model.m_levels - i - 1];
        const auto fusion = "fusions." + to_string(i);
        const int bins = x.shape(0);
        const int times = x.shape(1);
        const int channels = x.shape(2);
        auto joined = attention(fusion + ".attn", mx::concatenate({ x, level.skip }, 1), times, true);
        auto paired = mx::swapaxes(mx::reshape(joined, { bins, 2, times, channels }), 1, 2);
        x = linear(fusion + ".proj", mx::reshape(paired, { bins, times, 2 * channels }));

        auto layer = "upsamplers." + to_string(i);
        if (i == m_model.m_levels - 1) {
            layer += ".slots." + to_string(stem);
        }
        std::vector<array> bands;
        int start = 0;
        for (int j = 0; j < 3; ++j) {
            auto conv = layer + ".band_convs." + to_string(j);
            auto band = mx::expand_dims(rowRange(x, start, level.reduced[j]), 0);
            auto up = mx::conv_transpose2d(band, param(conv + ".weight"), { strides[j], 1 });
            auto rows = mx::squeeze(up, 0) + param(conv + ".bias");
            bands.push_back(rowRange(rows, (rows.shape(0) - level.bins[j]) / 2, level.bins[j]));
            start += level.reduced[j];
        }
        x = mx::concatenate(bands, 0);
    }
    return x;
}

at::Tensor Model::MlxNetwork::separate(const at::Tensor& spectrum, const at::Tensor& window, const std::vector<int>& stems) const
{
    const int times = spectrum.size(2);
    auto input = at::view_as_real(spectrum).permute({ 1, 2, 0, 3 }).flatten(2);
    std::vector<Level> levels;
    auto x = encode(toHalf(input), levels);
    const int freq = x.shape(0);
    const int width = param("bottleneck.embed").shape(-1);
    x = mx::reshape(linear("bottleneck.expand", x), { freq, times, slots, width });
    x = mx::transpose(x, { 2, 0, 1, 3 }) + param("bottleneck.embed");
    mx::eval(x);

    const double work = 2 * m_model.m_blocks + stems.size();
    for (int i = 0; i < m_model.m_blocks; ++i) {
        const auto block = "bottleneck.blocks." + to_string(i);
        auto rows = mx::reshape(mx::swapaxes(x, 0, 1), { freq, slots * times, width });
        rows = attention(block + ".time_attn", rows, times, false);
        m_model.progress = (2 * i + 1) / work;
        x = mx::transpose(mx::reshape(rows, { freq, slots, times, width }), { 2, 1, 0, 3 });
        rows = attention(block + ".freq_attn", mx::reshape(x, { times, slots * freq, width }), freq, true);
        m_model.progress = (2 * i + 2) / work;
        x = mx::transpose(mx::reshape(rows, { times, slots, freq, width }), { 1, 2, 0, 3 });
    }

    std::vector<at::Tensor> output;
    for (const int stem : stems) {
        m_model.checkCancelled();
        auto decoded = decode(mx::take(x, stem, 0), levels, stem);
        if (decoded.shape() != mx::Shape{ static_cast<int>(spectrum.size(1)), times, 4 }) {
            throw std::runtime_error("Invalid DeFormer output dimensions.");
        }
        auto data = mx::contiguous(mx::astype(decoded, mx::float32));
        mx::eval(data);
        auto packed = at::from_blob(data.data<float>(), { spectrum.size(1), times, 2, 2 }, at::kFloat);
        output.push_back(m_model.synthesize(packed.permute({ 2, 0, 1, 3 }).contiguous(), window));
        m_model.progress = (2 * m_model.m_blocks + output.size()) / work;
    }
    return at::stack(output);
}
}
