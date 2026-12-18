// Native implementation of the DeFormer v1 checkpoint architecture.
// https://github.com/facebookresearch/DeFormer
#include "model.h"
#ifdef DEFORMER_MLX
#include "mlxnetwork.h"
#endif

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <ATen/ATen.h>
#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/serialization/import_read.h>

namespace deformer {
using at::Tensor;
using std::string;
using std::to_string;

namespace {
constexpr int fftSize = 4096;
constexpr int hop = 1024;
constexpr const char* names[] = {
    "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"
};

struct Level {
    Tensor skip;
    std::array<int, 3> bins;
    std::array<int64_t, 3> reduced;
};

c10::impl::GenericDict readCheckpoint(const string& path)
{
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > 1024 * 1024 * 1024) {
        throw std::runtime_error("Choose a readable DeFormer v1 checkpoint (.pt).");
    }
    // Stream the weights to CPU regardless of the device used for training.
    // The user must supply a trusted release checkpoint.
    file.seekg(0);
    caffe2::serialize::PyTorchStreamReader reader(&file);
    return torch::jit::readArchiveAndTensors("data", "", "", std::nullopt, std::nullopt,
                                            at::Device(at::kCPU), reader).toGenericDict();
}
}

Model::Model(const string& path, const string& backend)
{
    // Keep the complex FFT boundary on CPU. Only the real-valued network
    // moves to the selected accelerator.
    if (backend == "auto" || backend == "gpu") {
        if (at::hasCUDA() && at::getNumGPUs() > 0) {
            m_device = at::kCUDA;
        } else if (at::hasMPS()) {
            m_device = at::kMPS;
        } else if (backend == "gpu") {
            throw std::runtime_error("No compatible CUDA or Apple Metal device. Choose CPU.");
        }
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown DeFormer device.");
    }
    auto checkpoint = readCheckpoint(path);
    auto config = checkpoint.at("config").toGenericDict();
    m_length = config.at("segment_samples").toInt();
    m_blocks = config.at("n_demix_layers").toInt();
    m_levels = static_cast<int64_t>(config.at("dims").toList().size()) - 1;
    auto sources = config.at("sources").toList();
    if (checkpoint.at("format_version").toInt() != 1 || config.at("sample_rate").toInt() != 44100
        || config.at("audio_channels").toInt() != 2 || config.at("nfft").toInt() != fftSize
        || config.at("hop_size").toInt() != hop || sources.size() != slots
        || m_length < fftSize || m_length > 176400 || m_length % 2
        || (m_levels != 2 && m_levels != 3) || m_blocks < 1 || m_blocks > 12) {
        throw std::runtime_error("Unsupported DeFormer model configuration.");
    }
    for (int i = 0; i < slots; ++i) {
        if (sources.get(i).toStringRef() != names[i]) {
            throw std::runtime_error("Unexpected DeFormer stem order.");
        }
    }
    auto ratios = config.at("band_ratios").toList();
    auto stridesInFile = config.at("band_strides").toList();
    auto depthsInFile = config.at("band_depths").toList();
    auto kernels = config.at("band_kernels").toList();
    for (int i = 0; i < 3; ++i) {
        if (stridesInFile.get(i).toInt() != strides[i] || depthsInFile.get(i).toInt() != depths[i]
            || kernels.get(i).toInt() != (i == 0 ? 3 : strides[i]) || ratios.get(i).toDouble() != bandRatios[i]) {
            throw std::runtime_error("Unsupported DeFormer filter bank.");
        }
    }
    auto weights = checkpoint.at("model").toGenericDict();
#ifdef DEFORMER_MLX
    if (backend == "auto" && m_device.is_mps() && MlxNetwork::available()) {
        m_mlx = std::make_unique<MlxNetwork>(*this, weights);
        return;
    }
#endif
    for (const auto& item : weights) {
        m_weights.emplace(item.key().toStringRef(), item.value().toTensor().to(m_device, at::kFloat));
    }
}

Model::~Model() = default;

std::array<int, 3> Model::bandSizes(int bins)
{
    const int low = std::ceil(bins * bandRatios[0]);
    const int mid = std::ceil(bins * (bandRatios[0] + bandRatios[1]));
    return { low, mid - low, bins - mid };
}

int Model::padding(int band, int size)
{
    const int stride = strides[band];
    return band == 0 ? 2 : (stride - size % stride) % stride;
}

Tensor Model::synthesize(const Tensor& packed, const Tensor& window) const
{
    auto wave = at::istft(at::view_as_complex(packed), fftSize, hop, fftSize, window, true, true);
    return wave.narrow(1, 0, m_length);
}

void Model::checkCancelled() const
{
    if (cancelled) {
        throw std::runtime_error("Separation cancelled.");
    }
}

const Tensor& Model::param(const string& key) const
{
    const auto it = m_weights.find(key);
    if (it == m_weights.end()) {
        throw std::runtime_error("Missing DeFormer parameter: " + key);
    }
    return it->second;
}

Tensor Model::linear(const string& layer, const Tensor& input) const
{
    return at::linear(input, param(layer + ".weight"), param(layer + ".bias"));
}

Tensor Model::normalize(const string& layer, const Tensor& input) const
{
    return at::layer_norm(input, { input.size(-1) }, param(layer + ".weight"), param(layer + ".bias"));
}

Tensor Model::mixBand(const string& layer, Tensor input, int depth) const
{
    // Each frequency row has a separate temporal convolution.
    const auto bins = input.size(2);
    Tensor rows = input.transpose(1, 2).squeeze(0);
    for (int i = 0; i < depth; ++i) {
        checkCancelled();
        const auto prefix = layer + ".layers." + to_string(i) + ".";
        const auto norm = [&](const string& id, const Tensor& x) {
            return at::group_norm(x, 1, param(prefix + id + ".weight"), param(prefix + id + ".bias"));
        };
        const auto conv = [&](const string& id, const Tensor& x, int64_t groups = 1) {
            const Tensor& w = param(prefix + id + ".weight");
            return at::conv1d(x, w, param(prefix + id + ".bias"), 1, w.size(2) / 2, 1, groups);
        };
        auto gate = at::glu(conv("expand", norm("norm_in", rows)), 1);
        auto hidden = norm("norm_hidden", conv("depthwise", gate, gate.size(1)));
        rows = rows + conv("project", hidden * hidden.sigmoid());
    }
    return at::gelu(rows.view({ 1, bins, -1, rows.size(2) }).transpose(1, 2));
}

// rows: [batch, stream count * tokens per stream, channels]. Keep complete
// sequences intact but batch independent rows to bound attention/MLP scratch.
void Model::attention(const string& layer, Tensor rows, int64_t tokensPerStream, bool mlp) const
{
    const string prefix = layer + ".";
    const string ff = layer.substr(0, layer.rfind('.')) + ".mlp.";
    const int64_t width = rows.size(2);
    const int64_t length = rows.size(1);
    const int64_t head = param(prefix + "attn.q_norm.scale").numel();
    if (head <= 0 || head % 4 || width % head) {
        throw std::runtime_error("Invalid DeFormer attention dimensions.");
    }

    // FIS-RoPE has both an absolute position and a position within a stream.
    auto position = at::arange(length, at::kFloat);
    auto axes = at::stack({ position, position.remainder(tokensPerStream) }, 1);
    auto frequency = 1.0 / at::pow(10000.0, at::arange(0, head / 2, 2, at::kFloat) / (head / 2));
    auto phase = (axes.unsqueeze(-1) * frequency).flatten(1).repeat_interleave(2, 1);
    const auto cosine = phase.cos().to(m_device);
    const auto sine = phase.sin().to(m_device);

    const auto rotate = [&](Tensor x, const string& scale) {
        auto rms = (x.square().mean(-1, true) + 1e-6).rsqrt();
        x = x * rms * param(prefix + scale);
        auto pairs = x.unflatten(-1, { head / 2, 2 });
        auto rotated = at::stack({ -pairs.select(-1, 1), pairs.select(-1, 0) }, -1).flatten(-2);
        return x * cosine + rotated * sine;
    };
    const int64_t batch = std::max<int64_t>(1, 4096 / length);
    for (auto part : rows.split(batch, 0)) {
        checkCancelled();
        auto qkv = linear(prefix + "attn.qkv", normalize(prefix + "norm", part))
                   .view({ part.size(0), length, 3, width / head, head }).permute({ 2, 0, 3, 1, 4 });
        auto q = rotate(qkv[0], "attn.q_norm.scale");
        auto k = rotate(qkv[1], "attn.k_norm.scale");
        auto out = at::scaled_dot_product_attention(q, k, qkv[2]);
        part.add_(linear(prefix + "attn.out", out.transpose(1, 2).reshape_as(part)));
        if (mlp) {
            auto hidden = linear(ff + "mlp.0", normalize(ff + "norm", part));
            part.add_(linear(ff + "mlp.2", at::gelu(hidden)));
        }
    }
}

Tensor Model::separate(const Tensor& stereo, const std::vector<int>& stems)
{
    progress = 0;
    checkCancelled();
    // Pad to the next odd number of hops, then STFT adds the center frame.
    const int64_t padded = ((m_length / hop + 1) | 1) * hop;
    const auto window = at::ones({ fftSize });
    auto spectrum = at::stft(at::constant_pad_nd(stereo, { 0, padded - m_length }), fftSize, hop, fftSize,
                             window, true, "reflect", true, true, true);
#ifdef DEFORMER_MLX
    if (m_mlx) {
        return m_mlx->separate(spectrum, window, stems);
    }
#endif
    const auto times = spectrum.size(2);
    Tensor x = at::view_as_real(spectrum).permute({ 0, 3, 1, 2 }).reshape({ 1, 4, -1, times }).to(m_device);

    // Encode once. Remember both sides of every band split for exact center
    // cropping after the transposed convolutions.
    std::vector<Level> levels(m_levels);
    for (int i = 0; i < m_levels; ++i) {
        auto& level = levels[i];
        const auto encoder = "encoder." + to_string(i) + ".";
        level.bins = bandSizes(x.size(2));
        std::vector<Tensor> bands;
        int64_t start = 0;
        for (int j = 0; j < 3; ++j) {
            const string conv = encoder + "band_convs." + to_string(j);
            const int stride = strides[j];
            const int size = level.bins[j];
            const int pad = padding(j, size);
            auto data = at::constant_pad_nd(x.narrow(2, start, size), { 0, 0, pad / 2, pad - pad / 2 });
            auto filtered = at::conv2d(data, param(conv + ".weight"), param(conv + ".bias"), { stride, 1 });
            level.reduced[j] = filtered.size(2);
            bands.push_back(mixBand(encoder + "band_mixers." + to_string(j), filtered, depths[j]));
            start += size;
        }
        level.skip = at::cat(bands, 2);
        x = at::conv2d(level.skip, param(encoder + "merge.weight"), param(encoder + "merge.bias"), 1, 1);
    }

    // All slots interact in the bottleneck, even when only one is requested.
    const auto freq = x.size(2);
    const auto width = param("bottleneck.embed").size(-1);
    x = linear("bottleneck.expand", x.permute({ 0, 2, 3, 1 }))
        .view({ freq, times, slots, width }).permute({ 2, 0, 1, 3 });
    x.add_(param("bottleneck.embed"));
    // An approximate progress indicator for the long attention passes.
    const double work = 2 * m_blocks + stems.size();
    for (int i = 0; i < m_blocks; ++i) {
        const auto block = "bottleneck.blocks." + to_string(i);
        auto rows = x.transpose(0, 1).reshape({ freq, slots * times, width });
        attention(block + ".time_attn", rows, times, false);
        progress = (2 * i + 1) / work;
        x = rows.view({ freq, slots, times, width }).transpose(0, 1);
        rows = x.permute({ 2, 0, 1, 3 }).reshape({ times, slots * freq, width });
        attention(block + ".freq_attn", rows, freq, true);
        progress = (2 * i + 2) / work;
        x = rows.view({ times, slots, freq, width }).permute({ 1, 2, 0, 3 });
    }

    // Fusion and readout are independent across stems. Decode only what will
    // become tracks, one at a time, to limit peak decoder memory.
    std::vector<Tensor> output;
    for (const int stem : stems) {
        checkCancelled();
        auto decoded = linear("bottleneck.contract", x[stem]) * param("bottleneck.affine_scale")[stem]
                       + param("bottleneck.affine_shift")[stem];
        decoded = decoded.permute({ 2, 0, 1 }).unsqueeze(0);
        for (int i = 0; i < m_levels; ++i) {
            const auto& level = levels[m_levels - i - 1];
            const auto fusion = "fusions." + to_string(i);
            const auto bins = decoded.size(2);
            const auto channels = decoded.size(1);
            auto joined = at::stack({ decoded, level.skip }, 1).permute({ 0, 3, 1, 4, 2 })
                          .reshape({ bins, 2 * times, channels });
            attention(fusion + ".attn", joined, times, true);
            auto paired = joined.view({ bins, 2, times, channels }).transpose(1, 2).reshape({ bins, times, 2 * channels });
            auto merged = linear(fusion + ".proj", paired).permute({ 2, 0, 1 }).unsqueeze(0);

            string layer = "upsamplers." + to_string(i);
            if (i == m_levels - 1) {
                layer += ".slots." + to_string(stem);
            }
            std::vector<Tensor> bands;
            int64_t start = 0;
            for (int j = 0; j < 3; ++j) {
                auto conv = layer + ".band_convs." + to_string(j);
                auto up = at::conv_transpose2d(merged.narrow(2, start, level.reduced[j]),
                                               param(conv + ".weight"), param(conv + ".bias"), { strides[j], 1 });
                bands.push_back(up.narrow(2, (up.size(2) - level.bins[j]) / 2, level.bins[j]));
                start += level.reduced[j];
            }
            decoded = at::cat(bands, 2);
        }
        auto packed = decoded.cpu().reshape({ 2, 2, -1, times }).permute({ 0, 2, 3, 1 }).contiguous();
        output.push_back(synthesize(packed, window));
        progress = (2 * m_blocks + output.size()) / work;
    }
    return at::stack(output);
}
}
