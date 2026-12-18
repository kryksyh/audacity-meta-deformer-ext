#include "nativeextension.h"
#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <string_view>

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>

namespace {
using at::Tensor;

void require(bool valid, const char* message)
{
    if (!valid) {
        throw std::runtime_error(message);
    }
}

int64_t number(const ext_value& value, int64_t limit)
{
    require(value.type == EXT_VALUE_NUMBER && value.as_number >= 0 && value.as_number <= limit
            && std::trunc(value.as_number) == value.as_number, "Invalid numeric argument.");
    return static_cast<int64_t>(value.as_number);
}

int64_t frames(const ext_value& buffer)
{
    require(buffer.type == EXT_VALUE_BUFFER && buffer.as_buffer.data && buffer.as_buffer.size > 0
            && buffer.as_buffer.size <= 65536 * sizeof(float) && buffer.as_buffer.size % sizeof(float) == 0,
            "Expected a channel of float samples.");
    return buffer.as_buffer.size / sizeof(float);
}

// The host serializes calls for each job, except for progress and cancellation. Calls to
// load and advance are scheduled on Audacity's native worker pool.
class Job
{
public:
    Job(const char* path, int mask, const char* device)
        : model(path, device), length(model.window()), input(at::zeros({ 2, length + length / 2 })),
          window(at::hann_window(length, true, at::kFloat).clamp_min_(0.01))
    {
        for (int stem = 0; stem < 12; ++stem) {
            if (mask & (1 << stem)) {
                stems.push_back(stem);
            }
        }
        sum = at::zeros({ static_cast<int64_t>(stems.size()), 2, input.size(1) });
        weight = at::zeros({ input.size(1) });
    }

    int64_t capacity() const { return (first ? length : input.size(1)) - used; }

    void append(const ext_value& left, const ext_value& right)
    {
        const auto count = frames(left);
        require(frames(right) == count && count <= capacity(), "Invalid DeFormer input size.");
        std::memcpy(input[0].data_ptr<float>() + used, left.as_buffer.data, count * sizeof(float));
        std::memcpy(input[1].data_ptr<float>() + used, right.as_buffer.data, count * sizeof(float));
        used += count;
    }

    int64_t advance(bool final)
    {
        require(used > 0 && (final || !capacity()), "Select a non-empty audio range.");
        // Delay output by one window. If the final hop is short, the last
        // window must end at EOF and may overlap more than half the previous one.
        const auto offset = first ? 0 : used - length;
        if (first || offset > 0) {
            auto separated = model.separate(input.narrow(1, offset, length), stems);
            sum.narrow(2, offset, length).addcmul_(separated, window);
            weight.narrow(0, offset, length).add_(window);
        }
        const auto count = final ? used : offset;
        output = sum.narrow(2, 0, count) / weight.narrow(0, 0, count);
        require(at::isfinite(output).all().item<bool>(), "DeFormer returned invalid audio.");
        if (!final && count) {
            for (auto* buffer : { &input, &sum, &weight }) {
                auto tail = buffer->narrow(-1, count, length).clone();
                buffer->zero_().narrow(-1, 0, length).copy_(tail);
            }
        }
        used -= count;
        first = false;
        return count;
    }

    void read(int64_t index, int64_t start, const ext_value& left, const ext_value& right) const
    {
        const auto count = frames(left);
        require(output.defined() && index < output.size(0) && frames(right) == count && start + count <= output.size(2),
                "Invalid DeFormer output range.");
        const auto audio = output[index];
        std::memcpy(left.as_buffer.data, audio[0].data_ptr<float>() + start, count * sizeof(float));
        std::memcpy(right.as_buffer.data, audio[1].data_ptr<float>() + start, count * sizeof(float));
    }

    deformer::Model model;

private:
    const int64_t length;
    std::vector<int> stems;
    Tensor input;
    Tensor window;
    Tensor sum;
    Tensor weight;
    Tensor output;
    int64_t used = 0;
    bool first = true;
};
}

extern "C" EXT_EXPORT int32_t extension_dispatch_v0(const char* call, const ext_value* args, uint32_t count, ext_value* result)
{
    if (!call || !args || !count || !result) {
        return EXT_STATUS_INVALID_ARGUMENT;
    }
    *result = {};
    try {
        c10::InferenceMode guard;
        const std::string_view op(call);
        if (op == "load" && count == 3 && args[2].type == EXT_VALUE_STRING && args[2].as_string
            && args[0].type == EXT_VALUE_STRING && args[0].as_string) {
            const auto mask = number(args[1], 4095);
            require(mask != 0, "Choose at least one stem.");
            result->as_object = new Job(args[0].as_string, static_cast<int>(mask), args[2].as_string);
            result->type = EXT_VALUE_OBJECT;
            return EXT_STATUS_OK;
        }
        if (args[0].type != EXT_VALUE_OBJECT || !args[0].as_object) {
            return EXT_STATUS_INVALID_ARGUMENT;
        }
        auto* job = static_cast<Job*>(args[0].as_object);
        if (op == "capacity" && count == 1) {
            result->type = EXT_VALUE_NUMBER;
            result->as_number = job->capacity();
        } else if (op == "append" && (count == 2 || count == 3)) {
            job->append(args[1], args[count - 1]);
        } else if (op == "advance" && count == 2 && args[1].type == EXT_VALUE_BOOL) {
            result->type = EXT_VALUE_NUMBER;
            result->as_number = job->advance(args[1].as_bool);
        } else if (op == "read" && count == 5) {
            job->read(number(args[1], 11), number(args[2], job->model.window() * 3 / 2), args[3], args[4]);
        } else if (op == "progress" && count == 1) {
            result->type = EXT_VALUE_NUMBER;
            result->as_number = job->model.progress.load();
        } else if (op == "cancel" && count == 1) {
            job->model.cancelled = true;
        } else if (op == "close" && count == 1) {
            delete job;
        } else {
            return EXT_STATUS_UNKNOWN_CALL;
        }
        return EXT_STATUS_OK;
    } catch (const std::exception& e) {
        static thread_local std::string message;
        message = e.what();
        message.resize(std::min(message.size(), message.find('\n')));
        result->type = EXT_VALUE_STRING;
        result->as_string = message.c_str();
        return EXT_STATUS_ERROR;
    } catch (...) {
        return EXT_STATUS_ERROR;
    }
}
