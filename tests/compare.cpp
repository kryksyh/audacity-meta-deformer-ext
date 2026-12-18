// Drive the same native ABI as Audacity, in a process without Python.
#include "nativeextension.h"

#include <algorithm>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Samples = std::vector<float>;

ext_value text(const char* s)
{
    ext_value value{};
    value.type = EXT_VALUE_STRING;
    value.as_string = s;
    return value;
}

ext_value number(double n)
{
    ext_value value{};
    value.type = EXT_VALUE_NUMBER;
    value.as_number = n;
    return value;
}

ext_value channel(Samples& samples, size_t start, size_t size)
{
    ext_value value{};
    value.type = EXT_VALUE_BUFFER;
    value.as_buffer = { samples.data() + start, size * sizeof(float) };
    return value;
}

ext_value call(const char* op, std::initializer_list<ext_value> args)
{
    ext_value result{};
    if (extension_dispatch_v0(op, args.begin(), args.size(), &result) != EXT_STATUS_OK) {
        throw std::runtime_error(result.type == EXT_VALUE_STRING ? result.as_string : op);
    }
    return result;
}

int main(int argc, char** argv)
try {
    if (argc != 7) {
        throw std::runtime_error("usage: compare checkpoint input output channels mask device");
    }
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    const int channels = std::stoi(argv[4]);
    const int mask = std::stoi(argv[5]);
    const size_t frames = input.tellg() / (channels * sizeof(float));
    std::vector<Samples> data(channels, Samples(frames));
    input.seekg(0);
    for (auto& samples : data) {
        if (!input.read(reinterpret_cast<char*>(samples.data()), frames * sizeof(float))) {
            throw std::runtime_error("Failed to read input");
        }
    }
    std::vector<Samples> output;
    for (int stem = 0; stem < 12; ++stem) {
        if (mask & (1 << stem)) {
            output.emplace_back(frames);
            output.emplace_back(frames);
        }
    }
    // Audacity can load the weights and process the first window on different workers.
    auto job = std::async(std::launch::async, [&] {
        return call("load", { text(argv[1]), number(mask), text(argv[6]) });
    }).get();
    size_t pos = 0;
    size_t written = 0;
    bool done = false;
    while (!done) {
        size_t needed = call("capacity", { job }).as_number;
        while (pos < frames && needed) {
            const size_t count = std::min({ frames - pos, needed, size_t(65536) });
            auto left = channel(data[0], pos, count);
            if (channels == 1) {
                call("append", { job, left });
            } else {
                call("append", { job, left, channel(data[1], pos, count) });
            }
            pos += count;
            needed -= count;
        }
        done = needed > 0;
        ext_value last{};
        last.type = EXT_VALUE_BOOL;
        last.as_bool = done;
        const size_t available = call("advance", { job, last }).as_number;
        if (available > frames - written) {
            throw std::runtime_error("Too much output");
        }
        for (size_t i = 0; i < output.size(); i += 2) {
            for (size_t start = 0; start < available; start += 65536) {
                const auto count = std::min(available - start, size_t(65536));
                call("read", { job, number(i / 2), number(start), channel(output[i], written + start, count),
                              channel(output[i + 1], written + start, count) });
            }
        }
        written += available;
    }
    call("close", { job });
    if (written != frames) {
        throw std::runtime_error("Wrong number of frames");
    }
    std::ofstream file(argv[3], std::ios::binary);
    for (const auto& samples : output) {
        file.write(reinterpret_cast<const char*>(samples.data()), frames * sizeof(float));
    }
    return file.good() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
