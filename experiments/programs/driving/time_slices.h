// Without Culkan, the GPU runs Vulkan and CUDA in turns. On a Jetson, a program can choose how often each of them has a
// turn, and how long it is. So this is the best that one can do without Culkan.
//
// Both have some "time-slice groups" (TSGs), which are open files of this process. The two calls come from NVIDIA's
// public kernel driver nvgpu (include/uapi/linux/nvgpu.h).
#pragma once

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <sys/ioctl.h>

namespace bench {

inline std::set<int> time_slice_groups() {
    std::set<int> groups;
    for (const auto &file : std::filesystem::directory_iterator("/proc/self/fd")) {
        std::error_code closed; // The directory lists the file that is used to read it, too.
        if (std::filesystem::read_symlink(file, closed).string().find("-tsg") != std::string::npos)
            groups.insert(std::stoi(file.path().filename()));
    }
    return groups;
}

struct Turns {
    std::string priority;     // "low", "medium" or "high": how often. Without a name, it stays as it is.
    uint32_t    microseconds; // from 1000 to 50000: how long. With 0, it stays as it is.

    // Vulkan and CUDA set both themselves when they start, so do this afterwards.
    void apply_to(const std::set<int> &groups) const {
        std::optional<uint32_t> level;
        for (uint32_t i = 0; i < 3; i++)
            if (priority == std::array{"low", "medium", "high"}[i]) level = i;
        struct Value {
            uint32_t value, reserved;
        };
        const auto set = [](int group, unsigned long what, uint32_t to) {
            Value value{to, 0};
            if (ioctl(group, what, &value) == 0) return;
            std::fprintf(stderr, "cannot change the time slices: %s\n", std::strerror(errno));
            std::exit(1);
        };
        for (const int group : groups) {
            if (level) set(group, _IOW('T', 8, Value), *level);
            if (microseconds) set(group, _IOW('T', 9, Value), microseconds);
        }
    }
};

} // namespace bench
