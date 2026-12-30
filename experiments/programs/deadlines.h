// What culkan_vr and culkan_driving have in common: tasks with a deadline. Rendering is one of them in both.
#pragma once

#include "gpu_work.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace bench {

// What a task has to do, and how long it took each time, from the moment at which it was due.
struct Task {
    double              period;    // in seconds. With 0, the next time is due when the last one is done.
    double              budget_ms; // Later than that is too late.
    std::vector<double> ms = {};

    double late_share() const {
        const auto late = std::ranges::count_if(ms, [this](double time) { return time > budget_ms; });
        return ms.empty() ? NAN : static_cast<double>(late) / static_cast<double>(ms.size());
    }
    double percentile(double share) const {
        if (ms.empty()) return NAN;
        std::vector<double> sorted = ms;
        std::ranges::sort(sorted);
        return sorted[static_cast<size_t>(share * static_cast<double>(sorted.size() - 1))];
    }
    void append_to(std::FILE *summary) const { // as n, p50, p90, p99, max and miss rate
        std::fprintf(summary, ",%zu,%.4f,%.4f,%.4f,%.4f,%.6f", ms.size(), percentile(0.5), percentile(0.9),
                     percentile(0.99), percentile(1), late_share());
    }
    void print(const char *name) const {
        std::printf("  %-22s %5zu times, half of them within %8.2f ms, 99%% within %8.2f ms. %6.2f%% are late\n", name,
                    ms.size(), percentile(0.5), percentile(0.99), late_share() * 100);
    }
};

// Renders on the beat. If a frame is late, the next one is still due when it was, and the time that is lost counts for
// it as well.
class Renderer {
public:
    Renderer(const Vulkan &vulkan, const Scene &scene)
        : vulkan_(vulkan), scene_(scene), commands_(vulkan.create_command_buffer(vulkan.create_command_pool())),
          fence_(vulkan.create_fence()) {}

    // Frames that are not measured are for warming up.
    void run(Task &task, double start, double seconds, bool measured) const {
        for (double due = start; due - start < seconds; due = task.period > 0 ? due + task.period : now()) {
            if (due > now()) sleep_until(due);
            render();
            if (measured) task.ms.push_back((now() - due) * 1e3);
        }
    }

private:
    void render() const {
        VkCommandBufferBeginInfo once{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        once.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(commands_, &once), "begin a frame");
        scene_.record(commands_);
        check(vkEndCommandBuffer(commands_), "end a frame");
        check(vkResetFences(vulkan_.device, 1, &fence_), "reset a fence");
        vulkan_.submit(commands_, fence_);
        vulkan_.wait(fence_);
    }

    const Vulkan         &vulkan_;
    const Scene          &scene_;
    const VkCommandBuffer commands_;
    const VkFence         fence_;
};

} // namespace bench
