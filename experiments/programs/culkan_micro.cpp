// The microbenchmark (section 7.2 of the paper): how fast are rendering and CUDA kernels next to each other?
//
// One process renders a scene and runs CUDA kernels. It measures three things after another: the scene alone, the
// kernels alone, and both at once. So every run brings its own reference, and the results are given relative to
// that.
//
// Graphics is measured as frames per second, not as the time that the GPU needs for a frame. If the GPU
// switches between two contexts, a kernel delays the start of the next frame without making the frame itself
// longer, so only the frame rate shows that.
//
// During the last part, the program can also change Culkan's setting now and then. This shows how long the call
// takes, and what happens to the frames.
#include "culkan_client.h"
#include "gpu_work.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <thread>
#include <vector>

using namespace bench;
using namespace std::chrono_literals;

namespace {

struct Options {
    std::string tag;
    std::string scene;
    uint32_t    width, height;
    uint32_t    rounds;        // of the loop in the shader
    uint32_t    warmup;        // frames that are not measured
    uint32_t    frames;        // with CUDA
    uint32_t    solo_frames;   // without
    uint32_t    waiting;       // How many frames are submitted at the same time?
    bool        cuda;          // Are there kernels next to the frames?
    uint32_t    cuda_blocks, cuda_rounds;
    uint32_t    cuda_waiting;  // How many kernels are launched at the same time?
    double      cuda_solo_seconds;
    uint32_t    change_every;  // so many frames, change the setting. 0 means never.
    std::vector<std::string> change_to; // one after another: quotas such as "48", or "intra-sm" and "inter-sm"
    std::string              summary_file, frames_file;
};

Options read_options(int count, char **values) {
    Arguments given(count, values);
    Options   o;
    o.tag               = given.text("--tag");
    o.scene             = given.text("--scene", "fragment");
    o.width             = given.count("--width", 1920);
    o.height            = given.count("--height", 1080);
    o.rounds            = given.count("--rounds", o.scene == "vertex" ? 20000 : 160000);
    o.warmup            = given.count("--warmup", 6);
    o.frames            = given.count("--frames", 120);
    o.solo_frames       = given.count("--solo-frames", 30);
    o.waiting           = given.count("--waiting", 2);
    o.cuda              = given.count("--cuda", 1) != 0;
    o.cuda_blocks       = given.count("--cuda-blocks", 4096);
    o.cuda_rounds       = given.count("--cuda-rounds", 60000);
    o.cuda_waiting      = given.count("--cuda-waiting", 8);
    o.cuda_solo_seconds = given.number("--cuda-solo-seconds", 0.6);
    o.change_every      = given.count("--change-every", 0);
    std::istringstream settings(given.text("--change-to"));
    for (std::string setting; std::getline(settings, setting, ',');) o.change_to.push_back(setting);
    o.summary_file = given.text("--summary");
    o.frames_file  = given.text("--frames-file");
    given.finish();
    if (o.change_to.empty()) o.change_every = 0;
    return o;
}

double percentile(std::vector<double> values, double share) {
    if (values.empty()) return NAN;
    std::ranges::sort(values);
    const double position = share * static_cast<double>(values.size() - 1);
    const size_t below    = static_cast<size_t>(position);
    const size_t above    = std::min(below + 1, values.size() - 1);
    return values[below] + (values[above] - values[below]) * (position - static_cast<double>(below));
}

// ---- CUDA ----

// Keeps the GPU busy with kernels from a thread of its own.
//
// There are always some that wait, and each is counted when it has finished. If the thread waited for a whole
// batch instead, the GPU would run dry at the end of each, and a short measurement might miss all of them.
class CudaLoad {
public:
    CudaLoad(const SpinKernel &kernel, uint32_t waiting) : kernel_(kernel) {
        for (uint32_t i = 0; i < waiting; i++) events_.push_back(kernel.create_event());
    }

    void start() {
        running_ = true;
        thread_  = std::thread([this] { run(); });
        std::this_thread::sleep_for(200ms); // until it runs evenly
    }
    void stop() {
        running_ = false;
        thread_.join();
    }
    unsigned long finished() const { return finished_; }

private:
    void run() {
        kernel_.use_in_this_thread();
        const auto launch = [this](CUevent event) {
            kernel_.launch();
            kernel_.record(event);
        };
        for (const CUevent event : events_) launch(event);
        for (size_t next = 0; running_; next = (next + 1) % events_.size()) {
            kernel_.wait(events_[next]);
            finished_++;
            launch(events_[next]);
        }
        kernel_.wait_for_all();
    }

    const SpinKernel          &kernel_;
    std::vector<CUevent>       events_;
    std::atomic<unsigned long> finished_ = 0;
    std::atomic<bool>          running_  = false;
    std::thread                thread_;
};

// ---- Culkan's setting ----

// Changes the setting during the measurement, and remembers what it is.
class Setting {
public:
    explicit Setting(const Options &options) : change_to_(options.change_to) {
        const culkan_status_t status = culkan_status();
        quota                        = status.partition == CULKAN_OFF ? 0 : status.quota;
        mode                         = status.partition == CULKAN_OFF ? "" : name_of(status.mode);
    }

    void change() {
        const std::string &to       = change_to_[calls++ % change_to_.size()];
        const auto         set_mode = CULKAN_FUNCTION(culkan_set_mode);
        const auto         set_quota = CULKAN_FUNCTION(culkan_set_quota);
        if (!set_mode || !set_quota) {
            std::fprintf(stderr, "--change-to only works with Culkan\n");
            std::exit(1);
        }
        const double before = now();
        if (to.ends_with("-sm")) {
            set_mode(to == "intra-sm" ? CULKAN_INTRA_SM : CULKAN_INTER_SM);
            mode = to;
        } else {
            quota = static_cast<unsigned>(set_quota(static_cast<unsigned>(std::stoul(to))));
        }
        seconds += now() - before;
    }

    unsigned    quota;
    std::string mode;
    unsigned    calls   = 0;
    double      seconds = 0; // that the calls have taken in total

private:
    const std::vector<std::string> &change_to_;
};

// ---- Frames ----

struct Frame {
    double      gpu_ms;  // How long did the GPU work on it?
    double      wall_ms; // from the submission until it was done
    double      done;    // when that was
    bool        after_change;
    unsigned    quota;
    std::string mode;
};

struct Frames {
    std::vector<Frame> all;

    // Both sides are measured from the end of the first frame until the end of the last.
    double        seconds = 0;
    unsigned long kernels = 0;
    double        from = 0, to = 0; // when that was

    double per_second() const { return static_cast<double>(all.size() - 1) / seconds; }

    std::vector<double> gpu_ms(bool after_change, bool others) const {
        std::vector<double> times;
        for (const Frame &frame : all)
            if (frame.after_change ? after_change : others) times.push_back(frame.gpu_ms);
        return times;
    }
    std::vector<double> gpu_ms() const { return gpu_ms(true, true); }
};

// Renders `warmup` frames and then `count` that are measured. Some frames are always waiting, as in an engine, so
// the GPU never has nothing to render.
Frames render(const Vulkan &vulkan, const Scene &scene, const Options &options, uint32_t count,
              const CudaLoad *load, Setting *setting) {
    const uint32_t        slots = options.waiting;
    const VkCommandPool   pool  = vulkan.create_command_pool();
    VkQueryPoolCreateInfo for_times{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    for_times.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    for_times.queryCount = 2 * slots;
    VkQueryPool times;
    check(vkCreateQueryPool(vulkan.device, &for_times, nullptr, &times), "create timestamps");

    struct Slot {
        VkCommandBuffer commands;
        VkFence         fence;
        double          submitted = 0;
        Frame           frame{};
    };
    std::vector<Slot> waiting(slots);
    for (Slot &slot : waiting) slot = {vulkan.create_command_buffer(pool), vulkan.create_fence()};

    const auto submit = [&](uint32_t number) {
        const uint32_t index = number % slots;
        Slot          &slot  = waiting[index];
        slot.frame           = {};
        if (setting) {
            slot.frame.after_change = options.change_every && number > 0 && number % options.change_every == 0;
            if (slot.frame.after_change) setting->change();
            slot.frame.quota = setting->quota;
            slot.frame.mode  = setting->mode;
        }

        VkCommandBufferBeginInfo once{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        once.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(slot.commands, &once), "begin a frame");
        vkCmdResetQueryPool(slot.commands, times, 2 * index, 2);
        vkCmdWriteTimestamp(slot.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, times, 2 * index);
        scene.record(slot.commands);
        vkCmdWriteTimestamp(slot.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, 2 * index + 1);
        check(vkEndCommandBuffer(slot.commands), "end a frame");

        check(vkResetFences(vulkan.device, 1, &slot.fence), "reset a fence");
        slot.submitted = now();
        vulkan.submit(slot.commands, slot.fence);
    };
    const auto finish = [&](uint32_t number) {
        const uint32_t index = number % slots;
        Slot          &slot  = waiting[index];
        vulkan.wait(slot.fence);
        slot.frame.wall_ms = (now() - slot.submitted) * 1e3;
        slot.frame.done    = unix_time();
        uint64_t ticks[2];
        check(vkGetQueryPoolResults(vulkan.device, times, 2 * index, 2, sizeof ticks, ticks, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "read timestamps");
        slot.frame.gpu_ms = vulkan.milliseconds(ticks[0], ticks[1]);
        return slot.frame;
    };

    Frames         result;
    double         first_end   = 0;
    unsigned long  first_count = 0;
    const uint32_t total       = options.warmup + count;
    for (uint32_t submitted = 0, finished = 0; finished < total; finished++) {
        while (submitted < total && submitted - finished < slots) submit(submitted++);
        const Frame  frame = finish(finished);
        const double end   = now();
        if (finished < options.warmup) continue;
        const unsigned long kernels = load ? load->finished() : 0;
        if (result.all.empty()) {
            first_end   = end;
            first_count = kernels;
            result.from = unix_time();
        }
        result.all.push_back(frame);
        result.seconds = end - first_end;
        result.kernels = kernels - first_count;
    }
    result.to = unix_time();

    for (const Slot &slot : waiting) vkDestroyFence(vulkan.device, slot.fence, nullptr);
    vkDestroyQueryPool(vulkan.device, times, nullptr);
    vkDestroyCommandPool(vulkan.device, pool, nullptr);
    return result;
}

double kernels_per_second_alone(CudaLoad &load, double seconds) {
    load.start();
    const unsigned long count = load.finished();
    const double        start = now();
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    const double per_second = static_cast<double>(load.finished() - count) / (now() - start);
    load.stop();
    return per_second;
}

} // namespace

int main(int count, char **values) {
    const Options options = read_options(count, values);

    const Vulkan     vulkan; // It has to exist before CUDA starts.
    const Scene      scene(vulkan, options.scene == "vertex" ? Scene::Kind::Vertex : Scene::Kind::Fragment,
                           options.width, options.height, options.rounds);
    const SpinKernel kernel(options.cuda_blocks, options.cuda_rounds);
    CudaLoad         load(kernel, options.cuda_waiting);

    const Frames alone        = render(vulkan, scene, options, options.solo_frames, nullptr, nullptr);
    const double cuda_alone   = options.cuda ? kernels_per_second_alone(load, options.cuda_solo_seconds) : NAN;
    Setting      setting(options);
    if (options.cuda) load.start();
    const Frames together = render(vulkan, scene, options, options.frames, options.cuda ? &load : nullptr, &setting);
    if (options.cuda) load.stop();
    const culkan_status_t status = culkan_status();

    const double cuda_together = options.cuda ? static_cast<double>(together.kernels) / together.seconds : NAN;
    const double graphics      = together.per_second() / alone.per_second();
    const double cuda          = cuda_together / cuda_alone;
    const double call_us       = setting.calls ? setting.seconds / setting.calls * 1e6 : NAN;
    const double changed_ms    = percentile(together.gpu_ms(true, false), 0.5);
    const double unchanged_ms  = percentile(together.gpu_ms(false, true), 0.5);
    std::printf("%s: graphics %.1f%% and CUDA %.1f%% of their speed alone (%.2f of %.2f frames/s, %.1f of %.1f "
                "kernels/s)\n",
                options.tag.c_str(), graphics * 100, cuda * 100, together.per_second(), alone.per_second(),
                cuda_together, cuda_alone);
    if (setting.calls)
        std::printf("  %u changes, %.2f us each. The GPU needs %.3f ms for a frame after a change, and %.3f ms for "
                    "others\n", setting.calls, call_us, changed_ms, unchanged_ms);
    std::printf("  Culkan: %s\n", status_values(status).c_str());
    print_measured(together.from, together.to);

    if (!options.summary_file.empty()) {
        std::FILE *file = append_to(options.summary_file,
                                    std::string("tag,scene,frames,") + kStatusColumns +
                                        ",gfx_solo_fps,gfx_corun_fps,gfx_solo_ms,gfx_corun_ms,gfx_solo_p95,"
                                        "gfx_corun_p95,cuda_solo_kps,cuda_corun_kps,gfx_norm,cuda_norm,stp,antt,"
                                        "change_every,changes,call_us,changed_ms,unchanged_ms");
        std::fprintf(file, "%s,%s,%zu,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.6f,%.6f,%.6f,%.6f,%u,%u,%.3f,"
                           "%.6f,%.6f\n",
                     options.tag.c_str(), options.scene.c_str(), together.all.size(), status_values(status).c_str(),
                     alone.per_second(), together.per_second(), percentile(alone.gpu_ms(), 0.5),
                     percentile(together.gpu_ms(), 0.5), percentile(alone.gpu_ms(), 0.95),
                     percentile(together.gpu_ms(), 0.95), cuda_alone, cuda_together, graphics, cuda, graphics + cuda,
                     (1 / graphics + 1 / cuda) / 2, options.change_every, setting.calls, call_us, changed_ms,
                     unchanged_ms);
        std::fclose(file);
    }
    if (!options.frames_file.empty()) {
        std::FILE *file = append_to(options.frames_file, "tag,scene,frame,gpu_ms,wall_ms,done,after_change,quota,mode");
        for (size_t i = 0; i < together.all.size(); i++) {
            const Frame &frame = together.all[i];
            std::fprintf(file, "%s,%s,%zu,%.6f,%.6f,%.6f,%d,%u,%s\n", options.tag.c_str(), options.scene.c_str(), i,
                         frame.gpu_ms, frame.wall_ms, frame.done, frame.after_change, frame.quota, frame.mode.c_str());
        }
        std::fclose(file);
    }
}
