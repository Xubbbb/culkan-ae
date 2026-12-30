// The VR benchmark (section 7.6 of the paper): do two tasks with deadlines meet them next to each other?
//
// One process does what a headset does. It renders a frame for both eyes 90 times a second, and it runs a chain
// of CUDA kernels 60 times a second, as the tracking of hands and eyes would. Each has to be done within a certain
// time after its start is due, or it is late.
//
// Both tasks start on a fixed beat. If one is late, the next start stays where it was, and the time that is lost
// counts for the next one as well. The renderer never has two frames waiting: a headset cannot show a frame
// that has missed its display refresh anyway.
//
// The program measures each task alone at first, to show that it can meet its deadline, and then both at once.
#include "culkan_client.h"
#include "deadlines.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>

using namespace bench;

namespace {

// Runs the chain of kernels on the beat, in a thread of its own.
class Perception {
public:
    Perception(const SpinKernel &kernel, uint32_t chain)
        : kernel_(kernel), chain_(chain), done_(kernel.create_event()) {}

    void start(Task &task, double start) {
        running_ = true;
        thread_  = std::thread([this, &task, start] {
            kernel_.use_in_this_thread();
            for (uint32_t i = 0; running_; i++) {
                const double due = start + i * task.period;
                if (due > now()) sleep_until(due);
                if (!running_) return;
                for (uint32_t k = 0; k < chain_; k++) kernel_.launch();
                kernel_.record(done_);
                kernel_.wait(done_);
                const double ms = (now() - due) * 1e3;
                if (measured) task.ms.push_back(ms);
            }
        });
    }
    void stop() {
        running_ = false;
        thread_.join();
    }

    std::atomic<bool> measured = false;

private:
    const SpinKernel &kernel_;
    const uint32_t    chain_;
    const CUevent     done_;
    std::atomic<bool> running_ = false;
    std::thread       thread_;
};

} // namespace

int main(int count, char **values) {
    Arguments         given(count, values);
    const std::string tag             = given.text("--tag");
    const uint32_t    eye_width       = given.count("--eye-width", 1440);
    const uint32_t    eye_height      = given.count("--eye-height", 1600);
    const uint32_t    rounds          = given.count("--rounds", 16000); // of the loop in the shader
    const double      frame_rate      = given.number("--frame-rate", 90);
    const double      frame_budget    = given.number("--frame-budget-ms", 9);
    const double      perception_rate = given.number("--perception-rate", 60);
    const double      perception_budget = given.number("--perception-budget-ms", 16.67);
    const uint32_t    chain           = given.count("--chain", 8); // kernels
    const uint32_t    blocks          = given.count("--blocks", 8192);
    const uint32_t    cuda_rounds     = given.count("--cuda-rounds", 11000);
    const double      warmup          = given.number("--warmup-seconds", 1.5);
    const double      solo            = given.number("--solo-seconds", 0.8);
    const double      together        = given.number("--seconds", 12);
    const std::string summary         = given.text("--summary");
    const std::string times           = given.text("--times");
    const double      chosen_shift    = given.number("--shift-ms", -1); // See below. By default, it is not chosen.
    given.finish();

    const Vulkan     vulkan; // It has to exist before CUDA starts.
    const Scene      scene(vulkan, Scene::Kind::Fragment, eye_width, eye_height, rounds, /*targets=*/2);
    const Renderer   renderer(vulkan, scene);
    const SpinKernel kernel(blocks, cuda_rounds);
    Perception       perception(kernel, chain);

    Task render{1 / frame_rate, frame_budget}, track{1 / perception_rate, perception_budget};
    Task render_alone = render, track_alone = track;

    renderer.run(render_alone, now(), warmup, false);
    renderer.run(render_alone, now(), solo, true);
    double start = now();
    perception.start(track_alone, start);
    sleep_until(start + warmup);
    perception.measured = true;
    sleep_until(start + warmup + solo);
    perception.measured = false;
    perception.stop();

    const double perception_start = now();
    perception.start(track, perception_start);
    renderer.run(render, perception_start, warmup, false);

    // From here on, both are measured for the same time. The frames get a new beat, so it is shifted against that of
    // the perception. Both beats are multiples of 5.6 ms: a frame is due after two of them, and a perception job
    // after three. So the shift is a time between 0 and 5.6 ms that stays the same in the whole run, and it decides
    // which work meets on the GPU. If it is not chosen, it depends on how long the last frame took.
    const double unit = 1 / (2 * frame_rate);
    start             = now();
    if (chosen_shift >= 0) {
        const double next = std::ceil((start - perception_start) / unit) + 1;
        start             = perception_start + next * unit + chosen_shift / 1000;
    }
    const double shift  = std::fmod(start - perception_start, unit) * 1000;
    const double from   = unix_time();
    perception.measured = true;
    renderer.run(render, start, together, true);
    perception.measured = false;
    const double to     = unix_time();
    perception.stop();
    const culkan_status_t status = culkan_status();

    std::printf("%s\n", tag.c_str());
    render_alone.print("Rendering alone:");
    track_alone.print("Perception alone:");
    render.print("Rendering:");
    track.print("Perception:");
    std::printf("  The beats are shifted by %.2f ms.\n", shift);
    std::printf("  Culkan: %s\n", status_values(status).c_str());
    print_measured(from, to);

    if (!summary.empty()) {
        std::FILE *file = append_to(summary, std::string("tag,cuda_rounds,") + kStatusColumns +
                                                 ",gfx_budget_ms,comp_budget_ms,gfx_solo_p50,gfx_solo_p99,"
                                                 "comp_solo_p50,comp_solo_p99,gfx_n,gfx_p50,gfx_p90,gfx_p99,gfx_max,"
                                                 "gfx_miss_rate,comp_n,comp_p50,comp_p90,comp_p99,comp_max,"
                                                 "comp_miss_rate,shift_ms");
        std::fprintf(file, "%s,%u,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f", tag.c_str(), cuda_rounds,
                     status_values(status).c_str(), frame_budget, perception_budget, render_alone.percentile(0.5),
                     render_alone.percentile(0.99), track_alone.percentile(0.5), track_alone.percentile(0.99));
        for (const Task *task : {&render, &track}) task->append_to(file);
        std::fprintf(file, ",%.4f\n", shift);
        std::fclose(file);
    }
    if (!times.empty()) {
        std::FILE *file = append_to(times, "tag,task,job,latency_ms,budget_ms,late");
        for (const auto &[name, task] : {std::pair{"render", &render}, std::pair{"perception", &track}})
            for (size_t i = 0; i < task->ms.size(); i++)
                std::fprintf(file, "%s,%s,%zu,%.4f,%.4f,%d\n", tag.c_str(), name, i, task->ms[i], task->budget_ms,
                             task->ms[i] > task->budget_ms);
        std::fclose(file);
    }
}
