// The gaming benchmark (section 7.5 of the paper): does a game render its frames in time while a language model
// answers for its characters?
//
// One process renders 60 frames a second in 4K, and lets a language model read texts as fast as it can. The
// frames have to be done within 16.7 ms. The renderer passes over the scene several times and waits in between, as
// engines do.
//
// If a frame takes too long, the next one starts late. The paper's runs on the RTX 4090 rendered it nevertheless. With
// `--drop-late 1`, as on the A800, it is left out.
#include "../culkan_client.h"
#include "../gpu_work.h"
#include "characters.h"
#include "renderer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <thread>
#include <vector>

using Clock        = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

int main(int count, char **values) {
    bench::Arguments  given(count, values);
    const std::string tag         = given.text("--tag");
    const std::string model       = given.text("--model"); // Without one, there are only frames.
    const int         characters  = static_cast<int>(given.count("--characters", 4));
    const int         tokens      = static_cast<int>(given.count("--tokens", 2048)); // in each text
    const int         at_once     = static_cast<int>(given.count("--tokens-at-once", 0)); // 0 means the whole text
    const bool        render      = given.count("--render", 1);                           // Or only read?
    const bool        drop_late   = given.count("--drop-late", 0);
    const uint32_t    frames      = given.count("--frames", 360);
    const uint32_t    warmup      = given.count("--warmup", 90);
    const double      frame_rate  = given.number("--frame-rate", 60);
    const std::string summary     = given.text("--summary");
    const std::string frames_file = given.text("--frames-file");

    // These two set how much a frame costs.
    Renderer::Config scene;
    scene.tex_samples = given.count("--texture-samples", 84);
    scene.frag_iters  = given.count("--lighting-rounds", 4 * scene.tex_samples);
    scene.width       = 3840;
    scene.height      = 2160;
    scene.grid_n      = 128;
    scene.layers      = 8;
    scene.multipass   = true;
    scene.shader_dir  = given.text("--shaders", ".");
    given.finish();

    Renderer renderer; // It has to exist before CUDA starts.
    renderer.init(scene);
    std::optional<Characters> dialogue;
    if (!model.empty()) dialogue.emplace(model, characters, tokens, at_once);

    for (uint32_t i = 0; render && i < warmup; i++) renderer.render_frame();

    struct Frame {
        uint32_t number;
        double   gpu_ms;     // How long did the GPU work on it?
        double   latency_ms; // from the moment at which it was due
    };
    constexpr Milliseconds kLate(1); // Waking up can take a moment, too.
    const auto             tokens_read = [&] { return dialogue ? dialogue->tokens_read() : 0; };

    const double       from        = bench::unix_time();
    const size_t       read_before = tokens_read();
    const auto         start       = Clock::now();
    std::vector<Frame> measured;
    for (uint32_t i = 0; i < frames; i++) {
        const auto due = start + std::chrono::duration_cast<Clock::duration>(Milliseconds(i * 1000 / frame_rate));
        if (drop_late && Clock::now() - due > kLate) continue;
        std::this_thread::sleep_until(due);
        if (!render) continue;
        const double gpu_ms = renderer.render_frame().gpu_ms;
        measured.push_back({i, gpu_ms, Milliseconds(Clock::now() - due).count()});
    }
    const auto            end      = Clock::now();
    const size_t          read_now = tokens_read() - read_before;
    const double          to       = bench::unix_time();
    const culkan_status_t status   = bench::culkan_status();
    const size_t          dropped  = render ? frames - measured.size() : 0;

    // The paper counts what was read in this time. That is not exact if the model gets a whole text at once, because
    // it can take longer than half a second. The time for one text shows small differences, too.
    const double seconds          = Milliseconds(end - start).count() / 1000;
    const double tokens_per_s     = static_cast<double>(read_now) / seconds;
    const double seconds_per_text = dialogue ? dialogue->seconds_per_text(start, end) : 0;
    const double reading_speed    = seconds_per_text > 0 ? tokens / seconds_per_text : 0;
    dialogue.reset();
    renderer.shutdown();

    double   total = 0;
    unsigned late  = 0;
    for (const Frame &frame : measured) {
        total += frame.gpu_ms;
        late += frame.gpu_ms > 1000 / frame_rate;
    }
    const double rendered = std::max<double>(static_cast<double>(measured.size()), 1);
    std::printf("%s: %zu frames, %.2f%% of them in time, %.2f ms on average, and %zu left out. %.0f tokens/s, "
                "%.0f while reading\n", tag.c_str(), measured.size(), 100 - 100 * late / rendered, total / rendered,
                dropped, tokens_per_s, reading_speed);
    std::printf("  Culkan: %s\n", bench::status_values(status).c_str());
    bench::print_measured(from, to);

    const auto open = [](const std::string &path, const std::string &columns) {
        const bool is_new = !std::filesystem::exists(path);
        std::FILE *file   = std::fopen(path.c_str(), "a");
        if (!file) {
            std::perror(path.c_str());
            std::exit(1);
        }
        if (is_new) std::fprintf(file, "%s\n", columns.c_str());
        return file;
    };
    if (!summary.empty()) {
        std::FILE *file = open(summary, std::string("tag,frames,left_out,seconds,tokens_per_s,") +
                                            "tokens_per_s_while_reading," + bench::kStatusColumns);
        std::fprintf(file, "%s,%u,%zu,%.4f,%.2f,%.2f,%s\n", tag.c_str(), frames, dropped, seconds, tokens_per_s,
                     reading_speed, bench::status_values(status).c_str());
        std::fclose(file);
    }
    if (!frames_file.empty()) {
        std::FILE *file = open(frames_file, "tag,frame,gpu_ms,latency_ms");
        for (const Frame &frame : measured)
            std::fprintf(file, "%s,%u,%.4f,%.4f\n", tag.c_str(), frame.number, frame.gpu_ms, frame.latency_ms);
        std::fclose(file);
    }
}
