// The driving benchmark (section 7.4 of the paper): does the perception of a car meet its deadline next to a renderer?
//
// One process renders 60 frames a second, as for the displays of a car. Meanwhile, a neural network looks at one image
// after another without a pause, and says for each pixel what it shows: a road, a car, a person and so on. The time for
// an image is from its copy to the GPU until the result is back.
//
// Each result is compared with the first one, so that a mistake does not go unnoticed. This does not count, but the GPU
// has nothing to do for the network meanwhile.
//
// The program measures each task alone at first, and then both at once. It is for a Jetson: see time_slices.h.
#include "../culkan_client.h"
#include "../deadlines.h"
#include "time_slices.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>

using namespace bench;

namespace {

void check(cudaError_t error, const char *what) {
    if (error != cudaSuccess) give_up(std::string("CUDA cannot ") + what + ": " + cudaGetErrorString(error));
}

// A network that TensorRT has prepared for this GPU.
class Network {
public:
    explicit Network(const std::string &file) {
        std::ifstream           input(file, std::ios::binary);
        const std::vector<char> prepared{std::istreambuf_iterator<char>(input), {}};
        nvinfer1::ICudaEngine  *engine = nullptr;
        if (!prepared.empty())
            engine = nvinfer1::createInferRuntime(logger_)->deserializeCudaEngine(prepared.data(), prepared.size());
        if (!engine) give_up("TensorRT cannot use " + file + ". It has to be prepared on this computer");
        work_ = engine->createExecutionContext();
        check(cudaStreamCreate(&stream_), "create a stream");

        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            const char          *name  = engine->getIOTensorName(i);
            const nvinfer1::Dims shape = engine->getTensorShape(name);
            Tensor               tensor{nullptr, nullptr, sizeof(float)};
            for (int k = 0; k < shape.nbDims; k++) tensor.bytes *= static_cast<size_t>(shape.d[k]);
            check(cudaMalloc(&tensor.on_gpu, tensor.bytes), "allocate memory");
            check(cudaMallocHost(&tensor.on_cpu, tensor.bytes), "allocate memory");
            if (!work_->setTensorAddress(name, tensor.on_gpu)) give_up("TensorRT does not take an address");
            (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? inputs_ : outputs_).push_back(tensor);
        }

        // Any image will do: the network needs the same time for each.
        for (const Tensor &image : inputs_)
            for (size_t i = 0; i < image.bytes / sizeof(float); i++)
                static_cast<float *>(image.on_cpu)[i] = static_cast<float>((i * 1103515245 + 12345) & 0xffff) / 65536;
        look();
        for (const Tensor &result : outputs_)
            first_.emplace_back(static_cast<char *>(result.on_cpu), static_cast<char *>(result.on_cpu) + result.bytes);
    }

    void look() const {
        for (const Tensor &image : inputs_)
            check(cudaMemcpyAsync(image.on_gpu, image.on_cpu, image.bytes, cudaMemcpyHostToDevice, stream_), "copy");
        if (!work_->enqueueV3(stream_)) give_up("TensorRT cannot run the network");
        for (const Tensor &result : outputs_)
            check(cudaMemcpyAsync(result.on_cpu, result.on_gpu, result.bytes, cudaMemcpyDeviceToHost, stream_), "copy");
        check(cudaStreamSynchronize(stream_), "wait for the network");
    }
    bool is_right() const {
        for (size_t i = 0; i < outputs_.size(); i++)
            if (std::memcmp(outputs_[i].on_cpu, first_[i].data(), outputs_[i].bytes) != 0) return false;
        return true;
    }

private:
    struct Logger : nvinfer1::ILogger {
        void log(Severity severity, const char *text) noexcept override {
            if (severity <= Severity::kWARNING) std::fprintf(stderr, "TensorRT: %s\n", text);
        }
    };
    struct Tensor {
        void  *on_gpu, *on_cpu;
        size_t bytes;
    };

    Logger                         logger_;
    nvinfer1::IExecutionContext   *work_   = nullptr;
    cudaStream_t                   stream_ = nullptr;
    std::vector<Tensor>            inputs_, outputs_;
    std::vector<std::vector<char>> first_; // results
};

// Looks at images in a thread of its own.
class Perception {
public:
    explicit Perception(const Network &network) : network_(network) {}

    void start(Task &task) {
        running_ = true;
        thread_  = std::thread([this, &task] {
            while (running_) {
                const bool   counts = measured;
                const double start  = now();
                network_.look();
                if (counts) task.ms.push_back((now() - start) * 1e3);
                if (!network_.is_right()) mistakes_++;
            }
        });
    }
    void stop() {
        running_ = false;
        thread_.join();
    }

    std::atomic<bool> measured = false;
    unsigned          mistakes() const { return mistakes_; }

private:
    const Network        &network_;
    std::atomic<bool>     running_  = false;
    std::atomic<unsigned> mistakes_ = 0;
    std::thread           thread_;
};

} // namespace

int main(int count, char **values) {
    Arguments         given(count, values);
    const std::string tag          = given.text("--tag");
    const std::string file         = given.text("--network");
    const uint32_t    size         = given.count("--size", 1024);
    const uint32_t    rounds       = given.count("--rounds", 5000);    // of the loop in the shader
    const double      frame_rate   = given.number("--frame-rate", 60); // With 0, as many as possible
    const double      frame_budget = given.number("--frame-budget-ms", 16.67);
    const double      deadline     = given.number("--deadline-ms", 33.33);
    const double      warmup       = given.number("--warmup-seconds", 3);
    const double      solo         = given.number("--solo-seconds", 1);
    const double      together     = given.number("--seconds", 20);
    const std::string summary      = given.text("--summary");
    const std::string times        = given.text("--times");
    const std::string mode         = given.text("--mode"); // of Culkan: "inter-sm" or "intra-sm"
    const Turns       of_graphics{given.text("--graphics-priority"), given.count("--graphics-time-slice-us", 0)};
    const Turns       of_cuda{given.text("--cuda-priority"), given.count("--cuda-time-slice-us", 0)};
    given.finish();

    const Vulkan        vulkan; // It has to exist before CUDA starts.
    const Scene         scene(vulkan, Scene::Kind::Fragment, size, size, rounds);
    const Renderer      renderer(vulkan, scene);
    const std::set<int> graphics_groups = time_slice_groups();
    const Network       network(file);
    std::set<int>       cuda_groups = time_slice_groups();
    for (const int group : graphics_groups) cuda_groups.erase(group);
    of_graphics.apply_to(graphics_groups);
    of_cuda.apply_to(cuda_groups);
    if (!mode.empty()) {
        const auto set_mode = CULKAN_FUNCTION(culkan_set_mode);
        if (!set_mode) give_up("--mode only works with Culkan");
        set_mode(mode == "intra-sm" ? CULKAN_INTRA_SM : CULKAN_INTER_SM);
    }

    Task       render{frame_rate > 0 ? 1 / frame_rate : 0, frame_budget}, see{0, deadline};
    Task       render_alone = render, see_alone = see;
    Perception perception(network);
    renderer.run(render_alone, now(), solo / 2, false);
    renderer.run(render_alone, now(), solo, true);
    perception.start(see_alone);
    sleep_until(now() + solo / 2);
    perception.measured = true;
    sleep_until(now() + solo);
    perception.measured = false;
    perception.stop();

    perception.start(see);
    renderer.run(render, now(), warmup, false);
    const double from = unix_time(), start = now();
    perception.measured = true;
    renderer.run(render, start, together, true);
    perception.measured            = false;
    const double          to       = unix_time();
    const double          rendered = static_cast<double>(render.ms.size()) / (now() - start);
    const culkan_status_t status   = culkan_status();
    perception.stop();

    std::printf("%s: %.2f frames/s\n", tag.c_str(), rendered);
    render_alone.print("Rendering alone:");
    see_alone.print("Perception alone:");
    render.print("Rendering:");
    see.print("Perception:");
    std::printf("  %u results were wrong\n", perception.mistakes());
    std::printf("  Culkan: %s\n", status_values(status).c_str());
    print_measured(from, to);

    if (!summary.empty()) {
        std::FILE *output = append_to(summary, std::string("tag,rounds,") + kStatusColumns +
                                                   ",mistakes,frames_per_s,gfx_solo_p50,gfx_solo_p99,comp_solo_p50,"
                                                   "comp_solo_p99,gfx_n,gfx_p50,gfx_p90,gfx_p99,gfx_max,gfx_miss_rate,"
                                                   "comp_n,comp_p50,comp_p90,comp_p99,comp_max,comp_miss_rate");
        std::fprintf(output, "%s,%u,%s,%u,%.4f,%.4f,%.4f,%.4f,%.4f", tag.c_str(), rounds, status_values(status).c_str(),
                     perception.mistakes(), rendered, render_alone.percentile(0.5), render_alone.percentile(0.99),
                     see_alone.percentile(0.5), see_alone.percentile(0.99));
        for (const Task *task : {&render, &see}) task->append_to(output);
        std::fprintf(output, "\n");
        std::fclose(output);
    }
    if (!times.empty()) {
        std::FILE *output = append_to(times, "tag,task,number,latency_ms");
        for (const auto &[name, task] : {std::pair{"render", &render}, std::pair{"perception", &see}})
            for (size_t i = 0; i < task->ms.size(); i++)
                std::fprintf(output, "%s,%s,%zu,%.4f\n", tag.c_str(), name, i, task->ms[i]);
        std::fclose(output);
    }
    return perception.mistakes() ? 1 : 0;
}
