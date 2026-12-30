// Where on the GPU does graphics work run while CUDA has a quota? (section 7.2 of the paper)
//
// The shaders count how many pixels or vertices each SM works on, and a kernel writes down on which SMs CUDA runs. So one
// can see how much of the graphics work happens on CUDA's TPCs. With strict isolation, that is nothing.
//
// Start this with CULKAN_CAP=always. Otherwise, CUDA also uses the other TPCs between two frames.
#include "culkan_client.h"
#include "deadlines.h"

#include <atomic>
#include <cstdio>
#include <set>
#include <thread>

using namespace bench;

namespace {

// Each block writes down its SM. It takes a while, so that the blocks spread over all SMs that they can use.
constexpr const char *kFindSms = R"(
.version 7.0
.target sm_52
.address_size 64
.visible .entry find_sms(.param .u64 output)
{
    .reg .u64 %rd<5>;
    .reg .u32 %r<5>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [output];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %ctaid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    mov.u32 %r2, %smid;
    st.global.u32 [%rd4], %r2;
    mov.u32 %r3, 0;
LOOP:
    add.u32 %r3, %r3, 1;
    mov.u32 %r4, %clock;
    st.global.u32 [%rd4], %r2;
    setp.lt.u32 %p1, %r3, 2000;
    @%p1 bra LOOP;
    ret;
}
)";

class SmsOfCuda {
public:
    SmsOfCuda() {
        CUmodule module;
        check(cuModuleLoadData(&module, kFindSms), "load the kernel");
        check(cuModuleGetFunction(&function_, module, "find_sms"), "find the kernel");
        check(cuMemAlloc(&output_, kBlocks * sizeof(uint32_t)), "allocate memory");
    }

    void look() {
        void *parameters[] = {&output_};
        check(cuLaunchKernel(function_, kBlocks, 1, 1, 1, 1, 1, 0, nullptr, parameters, nullptr), "launch a kernel");
        std::vector<uint32_t> sms(kBlocks);
        check(cuMemcpyDtoH(sms.data(), output_, kBlocks * sizeof(uint32_t)), "read the results");
        found.insert(sms.begin(), sms.end());
    }

    std::set<uint32_t> found;

private:
    static constexpr uint32_t kBlocks = 1024;

    CUfunction  function_ = nullptr;
    CUdeviceptr output_   = 0;
};

} // namespace

int main(int count, char **values) {
    Arguments         given(count, values);
    const std::string tag     = given.text("--tag");
    const bool        pixels  = given.text("--scene", "fragment") == "fragment";
    const uint32_t    rounds  = given.count("--rounds", pixels ? 160000 : 20000); // of the loop in the shader
    const double      warmup  = given.number("--warmup-seconds", 3); // The isolation has to start meanwhile.
    const double      seconds = given.number("--seconds", 3);
    const std::string summary = given.text("--summary");
    given.finish();

    const Vulkan     vulkan(/*can_count=*/true); // It has to exist before CUDA starts.
    const Counter    counter(vulkan);
    const Scene      scene(vulkan, pixels ? Scene::Kind::Fragment : Scene::Kind::Vertex, 1920, 1080, rounds, 1, &counter);
    const Renderer   renderer(vulkan, scene);
    const SpinKernel kernel(4096, 60000);
    SmsOfCuda        cuda;

    std::atomic<bool> running = true, measured = false;
    std::thread       compute([&] {
        kernel.use_in_this_thread();
        while (running) {
            for (int i = 0; i < 4; i++) kernel.launch();
            kernel.wait_for_all();
            if (measured) cuda.look();
        }
    });
    Task frames{0, 0};
    renderer.run(frames, now(), warmup, false);
    std::fill_n(counter.on_sm, Counter::kSms, 0);
    const double from = unix_time();
    measured          = true;
    renderer.run(frames, now(), seconds, true);
    measured        = false;
    const double to = unix_time();
    const std::vector<uint32_t> on_sm(counter.on_sm, counter.on_sm + Counter::kSms);
    running = false;
    compute.join();
    const culkan_status_t status = culkan_status();

    double all = 0, on_sms_of_cuda = 0;
    for (uint32_t sm = 0; sm < Counter::kSms; sm++) {
        all += on_sm[sm];
        if (cuda.found.contains(sm)) on_sms_of_cuda += on_sm[sm];
    }
    const double share = 100 * on_sms_of_cuda / all;
    std::printf("%s: CUDA ran on %zu SMs. %.2f%% of the %s ran on them, too\n", tag.c_str(), cuda.found.size(), share,
                pixels ? "pixels" : "vertices");
    std::printf("  Culkan: %s\n", status_values(status).c_str());
    print_measured(from, to);
    if (!summary.empty()) {
        std::FILE *file = append_to(summary, std::string("tag,") + kStatusColumns + ",sms_of_cuda,graphics_on_them_pct");
        std::fprintf(file, "%s,%s,%zu,%.4f\n", tag.c_str(), status_values(status).c_str(), cuda.found.size(), share);
        std::fclose(file);
    }
}
