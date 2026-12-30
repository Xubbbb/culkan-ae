// The graphics and compute work that most programs measure, and what they need besides.
//
// All shaders and the CUDA kernel spend their time in the same loop, a chain of multiplications in which each
// one needs the result of the last. So their costs can be compared, and the number of rounds sets them.
#pragma once

#include <cuda.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace bench {

[[noreturn]] void give_up(const std::string &why); // Ends the program, and says why.

// ---- Time ----

double now(); // in seconds, from a clock that never jumps
void   sleep_until(double time);

// ---- Arguments, such as "--width 1920" ----

class Arguments {
public:
    Arguments(int count, char **values);

    std::string text(const std::string &name, const std::string &otherwise = "");
    double      number(const std::string &name, double otherwise);
    uint32_t    count(const std::string &name, uint32_t otherwise);

    // Ends the program if there is an argument that nobody has asked for.
    void finish() const;

private:
    std::map<std::string, std::string> given_;
};

// ---- Results ----

// Opens a CSV file to add lines. If it is new, it gets the names of the columns first.
std::FILE *append_to(const std::string &file, const std::string &columns);

// ---- Vulkan ----

void check(VkResult result, const char *what); // Ends the program if a call has failed.

// A device with one queue for graphics, and two for async compute, as an engine would have. The programs do not
// use the latter.
//
// CUDA can only share the context of a device that already exists. So create this before SpinKernel.
class Vulkan {
public:
    explicit Vulkan(bool can_count = false); // Is it for a Counter?
    ~Vulkan(); // On a Jetson, NVIDIA's driver crashes if the device still exists when the program ends.

    VkCommandPool   create_command_pool() const;
    VkCommandBuffer create_command_buffer(VkCommandPool pool) const;
    VkFence         create_fence() const;
    void            submit(VkCommandBuffer commands, VkFence fence) const;
    void            wait(VkFence fence) const;
    VkImageView     create_target(uint32_t width, uint32_t height, bool is_depth) const;
    VkShaderModule  load_shader(const std::string &file) const;

    double milliseconds(uint64_t from, uint64_t to) const; // between two timestamps of the GPU

    uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags wanted) const;

    VkDevice device = VK_NULL_HANDLE;

private:

    VkInstance       instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice gpu_      = VK_NULL_HANDLE;
    VkQueue          queue_    = VK_NULL_HANDLE;
    uint32_t         family_   = 0;
    double           ns_per_tick_ = 0;
    uint64_t         tick_mask_   = 0;
};

// Counts how many vertices or pixels each SM works on. The shaders of a scene do that themselves.
class Counter {
public:
    static constexpr uint32_t kSms = 256; // more than any GPU has

    explicit Counter(const Vulkan &vulkan);

    uint32_t             *on_sm  = nullptr; // One number for each SM. The CPU can read and write them, too.
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet       set    = VK_NULL_HANDLE;
};

// Something to render. Neither scene has vertex buffers: the shaders compute all positions.
class Scene {
public:
    enum class Kind {
        // Most time goes into pixels. A large rectangle in front hides 64% of a background, so the GPU can
        // skip those pixels.
        Fragment,
        // Most time goes into vertices, of 5.76 million triangles that are at most one pixel large.
        Vertex,
    };

    // With several targets, the scene is rendered once into each of them, such as one for each eye.
    Scene(const Vulkan &vulkan, Kind kind, uint32_t width, uint32_t height, uint32_t rounds, int targets = 1,
          const Counter *counter = nullptr);

    void record(VkCommandBuffer commands) const;

private:
    void create_pipeline(const Vulkan &vulkan);

    const Kind                 kind_;
    const VkExtent2D           size_;
    const uint32_t             rounds_; // of the loop, for each vertex or pixel
    const Counter *const       counter_;
    VkRenderPass               pass_     = VK_NULL_HANDLE;
    VkPipelineLayout           layout_   = VK_NULL_HANDLE;
    VkPipeline                 pipeline_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> targets_;
};

// ---- CUDA ----

void check(CUresult result, const char *what); // Ends the program if a call has failed.

// A kernel that runs the loop in every thread. It has a CUDA context and a stream of its own.
class SpinKernel {
public:
    static constexpr unsigned kThreadsPerBlock = 64;

    SpinKernel(uint32_t blocks, uint32_t rounds);

    void    use_in_this_thread() const;
    void    launch() const;
    CUevent create_event() const;
    void    record(CUevent event) const; // The event is over when all kernels before it have finished.
    void    wait(CUevent event) const;
    void    wait_for_all() const;

private:
    void launch_blocks(uint32_t blocks) const;

    CUcontext        context_  = nullptr;
    CUstream         stream_   = nullptr;
    CUfunction       function_ = nullptr;
    mutable CUdeviceptr output_ = 0;
    const uint32_t   blocks_;
    mutable uint32_t rounds_;
};

} // namespace bench
