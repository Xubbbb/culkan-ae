// Renders the frames of the game. This is the renderer of the paper's experiment, unchanged, so that the frames
// cost the same.
//
// It renders into memory and not to a display, because the system that puts windows on the display would
// disturb the measurement.
#pragma once

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>

struct FrameTiming {
    double gpu_ms;                 // from timestamp queries, GPU-side only
    double submit_to_complete_ms;  // host-observed, includes queueing
};

class Renderer {
public:
    struct Config {
        uint32_t    width      = 1920;
        uint32_t    height     = 1080;
        uint32_t    grid_n      = 64;  // background is grid_n^2 quads
        uint32_t    frag_iters  = 64;  // per-fragment ALU cost knob
        uint32_t    tex_size    = 4096;// texture edge; 4 of them, with mips
        uint32_t    tex_samples = 8;   // texture fetches per fragment
        uint32_t    layers      = 4;   // background depth layers (overdraw)
        bool        multipass   = false;// each layer its own pass, barrier between
        std::string shader_dir  = "shaders";
    };

    void init(const Config& cfg);
    FrameTiming render_frame();
    void        shutdown();

    const std::string& device_name() const { return device_name_; }

private:
    void pick_device();
    void create_device();
    void create_targets();
    void create_textures();
    void create_descriptors();
    void create_render_pass();
    void create_pipeline();
    void record_command_buffer();

    uint32_t       find_memory_type(uint32_t bits, VkMemoryPropertyFlags want) const;
    VkShaderModule load_spv(const std::string& path) const;

    Config           cfg_{};
    std::string      device_name_;

    VkInstance       instance_   = VK_NULL_HANDLE;
    VkPhysicalDevice phys_       = VK_NULL_HANDLE;
    VkDevice         dev_        = VK_NULL_HANDLE;
    uint32_t         gfx_family_ = 0;
    VkQueue          gfx_queue_  = VK_NULL_HANDLE;
    float            ts_period_  = 1.0f;  // ns per timestamp tick

    VkImage        color_img_  = VK_NULL_HANDLE;
    VkDeviceMemory color_mem_  = VK_NULL_HANDLE;
    VkImageView    color_view_ = VK_NULL_HANDLE;
    VkImage        depth_img_  = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem_  = VK_NULL_HANDLE;
    VkImageView    depth_view_ = VK_NULL_HANDLE;

    static constexpr uint32_t kTexCount = 4;
    VkImage        tex_img_[kTexCount]  = {};
    VkDeviceMemory tex_mem_[kTexCount]  = {};
    VkImageView    tex_view_[kTexCount] = {};
    uint32_t       tex_mips_            = 1;
    VkSampler      sampler_             = VK_NULL_HANDLE;

    VkDescriptorSetLayout dsl_   = VK_NULL_HANDLE;
    VkDescriptorPool      dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet       dset_  = VK_NULL_HANDLE;

    VkRenderPass     render_pass_      = VK_NULL_HANDLE;  // loadOp CLEAR
    VkRenderPass     render_pass_load_ = VK_NULL_HANDLE;  // loadOp LOAD
    VkFramebuffer    framebuffer_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_      = VK_NULL_HANDLE;
    VkPipeline       pipeline_    = VK_NULL_HANDLE;

    VkCommandPool   pool_  = VK_NULL_HANDLE;
    VkCommandBuffer cmd_   = VK_NULL_HANDLE;
    VkFence         fence_ = VK_NULL_HANDLE;
    VkQueryPool     query_ = VK_NULL_HANDLE;
};
