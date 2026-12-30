#include "gpu_work.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>

// The shaders are built with the same numbers.
#if !defined(RASTER_GRID_N) || !defined(VERTEX_GRID_N)
#error "CMakeLists.txt has to define the sizes of the scenes"
#endif

namespace bench {
namespace {

constexpr uint32_t kFrontVertices      = 6;
constexpr uint32_t kBackgroundVertices = RASTER_GRID_N * RASTER_GRID_N * 6u;
constexpr uint32_t kTriangleVertices   = VERTEX_GRID_N * VERTEX_GRID_N * 3u;

constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

} // namespace

void give_up(const std::string &why) {
    std::fprintf(stderr, "%s\n", why.c_str());
    std::exit(1);
}

// ---- Time ----

double now() {
    timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_nsec) * 1e-9;
}

void sleep_until(double time) {
    timespec until;
    until.tv_sec  = static_cast<time_t>(time);
    until.tv_nsec = static_cast<long>((time - static_cast<double>(until.tv_sec)) * 1e9);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr) == EINTR) {}
}

// ---- Arguments ----

Arguments::Arguments(int count, char **values) {
    for (int i = 1; i < count; i += 2) {
        const std::string name = values[i];
        if (!name.starts_with("--") || i + 1 == count) give_up("expected \"--name value\", not \"" + name + "\"");
        given_[name] = values[i + 1];
    }
}

std::string Arguments::text(const std::string &name, const std::string &otherwise) {
    const auto found = given_.extract(name);
    return found ? found.mapped() : otherwise;
}

double Arguments::number(const std::string &name, double otherwise) {
    const std::string value = text(name);
    if (value.empty()) return otherwise;
    char        *end    = nullptr;
    const double number = std::strtod(value.c_str(), &end);
    if (*end || !(number >= 0)) give_up(name + " has to be a number, not \"" + value + "\"");
    return number;
}

uint32_t Arguments::count(const std::string &name, uint32_t otherwise) {
    return static_cast<uint32_t>(number(name, otherwise));
}

void Arguments::finish() const {
    if (!given_.empty()) give_up("unknown argument " + given_.begin()->first);
}

// ---- Results ----

std::FILE *append_to(const std::string &file, const std::string &columns) {
    const bool is_new = !std::filesystem::exists(file);
    std::FILE *output = std::fopen(file.c_str(), "a");
    if (!output) give_up("cannot write to " + file);
    if (is_new) std::fprintf(output, "%s\n", columns.c_str());
    return output;
}

// ---- Vulkan ----

void check(VkResult result, const char *what) {
    if (result != VK_SUCCESS) give_up(std::string("Vulkan cannot ") + what + " (" + std::to_string(result) + ")");
}

Vulkan::Vulkan(bool can_count) {
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo for_instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    for_instance.pApplicationInfo = &application;
    check(vkCreateInstance(&for_instance, nullptr, &instance_), "create an instance");

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> gpus(count);
    check(vkEnumeratePhysicalDevices(instance_, &count, gpus.data()), "list the GPUs");
    VkPhysicalDeviceProperties properties{};
    for (const VkPhysicalDevice candidate : gpus) {
        vkGetPhysicalDeviceProperties(candidate, &properties);
        gpu_ = candidate;
        if (properties.vendorID == 0x10de) break;
    }
    if (!gpu_ || properties.vendorID != 0x10de) give_up("there is no NVIDIA GPU");

    vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &count, families.data());
    const auto find_family = [&](VkQueueFlags wanted, VkQueueFlags unwanted) {
        return static_cast<uint32_t>(std::ranges::find_if(families, [&](const VkQueueFamilyProperties &family) {
            return (family.queueFlags & wanted) && !(family.queueFlags & unwanted);
        }) - families.begin());
    };
    family_                      = find_family(VK_QUEUE_GRAPHICS_BIT, 0);
    const uint32_t async_compute = find_family(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT);
    if (family_ == count) give_up("the GPU has no queue for graphics");

    ns_per_tick_        = properties.limits.timestampPeriod;
    const uint32_t bits = families[family_].timestampValidBits;
    if (bits == 0) give_up("the graphics queue has no timestamps");
    tick_mask_ = bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << bits) - 1;

    const float             priorities[] = {1, 1};
    VkDeviceQueueCreateInfo queues[2]    = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO},
                                            {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
    queues[0].queueFamilyIndex           = family_;
    queues[0].queueCount                 = 1;
    queues[0].pQueuePriorities           = priorities;
    queues[1].queueFamilyIndex           = async_compute;
    queues[1].queueCount                 = async_compute < count ? std::min(families[async_compute].queueCount, 2u) : 0;
    queues[1].pQueuePriorities           = priorities;
    VkDeviceCreateInfo for_device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    for_device.queueCreateInfoCount = async_compute < count ? 2 : 1;
    for_device.pQueueCreateInfos    = queues;

    VkPhysicalDeviceShaderSMBuiltinsFeaturesNV tell_sm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV};
    tell_sm.shaderSMBuiltins = VK_TRUE;
    VkPhysicalDeviceFeatures write{}; // from shaders to a buffer
    write.vertexPipelineStoresAndAtomics = write.fragmentStoresAndAtomics = VK_TRUE;
    const char *extension = VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME;
    if (can_count) {
        for_device.pNext                   = &tell_sm;
        for_device.pEnabledFeatures        = &write;
        for_device.enabledExtensionCount   = 1;
        for_device.ppEnabledExtensionNames = &extension;
    }
    check(vkCreateDevice(gpu_, &for_device, nullptr, &device), "create a device");
    vkGetDeviceQueue(device, family_, 0, &queue_);
}

Vulkan::~Vulkan() {
    vkDeviceWaitIdle(device);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance_, nullptr);
}

VkCommandPool Vulkan::create_command_pool() const {
    VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    info.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    info.queueFamilyIndex = family_;
    VkCommandPool pool;
    check(vkCreateCommandPool(device, &info, nullptr, &pool), "create a command pool");
    return pool;
}

VkCommandBuffer Vulkan::create_command_buffer(VkCommandPool pool) const {
    VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    info.commandPool        = pool;
    info.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    VkCommandBuffer commands;
    check(vkAllocateCommandBuffers(device, &info, &commands), "create a command buffer");
    return commands;
}

VkFence Vulkan::create_fence() const {
    const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence                 fence;
    check(vkCreateFence(device, &info, nullptr, &fence), "create a fence");
    return fence;
}

void Vulkan::submit(VkCommandBuffer commands, VkFence fence) const {
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers    = &commands;
    check(vkQueueSubmit(queue_, 1, &info, fence), "submit commands");
}

void Vulkan::wait(VkFence fence) const {
    check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "wait for a frame");
}

uint32_t Vulkan::memory_type(uint32_t allowed, VkMemoryPropertyFlags wanted) const {
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(gpu_, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
        if ((allowed >> i & 1) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
    give_up("the GPU has no suitable memory");
}

VkImageView Vulkan::create_target(uint32_t width, uint32_t height, bool is_depth) const {
    VkImageCreateInfo for_image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    for_image.imageType   = VK_IMAGE_TYPE_2D;
    for_image.format      = is_depth ? kDepthFormat : kColorFormat;
    for_image.extent      = {width, height, 1};
    for_image.mipLevels   = 1;
    for_image.arrayLayers = 1;
    for_image.samples     = VK_SAMPLE_COUNT_1_BIT;
    for_image.tiling      = VK_IMAGE_TILING_OPTIMAL;
    for_image.usage = is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImage image;
    check(vkCreateImage(device, &for_image, nullptr, &image), "create an image");

    VkMemoryRequirements needs;
    vkGetImageMemoryRequirements(device, image, &needs);
    VkMemoryAllocateInfo for_memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    for_memory.allocationSize  = needs.size;
    for_memory.memoryTypeIndex = memory_type(needs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &for_memory, nullptr, &memory), "allocate memory for an image");
    check(vkBindImageMemory(device, image, memory, 0), "give an image its memory");

    VkImageViewCreateInfo for_view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    for_view.image            = image;
    for_view.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    for_view.format           = for_image.format;
    for_view.subresourceRange = {
        static_cast<VkImageAspectFlags>(is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    VkImageView view;
    check(vkCreateImageView(device, &for_view, nullptr, &view), "create a view of an image");
    return view;
}

VkShaderModule Vulkan::load_shader(const std::string &file) const {
    std::ifstream           input(file, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(input), {}};
    if (bytes.empty()) give_up("cannot read " + file + ". Start the program in the folder with the shaders");
    std::vector<uint32_t> words((bytes.size() + 3) / 4);
    std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char *>(words.data()));

    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = bytes.size();
    info.pCode    = words.data();
    VkShaderModule shader;
    check(vkCreateShaderModule(device, &info, nullptr, &shader), "load a shader");
    return shader;
}

double Vulkan::milliseconds(uint64_t from, uint64_t to) const {
    return static_cast<double>((to - from) & tick_mask_) * ns_per_tick_ / 1e6;
}

// ---- The scenes ----

Counter::Counter(const Vulkan &vulkan) {
    VkBufferCreateInfo for_buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    for_buffer.size  = kSms * sizeof(uint32_t);
    for_buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buffer;
    check(vkCreateBuffer(vulkan.device, &for_buffer, nullptr, &buffer), "create a buffer");
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(vulkan.device, buffer, &needs);
    VkMemoryAllocateInfo for_memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    for_memory.allocationSize  = needs.size;
    for_memory.memoryTypeIndex = vulkan.memory_type(
        needs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory memory;
    check(vkAllocateMemory(vulkan.device, &for_memory, nullptr, &memory), "allocate memory for a buffer");
    check(vkBindBufferMemory(vulkan.device, buffer, memory, 0), "give a buffer its memory");
    check(vkMapMemory(vulkan.device, memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void **>(&on_sm)), "map a buffer");

    const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo for_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    for_layout.bindingCount = 1;
    for_layout.pBindings    = &binding;
    check(vkCreateDescriptorSetLayout(vulkan.device, &for_layout, nullptr, &layout), "describe a buffer");
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo for_pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    for_pool.maxSets       = 1;
    for_pool.poolSizeCount = 1;
    for_pool.pPoolSizes    = &size;
    VkDescriptorPool pool;
    check(vkCreateDescriptorPool(vulkan.device, &for_pool, nullptr, &pool), "describe a buffer");
    VkDescriptorSetAllocateInfo for_set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    for_set.descriptorPool     = pool;
    for_set.descriptorSetCount = 1;
    for_set.pSetLayouts        = &layout;
    check(vkAllocateDescriptorSets(vulkan.device, &for_set, &set), "describe a buffer");
    const VkDescriptorBufferInfo all{buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet         write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet          = set;
    write.descriptorCount = 1;
    write.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo     = &all;
    vkUpdateDescriptorSets(vulkan.device, 1, &write, 0, nullptr);
}

namespace {

// What the shaders get. The vertex scene only reads the first field.
struct Constants {
    uint32_t rounds;
    uint32_t part; // 0: the rectangle in front, 1: the background
};

} // namespace

Scene::Scene(const Vulkan &vulkan, Kind kind, uint32_t width, uint32_t height, uint32_t rounds, int targets,
             const Counter *counter)
    : kind_(kind), size_{width, height}, rounds_(rounds), counter_(counter) {
    const bool              has_depth = kind == Kind::Fragment;
    VkAttachmentDescription attachments[2]{};
    for (VkAttachmentDescription &attachment : attachments) {
        const bool is_depth       = &attachment != attachments;
        attachment.format         = is_depth ? kDepthFormat : kColorFormat;
        attachment.samples        = VK_SAMPLE_COUNT_1_BIT;
        attachment.loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp        = is_depth ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        attachment.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.finalLayout =
            is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    }
    const VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription        subpass{};
    subpass.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount    = 1;
    subpass.pColorAttachments       = &color;
    subpass.pDepthStencilAttachment = has_depth ? &depth : nullptr;
    VkRenderPassCreateInfo for_pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    for_pass.attachmentCount = has_depth ? 2 : 1;
    for_pass.pAttachments    = attachments;
    for_pass.subpassCount    = 1;
    for_pass.pSubpasses      = &subpass;
    check(vkCreateRenderPass(vulkan.device, &for_pass, nullptr, &pass_), "create a render pass");

    for (int i = 0; i < targets; i++) {
        std::vector<VkImageView> images = {vulkan.create_target(width, height, false)};
        if (has_depth) images.push_back(vulkan.create_target(width, height, true));
        VkFramebufferCreateInfo for_target{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        for_target.renderPass      = pass_;
        for_target.attachmentCount = static_cast<uint32_t>(images.size());
        for_target.pAttachments    = images.data();
        for_target.width           = width;
        for_target.height          = height;
        for_target.layers          = 1;
        check(vkCreateFramebuffer(vulkan.device, &for_target, nullptr, &targets_.emplace_back()), "create a target");
    }
    create_pipeline(vulkan);
}

void Scene::create_pipeline(const Vulkan &vulkan) {
    // The shader that does the work of the scene can also count.
    const bool                has_pixels = kind_ == Kind::Fragment;
    const std::string         counting   = counter_ ? "counting_" : "";
    const std::string         vertex     = has_pixels ? "raster.vert.spv" : counting + "vertex_heavy.vert.spv";
    const std::string         fragment   = has_pixels ? counting + "raster.frag.spv" : "vertex_heavy.frag.spv";
    const VkPushConstantRange constants{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                        sizeof(Constants)};
    VkPipelineLayoutCreateInfo for_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    for_layout.pushConstantRangeCount = 1;
    for_layout.pPushConstantRanges    = &constants;
    for_layout.setLayoutCount         = counter_ ? 1 : 0;
    for_layout.pSetLayouts            = counter_ ? &counter_->layout : nullptr;
    check(vkCreatePipelineLayout(vulkan.device, &for_layout, nullptr, &layout_), "create a pipeline layout");

    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage                           = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module                          = vulkan.load_shader(vertex);
    stages[0].pName                           = "main";
    stages[1].stage                           = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module                          = vulkan.load_shader(fragment);
    stages[1].pName                           = "main";

    const VkPipelineVertexInputStateCreateInfo no_vertices{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo triangles{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    triangles.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    const VkViewport viewport{0, 0, static_cast<float>(size_.width), static_cast<float>(size_.height), 0, 1};
    const VkRect2D   everything{{0, 0}, size_};
    VkPipelineViewportStateCreateInfo area{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    area.viewportCount = 1;
    area.pViewports    = &viewport;
    area.scissorCount  = 1;
    area.pScissors     = &everything;

    VkPipelineRasterizationStateCreateInfo rasterization{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rasterization.cullMode  = VK_CULL_MODE_NONE;
    rasterization.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo one_sample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    one_sample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable  = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp   = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState all_channels{};
    all_channels.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blending.attachmentCount = 1;
    blending.pAttachments    = &all_channels;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount          = 2;
    info.pStages             = stages;
    info.pVertexInputState   = &no_vertices;
    info.pInputAssemblyState = &triangles;
    info.pViewportState      = &area;
    info.pRasterizationState = &rasterization;
    info.pMultisampleState   = &one_sample;
    info.pDepthStencilState  = has_pixels ? &depth : nullptr;
    info.pColorBlendState    = &blending;
    info.layout              = layout_;
    info.renderPass          = pass_;
    check(vkCreateGraphicsPipelines(vulkan.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline_),
          "create a pipeline");
    for (const VkPipelineShaderStageCreateInfo &stage : stages)
        vkDestroyShaderModule(vulkan.device, stage.module, nullptr);
}

void Scene::record(VkCommandBuffer commands) const {
    VkClearValue clear[2];
    clear[0].color        = {{0, 0, 0, 1}};
    clear[1].depthStencil = {1, 0};
    const auto draw       = [&](uint32_t part, uint32_t vertices) {
        const Constants constants{rounds_, part};
        vkCmdPushConstants(commands, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                 sizeof constants, &constants);
        vkCmdDraw(commands, vertices, 1, 0, 0);
    };
    for (const VkFramebuffer target : targets_) {
        VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        info.renderPass        = pass_;
        info.framebuffer       = target;
        info.renderArea.extent = size_;
        info.clearValueCount   = kind_ == Kind::Fragment ? 2 : 1;
        info.pClearValues      = clear;
        vkCmdBeginRenderPass(commands, &info, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
        if (counter_)
            vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &counter_->set, 0, nullptr);
        if (kind_ == Kind::Fragment) {
            draw(0, kFrontVertices);
            draw(1, kBackgroundVertices);
        } else {
            draw(0, kTriangleVertices);
        }
        vkCmdEndRenderPass(commands);
    }
}

// ---- CUDA ----

namespace {

// Written by hand, so that building the programs does not need NVIDIA's compiler.
constexpr const char *kSpin = R"(
.version 7.0
.target sm_52
.address_size 64
.visible .entry spin(.param .u64 output, .param .u32 rounds)
{
    .reg .u64 %rd<6>;
    .reg .u32 %r<10>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [output];
    cvta.to.global.u64 %rd2, %rd1;
    ld.param.u32 %r1, [rounds];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    mov.u32 %r6, %r5;
    mov.u32 %r7, 0;
LOOP:
    setp.lt.u32 %p1, %r7, %r1;
    @!%p1 bra END;
    mul.lo.u32 %r8, %r6, 1664525;
    add.u32 %r6, %r8, 1013904223;
    add.u32 %r7, %r7, 1;
    bra LOOP;
END:
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r6;
    ret;
}
)";

} // namespace

void check(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    const char *name = nullptr;
    cuGetErrorName(result, &name);
    give_up(std::string("CUDA cannot ") + what + " (" + (name ? name : "unknown error") + ")");
}

SpinKernel::SpinKernel(uint32_t blocks, uint32_t rounds) : blocks_(blocks), rounds_(rounds) {
    CUdevice gpu;
    CUmodule module;
    check(cuInit(0), "start");
    check(cuDeviceGet(&gpu, 0), "find the GPU");
#if CUDA_VERSION >= 13000
    check(cuCtxCreate(&context_, nullptr, 0, gpu), "create a context");
#else // as on a Jetson
    check(cuCtxCreate(&context_, 0, gpu), "create a context");
#endif
    check(cuMemAlloc(&output_, size_t{blocks} * kThreadsPerBlock * sizeof(uint32_t)), "allocate memory");
    check(cuModuleLoadData(&module, kSpin), "load the kernel");
    check(cuModuleGetFunction(&function_, module, "spin"), "find the kernel");
    check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create a stream");

    // The first launch takes longer than the others, so it must not be measured.
    launch_blocks(1);
    wait_for_all();
}

void SpinKernel::use_in_this_thread() const { check(cuCtxSetCurrent(context_), "use a context"); }

void SpinKernel::launch() const { launch_blocks(blocks_); }

void SpinKernel::launch_blocks(uint32_t blocks) const {
    void *parameters[] = {&output_, &rounds_};
    check(cuLaunchKernel(function_, blocks, 1, 1, kThreadsPerBlock, 1, 1, 0, stream_, parameters, nullptr),
          "launch a kernel");
}

CUevent SpinKernel::create_event() const {
    CUevent event;
    check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING), "create an event");
    return event;
}

void SpinKernel::record(CUevent event) const { check(cuEventRecord(event, stream_), "record an event"); }
void SpinKernel::wait(CUevent event) const { check(cuEventSynchronize(event), "wait for a kernel"); }
void SpinKernel::wait_for_all() const { check(cuStreamSynchronize(stream_), "wait for the kernels"); }

} // namespace bench
