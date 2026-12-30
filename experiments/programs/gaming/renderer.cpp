#include "renderer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "vulkan: %s failed (VkResult %d)\n", what, static_cast<int>(r));
        std::exit(1);
    }
}

// Matches the layout in shaders/scene.{vert,frag}. Both stages declare the
// same block so one range covers both.
struct PushConstants {
    uint32_t frag_iters;
    uint32_t pass;
    uint32_t grid_n;
    uint32_t tex_samples;
    uint32_t layer_count;
    float    t;
};

constexpr VkFormat kColorFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

}  // namespace

void Renderer::init(const Config& cfg) {
    cfg_ = cfg;
    pick_device();
    create_device();
    create_targets();
    create_textures();
    create_descriptors();
    create_render_pass();
    create_pipeline();
    record_command_buffer();
}

void Renderer::pick_device() {
    VkApplicationInfo app{};
    app.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName   = "culkan_ai_gaming";
    app.apiVersion         = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t n = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &n, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(n);
    vk_check(vkEnumeratePhysicalDevices(instance_, &n, devices.data()), "vkEnumeratePhysicalDevices");

    // Must be the NVIDIA device: llvmpipe is enumerated too, and a software
    // rasterizer would produce frame times unrelated to anything on the GPU.
    for (auto d : devices) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.vendorID == 0x10DE) {
            phys_        = d;
            device_name_ = p.deviceName;
            ts_period_   = p.limits.timestampPeriod;
            break;
        }
    }
    if (phys_ == VK_NULL_HANDLE) {
        std::fprintf(stderr, "no NVIDIA physical device found\n");
        std::exit(1);
    }
    if (ts_period_ == 0.0f) {
        std::fprintf(stderr, "device reports timestampPeriod 0 -- no GPU timing available\n");
        std::exit(1);
    }
}

void Renderer::create_device() {
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, qf.data());

    int gfx = -1;
    for (uint32_t i = 0; i < qn; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { gfx = static_cast<int>(i); break; }
    }
    if (gfx < 0) {
        std::fprintf(stderr, "no graphics-capable queue family\n");
        std::exit(1);
    }
    if (qf[gfx].timestampValidBits == 0) {
        std::fprintf(stderr, "graphics queue family reports no valid timestamp bits\n");
        std::exit(1);
    }
    gfx_family_ = static_cast<uint32_t>(gfx);

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = gfx_family_;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{};
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;

    vk_check(vkCreateDevice(phys_, &dci, nullptr, &dev_), "vkCreateDevice");
    vkGetDeviceQueue(dev_, gfx_family_, 0, &gfx_queue_);
}

uint32_t Renderer::find_memory_type(uint32_t bits, VkMemoryPropertyFlags want) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    std::fprintf(stderr, "no suitable memory type (bits=0x%x want=0x%x)\n", bits, want);
    std::exit(1);
}

void Renderer::create_targets() {
    auto make_image = [&](VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                          VkImage* img, VkDeviceMemory* mem, VkImageView* view) {
        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = fmt;
        ici.extent        = { cfg_.width, cfg_.height, 1 };
        ici.mipLevels     = 1;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = usage;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        vk_check(vkCreateImage(dev_, &ici, nullptr, img), "vkCreateImage");

        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev_, *img, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = find_memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(dev_, &mai, nullptr, mem), "vkAllocateMemory");
        vk_check(vkBindImageMemory(dev_, *img, *mem, 0), "vkBindImageMemory");

        VkImageViewCreateInfo ivci{};
        ivci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image            = *img;
        ivci.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format           = fmt;
        ivci.subresourceRange = { aspect, 0, 1, 0, 1 };
        vk_check(vkCreateImageView(dev_, &ivci, nullptr, view), "vkCreateImageView");
    };

    make_image(kColorFormat,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
               VK_IMAGE_ASPECT_COLOR_BIT, &color_img_, &color_mem_, &color_view_);
    make_image(kDepthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
               VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img_, &depth_mem_, &depth_view_);
}

void Renderer::create_textures() {
    tex_mips_ = 1;
    for (uint32_t e = cfg_.tex_size; e > 1; e >>= 1) ++tex_mips_;

    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod       = static_cast<float>(tex_mips_);
    vk_check(vkCreateSampler(dev_, &sci, nullptr, &sampler_), "vkCreateSampler");

    // One command pool reused for every upload.
    VkCommandPool pool;
    VkCommandPoolCreateInfo pci{};
    pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = gfx_family_;
    vk_check(vkCreateCommandPool(dev_, &pci, nullptr, &pool), "vkCreateCommandPool");

    for (uint32_t t = 0; t < kTexCount; ++t) {
        VkImageCreateInfo ici{};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = kColorFormat;
        ici.extent        = { cfg_.tex_size, cfg_.tex_size, 1 };
        ici.mipLevels     = tex_mips_;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        vk_check(vkCreateImage(dev_, &ici, nullptr, &tex_img_[t]), "vkCreateImage(tex)");

        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev_, tex_img_[t], &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = find_memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(dev_, &mai, nullptr, &tex_mem_[t]), "vkAllocateMemory(tex)");
        vk_check(vkBindImageMemory(dev_, tex_img_[t], tex_mem_[t], 0), "vkBindImageMemory(tex)");

        // Every mip filled with procedural noise. Content does not matter;
        // what matters is that the working set is far larger than L2 so the
        // fetches are real DRAM traffic rather than cache hits.
        VkDeviceSize total = 0;
        for (uint32_t m = 0; m < tex_mips_; ++m) {
            const uint32_t e = cfg_.tex_size >> m;
            total += static_cast<VkDeviceSize>(e) * e * 4;
        }

        VkBuffer stage;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size  = total;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vk_check(vkCreateBuffer(dev_, &bci, nullptr, &stage), "vkCreateBuffer(stage)");
        VkMemoryRequirements smr;
        vkGetBufferMemoryRequirements(dev_, stage, &smr);
        VkMemoryAllocateInfo smai{};
        smai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        smai.allocationSize  = smr.size;
        smai.memoryTypeIndex = find_memory_type(
            smr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory smem;
        vk_check(vkAllocateMemory(dev_, &smai, nullptr, &smem), "vkAllocateMemory(stage)");
        vk_check(vkBindBufferMemory(dev_, stage, smem, 0), "vkBindBufferMemory(stage)");

        void* mapped = nullptr;
        vk_check(vkMapMemory(dev_, smem, 0, total, 0, &mapped), "vkMapMemory(stage)");
        auto* px = static_cast<uint32_t*>(mapped);
        std::vector<VkBufferImageCopy> regions(tex_mips_);
        VkDeviceSize off = 0;
        for (uint32_t m = 0; m < tex_mips_; ++m) {
            const uint32_t e = cfg_.tex_size >> m;
            uint32_t h = 0x9E3779B9u * (t + 1u) + 0x85EBCA6Bu * (m + 1u);
            for (uint32_t i = 0; i < e * e; ++i) {
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                px[off / 4 + i] = h | 0xFF000000u;
            }
            VkBufferImageCopy& r = regions[m];
            r = {};
            r.bufferOffset      = off;
            r.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1 };
            r.imageExtent       = { e, e, 1 };
            off += static_cast<VkDeviceSize>(e) * e * 4;
        }
        vkUnmapMemory(dev_, smem);

        VkCommandBuffer cb;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool        = pool;
        cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(dev_, &cbai, &cb), "vkAllocateCommandBuffers(tex)");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer(tex)");

        VkImageMemoryBarrier b{};
        b.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image               = tex_img_[t];
        b.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, tex_mips_, 0, 1 };
        b.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

        vkCmdCopyBufferToImage(cb, stage, tex_img_[t], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());

        b.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer(tex)");

        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;
        vk_check(vkQueueSubmit(gfx_queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(tex)");
        vk_check(vkQueueWaitIdle(gfx_queue_), "vkQueueWaitIdle(tex)");
        vkFreeCommandBuffers(dev_, pool, 1, &cb);
        vkDestroyBuffer(dev_, stage, nullptr);
        vkFreeMemory(dev_, smem, nullptr);

        VkImageViewCreateInfo ivci{};
        ivci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image            = tex_img_[t];
        ivci.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format           = kColorFormat;
        ivci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, tex_mips_, 0, 1 };
        vk_check(vkCreateImageView(dev_, &ivci, nullptr, &tex_view_[t]), "vkCreateImageView(tex)");
    }

    vkDestroyCommandPool(dev_, pool, nullptr);
}

void Renderer::create_descriptors() {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding         = 0;
    binding.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = kTexCount;
    binding.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings    = &binding;
    vk_check(vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &dsl_),
             "vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize psize{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kTexCount };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes    = &psize;
    vk_check(vkCreateDescriptorPool(dev_, &dpci, nullptr, &dpool_), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = dpool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &dsl_;
    vk_check(vkAllocateDescriptorSets(dev_, &dsai, &dset_), "vkAllocateDescriptorSets");

    VkDescriptorImageInfo infos[kTexCount];
    for (uint32_t t = 0; t < kTexCount; ++t)
        infos[t] = { sampler_, tex_view_[t], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

    VkWriteDescriptorSet w{};
    w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet          = dset_;
    w.dstBinding      = 0;
    w.descriptorCount = kTexCount;
    w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo      = infos;
    vkUpdateDescriptorSets(dev_, 1, &w, 0, nullptr);
}

void Renderer::create_render_pass() {
    VkAttachmentDescription attachments[2]{};
    attachments[0].format         = kColorFormat;
    attachments[0].samples        = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout     = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    attachments[1].format          = kDepthFormat;
    attachments[1].samples         = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp          = VK_ATTACHMENT_LOAD_OP_CLEAR;
    // STORE, not DONT_CARE. In multipass mode the later passes LOAD this
    // depth buffer, and discarding it here left them testing against
    // undefined contents -- every layer rejected and the frame measured as
    // nearly free. A single-pass frame does not care either way.
    attachments[1].storeOp         = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[1].stencilLoadOp   = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[1].stencilStoreOp  = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[1].finalLayout     = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference color_ref{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference depth_ref{ 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount    = 1;
    subpass.pColorAttachments       = &color_ref;
    subpass.pDepthStencilAttachment = &depth_ref;

    VkRenderPassCreateInfo rpci{};
    rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 2;
    rpci.pAttachments    = attachments;
    rpci.subpassCount    = 1;
    rpci.pSubpasses      = &subpass;
    vk_check(vkCreateRenderPass(dev_, &rpci, nullptr, &render_pass_), "vkCreateRenderPass");

    // A second pass that LOADs instead of clearing, for multipass mode where
    // each layer is its own render-pass instance and must keep what the
    // previous one wrote.
    VkAttachmentDescription load_attachments[2] = { attachments[0], attachments[1] };
    load_attachments[0].loadOp        = VK_ATTACHMENT_LOAD_OP_LOAD;
    load_attachments[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    load_attachments[0].finalLayout   = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    load_attachments[1].loadOp        = VK_ATTACHMENT_LOAD_OP_LOAD;
    load_attachments[1].storeOp       = VK_ATTACHMENT_STORE_OP_STORE;
    load_attachments[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    load_attachments[1].finalLayout   = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    rpci.pAttachments = load_attachments;
    vk_check(vkCreateRenderPass(dev_, &rpci, nullptr, &render_pass_load_),
             "vkCreateRenderPass(load)");

    VkImageView views[2] = { color_view_, depth_view_ };
    VkFramebufferCreateInfo fbci{};
    fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass      = render_pass_;
    fbci.attachmentCount = 2;
    fbci.pAttachments    = views;
    fbci.width           = cfg_.width;
    fbci.height          = cfg_.height;
    fbci.layers          = 1;
    vk_check(vkCreateFramebuffer(dev_, &fbci, nullptr, &framebuffer_), "vkCreateFramebuffer");
}

VkShaderModule Renderer::load_spv(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::fseek(f, 0, SEEK_END);
    long len = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (len <= 0 || (len % 4) != 0) {
        std::fprintf(stderr, "bad SPIR-V size %ld for %s\n", len, path.c_str());
        std::exit(1);
    }
    std::vector<uint32_t> code(static_cast<size_t>(len) / 4);
    if (std::fread(code.data(), 1, static_cast<size_t>(len), f) != static_cast<size_t>(len)) {
        std::fprintf(stderr, "short read on %s\n", path.c_str());
        std::exit(1);
    }
    std::fclose(f);

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = static_cast<size_t>(len);
    smci.pCode    = code.data();
    VkShaderModule sm;
    vk_check(vkCreateShaderModule(dev_, &smci, nullptr, &sm), "vkCreateShaderModule");
    return sm;
}

void Renderer::create_pipeline() {
    VkShaderModule vert = load_spv(cfg_.shader_dir + "/scene.vert.spv");
    VkShaderModule frag = load_spv(cfg_.shader_dir + "/scene.frag.spv");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName  = "main";

    // No vertex buffers: all geometry comes from gl_VertexIndex.
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(cfg_.width),
                         static_cast<float>(cfg_.height), 0.0f, 1.0f };
    VkRect2D scissor{ { 0, 0 }, { cfg_.width, cfg_.height } };
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.pViewports    = &viewport;
    vp.scissorCount  = 1;
    vp.pScissors     = &scissor;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp   = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState cba{};
    // Blending on: a real frame's ROPs do read-modify-write, not just write.
    cba.blendEnable         = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp        = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.alphaBlendOp        = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cba;

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset     = 0;
    pcr.size       = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &dsl_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcr;
    vk_check(vkCreatePipelineLayout(dev_, &plci, nullptr, &layout_), "vkCreatePipelineLayout");

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.layout              = layout_;
    gpci.renderPass          = render_pass_;
    gpci.subpass             = 0;
    vk_check(vkCreateGraphicsPipelines(dev_, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline_),
             "vkCreateGraphicsPipelines");

    vkDestroyShaderModule(dev_, vert, nullptr);
    vkDestroyShaderModule(dev_, frag, nullptr);
}

void Renderer::record_command_buffer() {
    VkCommandPoolCreateInfo pci{};
    pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = gfx_family_;
    vk_check(vkCreateCommandPool(dev_, &pci, nullptr, &pool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = pool_;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev_, &cbai, &cmd_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vk_check(vkCreateFence(dev_, &fci, nullptr, &fence_), "vkCreateFence");

    VkQueryPoolCreateInfo qpci{};
    qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    vk_check(vkCreateQueryPool(dev_, &qpci, nullptr, &query_), "vkCreateQueryPool");

    // The scene is static, so the command buffer is recorded once and
    // resubmitted every frame. That keeps CPU-side variance out of the
    // measurement; it also means this renderer does not model draw-call
    // submission cost, which is stated rather than hidden.
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vk_check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");

    vkCmdResetQueryPool(cmd_, query_, 0, 2);
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_, 0);

    VkClearValue clears[2];
    clears[0].color        = { { 0.05f, 0.05f, 0.08f, 1.0f } };
    clears[1].depthStencil = { 1.0f, 0 };

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass        = render_pass_;
    rpbi.framebuffer       = framebuffer_;
    rpbi.renderArea        = { { 0, 0 }, { cfg_.width, cfg_.height } };
    rpbi.clearValueCount   = 2;
    rpbi.pClearValues      = clears;
    vkCmdBeginRenderPass(cmd_, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    PushConstants pc{ cfg_.frag_iters, 0u, cfg_.grid_n, cfg_.tex_samples,
                      cfg_.layers, 0.0f };

    auto bind_and_draw = [&](uint32_t pass_index, uint32_t verts) {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &dset_,
                                0, nullptr);
        pc.pass = pass_index;
        vkCmdPushConstants(cmd_, layout_, both, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd_, verts, 1, 0, 0);
    };

    // A full drain between passes. This is the shape of a real frame: a
    // renderer runs depth prepass, shadow maps, G-buffer, lighting and post
    // as separate passes with dependencies between them, and the pipeline
    // empties at each boundary. Those drains are where the SMs go idle, and
    // they are the reason async compute exists at all -- a single fat
    // fragment pass has no such gaps and can show nothing about filling them.
    auto drain = [&]() {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                             VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    const uint32_t grid_verts = 6u * cfg_.grid_n * cfg_.grid_n;

    if (!cfg_.multipass) {
        bind_and_draw(0u, 6);
        for (uint32_t l = 0; l < cfg_.layers; ++l) bind_and_draw(1u + l, grid_verts);
        vkCmdEndRenderPass(cmd_);
    } else {
        // Pass 0 clears and lays down the occluder; every later pass loads.
        bind_and_draw(0u, 6);
        vkCmdEndRenderPass(cmd_);
        for (uint32_t l = 0; l < cfg_.layers; ++l) {
            drain();
            VkRenderPassBeginInfo lb = rpbi;
            lb.renderPass      = render_pass_load_;
            lb.clearValueCount = 0;
            lb.pClearValues    = nullptr;
            vkCmdBeginRenderPass(cmd_, &lb, VK_SUBPASS_CONTENTS_INLINE);
            bind_and_draw(1u + l, grid_verts);
            vkCmdEndRenderPass(cmd_);
        }
    }
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_, 1);
    vk_check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
}

FrameTiming Renderer::render_frame() {
    vk_check(vkResetFences(dev_, 1, &fence_), "vkResetFences");

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd_;

    const auto t0 = std::chrono::steady_clock::now();
    vk_check(vkQueueSubmit(gfx_queue_, 1, &si, fence_), "vkQueueSubmit");
    vk_check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    const auto t1 = std::chrono::steady_clock::now();

    uint64_t ts[2] = { 0, 0 };
    vk_check(vkGetQueryPoolResults(dev_, query_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");

    FrameTiming t{};
    t.gpu_ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ts_period_) / 1e6;
    t.submit_to_complete_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return t;
}

void Renderer::shutdown() {
    if (dev_ == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(dev_);
    vkDestroyQueryPool(dev_, query_, nullptr);
    vkDestroyFence(dev_, fence_, nullptr);
    vkDestroyCommandPool(dev_, pool_, nullptr);
    vkDestroyDescriptorPool(dev_, dpool_, nullptr);
    vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
    vkDestroySampler(dev_, sampler_, nullptr);
    for (uint32_t t = 0; t < kTexCount; ++t) {
        vkDestroyImageView(dev_, tex_view_[t], nullptr);
        vkDestroyImage(dev_, tex_img_[t], nullptr);
        vkFreeMemory(dev_, tex_mem_[t], nullptr);
    }
    vkDestroyPipeline(dev_, pipeline_, nullptr);
    vkDestroyPipelineLayout(dev_, layout_, nullptr);
    vkDestroyFramebuffer(dev_, framebuffer_, nullptr);
    vkDestroyRenderPass(dev_, render_pass_load_, nullptr);
    vkDestroyRenderPass(dev_, render_pass_, nullptr);
    vkDestroyImageView(dev_, depth_view_, nullptr);
    vkDestroyImage(dev_, depth_img_, nullptr);
    vkFreeMemory(dev_, depth_mem_, nullptr);
    vkDestroyImageView(dev_, color_view_, nullptr);
    vkDestroyImage(dev_, color_img_, nullptr);
    vkFreeMemory(dev_, color_mem_, nullptr);
    vkDestroyDevice(dev_, nullptr);
    vkDestroyInstance(instance_, nullptr);
    dev_ = VK_NULL_HANDLE;
}
