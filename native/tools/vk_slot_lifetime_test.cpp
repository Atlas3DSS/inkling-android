#include "inkling/memory_budget.h"
#include "inkling/sha256.h"
#include "inkling/staging_ring.h"
#include "slot_verify_spv.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

namespace {

namespace fs = std::filesystem;
constexpr std::uint64_t kMiB = 1024ull * 1024ull;

struct PushConsts {
  std::uint32_t count;
  std::uint32_t work_iters;
  std::uint32_t seed;
  std::uint32_t reserved;
};

struct VkApi {
  void* lib = nullptr;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  std::uint32_t queue_family = 0;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
  VkShaderModule shader = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkSemaphore tl_sem = VK_NULL_HANDLE;

  VkPhysicalDeviceProperties2 props2{};
  VkPhysicalDeviceMemoryProperties2 mem2{};
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  bool budget_ext_present = false;
  bool timeline_sem_supported = false;
  std::uint32_t host_coherent_mem_type = UINT32_MAX;

  PFN_vkGetInstanceProcAddr get_iproc = nullptr;
  PFN_vkGetDeviceProcAddr get_dproc = nullptr;
  PFN_vkDestroyInstance destroy_instance = nullptr;
  PFN_vkCreateDevice create_device = nullptr;
  PFN_vkDestroyDevice destroy_device = nullptr;
  PFN_vkGetDeviceQueue get_queue = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements get_buf_reqs = nullptr;
  PFN_vkAllocateMemory alloc_mem = nullptr;
  PFN_vkFreeMemory free_mem = nullptr;
  PFN_vkBindBufferMemory bind_buf_mem = nullptr;
  PFN_vkMapMemory map_mem = nullptr;
  PFN_vkUnmapMemory unmap_mem = nullptr;
  PFN_vkCreateSemaphore create_sem = nullptr;
  PFN_vkDestroySemaphore destroy_sem = nullptr;
  PFN_vkGetSemaphoreCounterValue get_sem_val = nullptr;
  PFN_vkWaitSemaphores wait_sems = nullptr;
  PFN_vkCreateCommandPool create_cpool = nullptr;
  PFN_vkDestroyCommandPool destroy_cpool = nullptr;
  PFN_vkAllocateCommandBuffers alloc_cmds = nullptr;
  PFN_vkFreeCommandBuffers free_cmds = nullptr;
  PFN_vkBeginCommandBuffer begin_cmd = nullptr;
  PFN_vkEndCommandBuffer end_cmd = nullptr;
  PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
  PFN_vkCreatePipelineLayout create_playout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_playout = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateComputePipelines create_pipes = nullptr;
  PFN_vkDestroyPipeline destroy_pipe = nullptr;
  PFN_vkCreateDescriptorPool create_dpool = nullptr;
  PFN_vkDestroyDescriptorPool destroy_dpool = nullptr;
  PFN_vkAllocateDescriptorSets alloc_dsets = nullptr;
  PFN_vkUpdateDescriptorSets update_dsets = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_dsets = nullptr;
  PFN_vkCmdPushConstants cmd_push = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkQueueSubmit queue_submit = nullptr;
  PFN_vkDeviceWaitIdle dev_wait_idle = nullptr;

  ~VkApi() { cleanup(); }

  void cleanup() {
    if (dev != VK_NULL_HANDLE) {
      if (dev_wait_idle) dev_wait_idle(dev);
      if (tl_sem && destroy_sem) destroy_sem(dev, tl_sem, nullptr);
      if (pipe && destroy_pipe) destroy_pipe(dev, pipe, nullptr);
      if (shader && destroy_shader) destroy_shader(dev, shader, nullptr);
      if (pipe_layout && destroy_playout) destroy_playout(dev, pipe_layout, nullptr);
      if (desc_pool && destroy_dpool) destroy_dpool(dev, desc_pool, nullptr);
      if (dsl && destroy_dsl) destroy_dsl(dev, dsl, nullptr);
      if (cmd_pool && destroy_cpool) destroy_cpool(dev, cmd_pool, nullptr);
      if (destroy_device) destroy_device(dev, nullptr);
      dev = VK_NULL_HANDLE;
    }
    if (inst != VK_NULL_HANDLE && destroy_instance) {
      destroy_instance(inst, nullptr);
      inst = VK_NULL_HANDLE;
    }
    if (lib) {
      ::dlclose(lib);
      lib = nullptr;
    }
  }
};

struct VkBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  std::uint8_t* ptr = nullptr;
  std::size_t size = 0;
};

bool init_vulkan(VkApi* v, std::string* err) {
#ifdef __ANDROID__
  v->lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#else
  v->lib = ::dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!v->lib) v->lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!v->lib) {
    *err = "failed to dlopen libvulkan";
    return false;
  }
  v->get_iproc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(v->lib, "vkGetInstanceProcAddr"));
  if (!v->get_iproc) {
    *err = "missing vkGetInstanceProcAddr";
    return false;
  }
  auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      v->get_iproc(nullptr, "vkEnumerateInstanceVersion"));
  std::uint32_t api_ver = VK_API_VERSION_1_0;
  if (enum_ver) (void)enum_ver(&api_ver);
  auto create_inst =
      reinterpret_cast<PFN_vkCreateInstance>(v->get_iproc(nullptr, "vkCreateInstance"));

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "inkling_vk_slot_lifetime_test";
  app.apiVersion = std::min(api_ver, VK_API_VERSION_1_3);
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  if (!create_inst || create_inst(&ici, nullptr, &v->inst) != VK_SUCCESS) {
    *err = "vkCreateInstance failed";
    return false;
  }

  v->destroy_instance =
      reinterpret_cast<PFN_vkDestroyInstance>(v->get_iproc(v->inst, "vkDestroyInstance"));
  auto enum_pds = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      v->get_iproc(v->inst, "vkEnumeratePhysicalDevices"));
  auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      v->get_iproc(v->inst, "vkGetPhysicalDeviceProperties2"));
  auto get_feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      v->get_iproc(v->inst, "vkGetPhysicalDeviceFeatures2"));
  auto get_qprops = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      v->get_iproc(v->inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
  auto get_mem2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
      v->get_iproc(v->inst, "vkGetPhysicalDeviceMemoryProperties2"));
  auto enum_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      v->get_iproc(v->inst, "vkEnumerateDeviceExtensionProperties"));
  v->create_device = reinterpret_cast<PFN_vkCreateDevice>(v->get_iproc(v->inst, "vkCreateDevice"));
  v->get_dproc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(v->get_iproc(v->inst, "vkGetDeviceProcAddr"));

  std::uint32_t npd = 0;
  if (enum_pds) (void)enum_pds(v->inst, &npd, nullptr);
  std::vector<VkPhysicalDevice> pds(npd);
  if (npd == 0 || !enum_pds || enum_pds(v->inst, &npd, pds.data()) != VK_SUCCESS) {
    *err = "no physical Vulkan devices found";
    return false;
  }
  v->pd = pds[0];

  v->props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  if (get_props2) get_props2(v->pd, &v->props2);

  VkPhysicalDeviceVulkan12Features f12{};
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  VkPhysicalDeviceFeatures2 f2{};
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &f12;
  if (get_feats2) get_feats2(v->pd, &f2);
  v->timeline_sem_supported = (f12.timelineSemaphore == VK_TRUE);
  if (!v->timeline_sem_supported) {
    *err = "VkPhysicalDeviceVulkan12Features.timelineSemaphore is false";
    return false;
  }

  std::uint32_t ne = 0;
  if (enum_exts) (void)enum_exts(v->pd, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  if (ne > 0 && enum_exts) (void)enum_exts(v->pd, nullptr, &ne, exts.data());
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
      v->budget_ext_present = true;
      break;
    }
  }

  v->budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  v->mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  v->mem2.pNext = v->budget_ext_present ? &v->budget : nullptr;
  if (get_mem2) get_mem2(v->pd, &v->mem2);

  for (std::uint32_t ti = 0; ti < v->mem2.memoryProperties.memoryTypeCount; ++ti) {
    const auto flags = v->mem2.memoryProperties.memoryTypes[ti].propertyFlags;
    if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      v->host_coherent_mem_type = ti;
      break;
    }
  }
  if (v->host_coherent_mem_type == UINT32_MAX) {
    *err = "no HOST_VISIBLE|HOST_COHERENT memory type found";
    return false;
  }

  std::uint32_t nq = 0;
  get_qprops(v->pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qps(nq);
  get_qprops(v->pd, &nq, qps.data());
  bool q_found = false;
  for (std::uint32_t qi = 0; qi < nq; ++qi) {
    if (qps[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      v->queue_family = qi;
      q_found = true;
      break;
    }
  }
  if (!q_found) {
    *err = "no VK_QUEUE_COMPUTE_BIT queue family";
    return false;
  }

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo dq{};
  dq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  dq.queueFamilyIndex = v->queue_family;
  dq.queueCount = 1;
  dq.pQueuePriorities = &prio;

  VkPhysicalDeviceVulkan12Features en12{};
  en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  en12.timelineSemaphore = VK_TRUE;

  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &en12;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &dq;
  if (v->create_device(v->pd, &dci, nullptr, &v->dev) != VK_SUCCESS) {
    *err = "vkCreateDevice failed";
    return false;
  }

#define LOAD_DEV(field, type, name)                               \
  v->field = reinterpret_cast<type>(v->get_dproc(v->dev, name)); \
  if (!v->field) {                                                \
    *err = std::string("missing ") + name;                        \
    return false;                                                 \
  }
  LOAD_DEV(destroy_device, PFN_vkDestroyDevice, "vkDestroyDevice");
  LOAD_DEV(get_queue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
  LOAD_DEV(create_buffer, PFN_vkCreateBuffer, "vkCreateBuffer");
  LOAD_DEV(destroy_buffer, PFN_vkDestroyBuffer, "vkDestroyBuffer");
  LOAD_DEV(get_buf_reqs, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
  LOAD_DEV(alloc_mem, PFN_vkAllocateMemory, "vkAllocateMemory");
  LOAD_DEV(free_mem, PFN_vkFreeMemory, "vkFreeMemory");
  LOAD_DEV(bind_buf_mem, PFN_vkBindBufferMemory, "vkBindBufferMemory");
  LOAD_DEV(map_mem, PFN_vkMapMemory, "vkMapMemory");
  LOAD_DEV(unmap_mem, PFN_vkUnmapMemory, "vkUnmapMemory");
  LOAD_DEV(create_sem, PFN_vkCreateSemaphore, "vkCreateSemaphore");
  LOAD_DEV(destroy_sem, PFN_vkDestroySemaphore, "vkDestroySemaphore");
  LOAD_DEV(get_sem_val, PFN_vkGetSemaphoreCounterValue, "vkGetSemaphoreCounterValue");
  LOAD_DEV(wait_sems, PFN_vkWaitSemaphores, "vkWaitSemaphores");
  LOAD_DEV(create_cpool, PFN_vkCreateCommandPool, "vkCreateCommandPool");
  LOAD_DEV(destroy_cpool, PFN_vkDestroyCommandPool, "vkDestroyCommandPool");
  LOAD_DEV(alloc_cmds, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
  LOAD_DEV(free_cmds, PFN_vkFreeCommandBuffers, "vkFreeCommandBuffers");
  LOAD_DEV(begin_cmd, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer");
  LOAD_DEV(end_cmd, PFN_vkEndCommandBuffer, "vkEndCommandBuffer");
  LOAD_DEV(create_dsl, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
  LOAD_DEV(destroy_dsl, PFN_vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
  LOAD_DEV(create_playout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout");
  LOAD_DEV(destroy_playout, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
  LOAD_DEV(create_shader, PFN_vkCreateShaderModule, "vkCreateShaderModule");
  LOAD_DEV(destroy_shader, PFN_vkDestroyShaderModule, "vkDestroyShaderModule");
  LOAD_DEV(create_pipes, PFN_vkCreateComputePipelines, "vkCreateComputePipelines");
  LOAD_DEV(destroy_pipe, PFN_vkDestroyPipeline, "vkDestroyPipeline");
  LOAD_DEV(create_dpool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool");
  LOAD_DEV(destroy_dpool, PFN_vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
  LOAD_DEV(alloc_dsets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
  LOAD_DEV(update_dsets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
  LOAD_DEV(cmd_bind_pipe, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
  LOAD_DEV(cmd_bind_dsets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
  LOAD_DEV(cmd_push, PFN_vkCmdPushConstants, "vkCmdPushConstants");
  LOAD_DEV(cmd_dispatch, PFN_vkCmdDispatch, "vkCmdDispatch");
  LOAD_DEV(queue_submit, PFN_vkQueueSubmit, "vkQueueSubmit");
  LOAD_DEV(dev_wait_idle, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");
#undef LOAD_DEV

  v->get_queue(v->dev, v->queue_family, 0, &v->queue);

  VkSemaphoreTypeCreateInfo stci{};
  stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  stci.initialValue = 0;
  VkSemaphoreCreateInfo sci{};
  sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  sci.pNext = &stci;
  if (v->create_sem(v->dev, &sci, nullptr, &v->tl_sem) != VK_SUCCESS) {
    *err = "failed to create timeline semaphore";
    return false;
  }

  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = v->queue_family;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  if (v->create_cpool(v->dev, &cpci, nullptr, &v->cmd_pool) != VK_SUCCESS) {
    *err = "vkCreateCommandPool failed";
    return false;
  }

  VkDescriptorSetLayoutBinding bindings[2]{};
  bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dslci{};
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = 2;
  dslci.pBindings = bindings;
  if (v->create_dsl(v->dev, &dslci, nullptr, &v->dsl) != VK_SUCCESS) {
    *err = "vkCreateDescriptorSetLayout failed";
    return false;
  }

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts)};
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &v->dsl;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (v->create_playout(v->dev, &plci, nullptr, &v->pipe_layout) != VK_SUCCESS) {
    *err = "vkCreatePipelineLayout failed";
    return false;
  }

  VkShaderModuleCreateInfo smci{};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = kSlotVerifySpv_size_bytes;
  smci.pCode = kSlotVerifySpv;
  if (v->create_shader(v->dev, &smci, nullptr, &v->shader) != VK_SUCCESS) {
    *err = "vkCreateShaderModule failed";
    return false;
  }

  VkComputePipelineCreateInfo pci{};
  pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pci.stage.module = v->shader;
  pci.stage.pName = "main";
  pci.layout = v->pipe_layout;
  if (v->create_pipes(v->dev, VK_NULL_HANDLE, 1, &pci, nullptr, &v->pipe) != VK_SUCCESS) {
    *err = "vkCreateComputePipelines failed";
    return false;
  }

  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 16;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  if (v->create_dpool(v->dev, &dpci, nullptr, &v->desc_pool) != VK_SUCCESS) {
    *err = "vkCreateDescriptorPool failed";
    return false;
  }
  return true;
}

bool create_mapped_buf(VkApi& v, std::size_t bytes, VkBuf* out) {
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (v.create_buffer(v.dev, &bci, nullptr, &out->buf) != VK_SUCCESS) return false;
  VkMemoryRequirements req{};
  v.get_buf_reqs(v.dev, out->buf, &req);
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = v.host_coherent_mem_type;
  if (v.alloc_mem(v.dev, &mai, nullptr, &out->mem) != VK_SUCCESS) return false;
  if (v.bind_buf_mem(v.dev, out->buf, out->mem, 0) != VK_SUCCESS) return false;
  void* mapped = nullptr;
  if (v.map_mem(v.dev, out->mem, 0, bytes, 0, &mapped) != VK_SUCCESS) return false;
  out->ptr = static_cast<std::uint8_t*>(mapped);
  out->size = bytes;
  return true;
}

void destroy_mapped_buf(VkApi& v, VkBuf& b) {
  if (b.ptr && b.mem) {
    v.unmap_mem(v.dev, b.mem);
    b.ptr = nullptr;
  }
  if (b.buf) {
    v.destroy_buffer(v.dev, b.buf, nullptr);
    b.buf = VK_NULL_HANDLE;
  }
  if (b.mem) {
    v.free_mem(v.dev, b.mem, nullptr);
    b.mem = VK_NULL_HANDLE;
  }
}

class VkRingMemoryOps : public inkling::IRingMemoryOps {
 public:
  VkRingMemoryOps(std::vector<VkBuf>* subbufs, std::uint64_t atom)
      : subbufs_(subbufs), atom_(std::max<std::uint64_t>(1, atom)) {}

  bool is_host_coherent() const noexcept override { return true; }
  std::uint64_t non_coherent_atom_size() const noexcept override { return atom_; }
  std::uint8_t* mapped_ptr(std::uint32_t subbuf_idx, std::uint64_t offset) noexcept override {
    if (subbuf_idx >= subbufs_->size() || offset >= (*subbufs_)[subbuf_idx].size) return nullptr;
    return (*subbufs_)[subbuf_idx].ptr + offset;
  }
  bool requires_bounce_buffer() const noexcept override { return false; }
  std::uint8_t* bounce_ptr(std::uint32_t) noexcept override { return nullptr; }
  std::uint64_t bounce_buffer_bytes() const noexcept override { return 0; }
  bool flush_non_coherent_range(std::uint32_t, std::uint64_t, std::uint64_t) override { return true; }
  bool invalidate_non_coherent_range(std::uint32_t, std::uint64_t, std::uint64_t) override {
    return true;
  }
  bool copy_bounce_to_device(std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t,
                             std::uint64_t*) override {
    return false;
  }

 private:
  std::vector<VkBuf>* subbufs_;
  std::uint64_t atom_;
};

class VkRingSyncOps : public inkling::IRingSyncOps {
 public:
  explicit VkRingSyncOps(VkApi* v) : v_(v) {}
  std::uint64_t query_compute_timeline_completed() const noexcept override {
    std::uint64_t val = 0;
    if (v_->get_sem_val(v_->dev, v_->tl_sem, &val) != VK_SUCCESS) return 0;
    return val;
  }
  std::uint64_t query_transfer_timeline_completed() const noexcept override { return 0; }

 private:
  VkApi* v_;
};

class GateIoInterceptor : public inkling::IRingIoInterceptor {
 public:
  bool before_pread(std::uint32_t, std::uint64_t, const std::atomic<bool>& cancel_flag) override {
    std::unique_lock<std::mutex> lk(mu_);
    ++entered_;
    cv_.notify_all();
    cv_.wait(lk, [&]() { return !block_ || cancel_flag.load(std::memory_order_acquire); });
    return !cancel_flag.load(std::memory_order_acquire);
  }
  void on_cancel(std::uint32_t) noexcept override {
    std::lock_guard<std::mutex> g(mu_);
    cv_.notify_all();
  }
  void set_blocking(bool b) {
    {
      std::lock_guard<std::mutex> g(mu_);
      block_ = b;
      if (!b) entered_ = 0;
    }
    cv_.notify_all();
  }
  void wait_entered() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return entered_ > 0; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool block_ = false;
  int entered_ = 0;
};

std::vector<std::uint32_t> host_verify_oracle(const std::uint8_t* bytes, std::size_t nbytes,
                                              std::uint32_t work_iters, std::uint32_t seed) {
  const std::uint32_t count = static_cast<std::uint32_t>(nbytes / sizeof(std::uint32_t));
  const auto* words = reinterpret_cast<const std::uint32_t*>(bytes);
  std::vector<std::uint32_t> out(128, 0);
  for (std::uint32_t gid = 0; gid < 64u; ++gid) {
    std::uint32_t acc = seed ^ (gid * 2654435761u);
    for (std::uint32_t idx = gid; idx < count; idx += 64u) {
      acc = (acc * 1664525u + 1013904223u) ^ words[idx];
    }
    std::uint32_t spin = acc;
    for (std::uint32_t it = 0; it < work_iters; ++it) {
      spin = (spin * 2246822519u + 3266489917u) ^ (it + 1u);
    }
    out[gid] = acc;
    out[gid + 64u] = spin;
  }
  return out;
}

bool dispatch_verify(VkApi& v, VkBuf& in_buf, VkBuf& out_buf, std::uint64_t in_off,
                     std::size_t in_bytes, std::uint32_t work_iters, std::uint32_t seed,
                     std::uint64_t signal_val) {
  std::memset(out_buf.ptr, 0, out_buf.size);

  VkDescriptorSet dset = VK_NULL_HANDLE;
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = v.desc_pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &v.dsl;
  if (v.alloc_dsets(v.dev, &dsai, &dset) != VK_SUCCESS) return false;

  VkDescriptorBufferInfo in_info{in_buf.buf, in_off, in_bytes};
  VkDescriptorBufferInfo out_info{out_buf.buf, 0, 512};
  VkWriteDescriptorSet writes[2]{};
  writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &in_info, nullptr};
  writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &out_info, nullptr};
  v.update_dsets(v.dev, 2, writes, 0, nullptr);

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = v.cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (v.alloc_cmds(v.dev, &cbai, &cmd) != VK_SUCCESS) return false;

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  v.begin_cmd(cmd, &bi);
  v.cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipe);
  v.cmd_bind_dsets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipe_layout, 0, 1, &dset, 0, nullptr);
  PushConsts pc{static_cast<std::uint32_t>(in_bytes / 4u), work_iters, seed, 0u};
  v.cmd_push(cmd, v.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  v.cmd_dispatch(cmd, 1, 1, 1);
  v.end_cmd(cmd);

  VkTimelineSemaphoreSubmitInfo tssi{};
  tssi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  tssi.signalSemaphoreValueCount = 1;
  tssi.pSignalSemaphoreValues = &signal_val;

  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.pNext = &tssi;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  si.signalSemaphoreCount = 1;
  si.pSignalSemaphores = &v.tl_sem;
  return v.queue_submit(v.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS;
}

bool wait_timeline(VkApi& v, std::uint64_t val) {
  VkSemaphoreWaitInfo wi{};
  wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wi.semaphoreCount = 1;
  wi.pSemaphores = &v.tl_sem;
  wi.pValues = &val;
  return v.wait_sems(v.dev, &wi, 30ull * 1000ull * 1000ull * 1000ull) == VK_SUCCESS;
}

bool write_pattern_file(const std::string& path, std::size_t bytes, std::uint32_t mult,
                        std::uint32_t add) {
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) return false;
  std::vector<std::uint32_t> chunk(256u * 1024u);  // 1 MiB
  std::size_t off = 0;
  std::uint32_t word_idx = 0;
  while (off < bytes) {
    const std::size_t take_bytes = std::min<std::size_t>(bytes - off, chunk.size() * 4u);
    const std::size_t nwords = take_bytes / 4u;
    for (std::size_t i = 0; i < nwords; ++i) {
      chunk[i] = (word_idx++ * mult) ^ add;
    }
    std::size_t w = 0;
    while (w < take_bytes) {
      const ssize_t n = ::write(fd, reinterpret_cast<const std::uint8_t*>(chunk.data()) + w,
                                take_bytes - w);
      if (n <= 0) {
        ::close(fd);
        return false;
      }
      w += static_cast<std::size_t>(n);
    }
    off += take_bytes;
  }
  ::close(fd);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string work_dir = "/tmp";
  std::string out_path;
  bool allow_host = false;
  std::uint32_t work_iters = 8000000u;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
    else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (arg == "--work-iters" && i + 1 < argc) {
      work_iters = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--allow-host-gpu-probe") allow_host = true;
  }
  (void)allow_host;

#ifndef __ANDROID__
  if (!allow_host) {
    std::cerr << "Host Vulkan blocked without --allow-host-gpu-probe\n";
    return 2;
  }
#endif

  const fs::path tmp = fs::path(work_dir) / ("vk_lifetime_" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  const std::string path_a = (tmp / "pack_a.bin").string();
  const std::string path_b = (tmp / "pack_b.bin").string();

  constexpr std::size_t kSubbufBytes = 64ull * kMiB;  // <= 128 MiB maxStorageBufferRange on Adreno 750
  constexpr std::size_t kPackBytes = 64ull * kMiB;
  write_pattern_file(path_a, kPackBytes, 2654435761u, 0x11223344u);
  write_pattern_file(path_b, kPackBytes, 2246822519u, 0x55667788u);

  std::shared_ptr<inkling::PackHandle> pack_a, pack_b;
  std::string err;
  if (!inkling::PackHandle::open_verified_file(path_a, &pack_a, &err) ||
      !inkling::PackHandle::open_verified_file(path_b, &pack_b, &err)) {
    std::cerr << "Pack open failed: " << err << "\n";
    return 1;
  }

  VkApi vk;
  if (!init_vulkan(&vk, &err)) {
    std::cerr << "Vulkan init failed: " << err << "\n";
    return 1;
  }

  std::vector<VkBuf> subbufs(3);
  VkBuf out_buf{};
  for (auto& b : subbufs) {
    if (!create_mapped_buf(vk, kSubbufBytes, &b)) {
      std::cerr << "Failed allocating 64 MiB Vulkan subbuffer\n";
      return 1;
    }
  }
  if (!create_mapped_buf(vk, 4096, &out_buf)) {
    std::cerr << "Failed allocating output buffer\n";
    return 1;
  }

  VkRingMemoryOps mem_ops(&subbufs, vk.props2.properties.limits.nonCoherentAtomSize);
  VkRingSyncOps sync_ops(&vk);
  GateIoInterceptor interceptor;

  inkling::StagingRingConfig rcfg{3, kSubbufBytes, kSubbufBytes, 0, 0};
  inkling::StagingRingController ring(rcfg, pack_a, &mem_ops, &sync_ops, nullptr, &interceptor);
  if (ring.validate_layout_and_budget(&err) != INKLING_OK) {
    std::cerr << "validate_layout_and_budget failed: " << err << "\n";
    return 1;
  }

  // Test 1: In-flight GPU timeline semaphore blocks recycle, then post-wait recycle + reload matches.
  bool t1_blocked = false;
  bool t1_post_wait_ok = false;
  bool t1_checksum_a_ok = false;
  bool t1_checksum_reload_ok = false;
  std::uint64_t t1_sem_during = 999;

  if (ring.begin_load(0, pack_a, 0, 0, 1, 0, kSubbufBytes, 1, &err) == INKLING_OK &&
      ring.wait_io_complete(0, &err) == INKLING_OK) {
    const auto s0 = ring.slot_snapshot(0);
    // Large work_iters on 64 MiB keeps Adreno shader busy long enough for immediate host poll.
    if (dispatch_verify(vk, subbufs[s0.subbuf_idx], out_buf, s0.byte_offset, kSubbufBytes,
                        work_iters, 0xA1B2C3D4u, 1) &&
        ring.mark_in_flight_gpu(0, s0.generation, 1, &err) == INKLING_OK) {
      t1_sem_during = sync_ops.query_compute_timeline_completed();
      t1_blocked = (ring.recycle_slot(0, false, &err) == INKLING_ERR_SLOT_BUSY);
      if (wait_timeline(vk, 1)) {
        const auto exp_a = host_verify_oracle(subbufs[s0.subbuf_idx].ptr + s0.byte_offset,
                                              kSubbufBytes, work_iters, 0xA1B2C3D4u);
        std::vector<std::uint32_t> got_a(128);
        std::memcpy(got_a.data(), out_buf.ptr, 512);
        t1_checksum_a_ok = (got_a == exp_a);
        t1_post_wait_ok = ring.can_recycle_slot(0, &err) &&
                          (ring.recycle_slot(0, false, &err) == INKLING_OK);

        // Reload slot 0 after recycle with a shifted slice/seed and verify second GPU pass.
        if (t1_post_wait_ok &&
            ring.begin_load(0, pack_a, 1, 0, 1, 4096, kSubbufBytes - 4096, 2, &err) == INKLING_OK &&
            ring.wait_io_complete(0, &err) == INKLING_OK) {
          const auto s0_r = ring.slot_snapshot(0);
          if (dispatch_verify(vk, subbufs[s0_r.subbuf_idx], out_buf, s0_r.byte_offset,
                              kSubbufBytes - 4096, 1000u, 0x01020304u, 2) &&
              wait_timeline(vk, 2)) {
            const auto exp_r = host_verify_oracle(subbufs[s0_r.subbuf_idx].ptr + s0_r.byte_offset,
                                                  kSubbufBytes - 4096, 1000u, 0x01020304u);
            std::vector<std::uint32_t> got_r(128);
            std::memcpy(got_r.data(), out_buf.ptr, 512);
            t1_checksum_reload_ok = (got_r == exp_r);
          }
        }
      }
    }
  }

  // Test 2: 3 x 64 MiB = 192 MiB multi-range ring verification under 128 MiB storage-buffer limit.
  bool t2_multi_range_ok = true;
  for (std::uint32_t slot = 0; slot < 3; ++slot) {
    const auto s = ring.slot_snapshot(slot);
    if (s.state == inkling::SlotState::Free) {
      if (ring.begin_load(slot, pack_a, static_cast<std::int32_t>(slot), 0, 1, 0, kSubbufBytes,
                          3 + slot, &err) != INKLING_OK ||
          ring.wait_io_complete(slot, &err) != INKLING_OK) {
        t2_multi_range_ok = false;
        break;
      }
    }
    const auto s_now = ring.slot_snapshot(slot);
    const std::uint64_t tl_val = 3 + slot;
    if (!dispatch_verify(vk, subbufs[s_now.subbuf_idx], out_buf, s_now.byte_offset, kSubbufBytes,
                         100u, 0x9900u + slot, tl_val) ||
        !wait_timeline(vk, tl_val)) {
      t2_multi_range_ok = false;
      break;
    }
    const auto exp = host_verify_oracle(subbufs[s_now.subbuf_idx].ptr + s_now.byte_offset,
                                        kSubbufBytes, 100u, 0x9900u + slot);
    std::vector<std::uint32_t> got(128);
    std::memcpy(got.data(), out_buf.ptr, 512);
    if (got != exp) {
      t2_multi_range_ok = false;
      break;
    }
  }

  // Test 3: Live PerHeapBudgetGovernor absent-VK_EXT_memory_budget fallback + rejection.
  inkling::VulkanHeapSnapshot hsnap{};
  const auto obs = inkling::read_linux_proc_observed();
  hsnap.heap_count = std::min<std::uint32_t>(vk.mem2.memoryProperties.memoryHeapCount,
                                             inkling::VulkanHeapSnapshot::kMaxHeaps);
  hsnap.budget_ext_present = vk.budget_ext_present;
  hsnap.sys_mem_available_bytes = obs.mem_available_bytes;
  for (std::uint32_t hi = 0; hi < hsnap.heap_count; ++hi) {
    hsnap.static_heap_size[hi] = vk.mem2.memoryProperties.memoryHeaps[hi].size;
    hsnap.heap_flags[hi] = vk.mem2.memoryProperties.memoryHeaps[hi].flags;
    if (vk.budget_ext_present) {
      hsnap.heap_budget[hi] = vk.budget.heapBudget[hi];
      hsnap.heap_usage[hi] = vk.budget.heapUsage[hi];
    }
  }
  inkling::PerHeapBudgetGovernor heap_gov(512ull * kMiB);
  const std::uint64_t mod_alloc = 192ull * kMiB;
  const bool t3_admit_ok = (heap_gov.try_allocate(0, mod_alloc, hsnap, &err) == INKLING_OK);
  const std::uint64_t huge_alloc = std::max(hsnap.static_heap_size[0], obs.mem_available_bytes) + kMiB;
  const bool t3_reject_ok =
      (heap_gov.try_allocate(0, huge_alloc, hsnap, &err) == INKLING_ERR_HEAP_BUDGET_EXCEEDED);

  // Test 4: Delayed I/O cancel-and-join + pack switch with GPU barrier.
  for (std::uint32_t s = 0; s < 3; ++s) {
    (void)ring.recycle_slot(s, true, &err);
  }
  bool t4_cancel_ok = false;
  bool t4_switch_blocked = false;
  bool t4_switch_after_ok = false;
  bool t4_pack_b_ok = false;

  interceptor.set_blocking(true);
  if (ring.begin_load(1, pack_a, 2, 0, 1, 0, 1024u * 1024u, 10, &err) == INKLING_OK) {
    interceptor.wait_entered();
    const bool busy_before_cancel = (ring.recycle_slot(1, false, &err) == INKLING_ERR_SLOT_BUSY);
    const bool cancelled = (ring.recycle_slot(1, true, &err) == INKLING_OK);
    t4_cancel_ok = busy_before_cancel && cancelled;
  }
  interceptor.set_blocking(false);

  if (ring.begin_load(1, pack_a, 3, 0, 1, 0, 4u * kMiB, 11, &err) == INKLING_OK &&
      ring.wait_io_complete(1, &err) == INKLING_OK) {
    const auto s1 = ring.slot_snapshot(1);
    if (dispatch_verify(vk, subbufs[s1.subbuf_idx], out_buf, s1.byte_offset, 4u * kMiB, work_iters,
                        0x1357u, 6) &&
        ring.mark_in_flight_gpu(1, s1.generation, 6, &err) == INKLING_OK) {
      t4_switch_blocked = (ring.switch_pack(pack_b, &err) == INKLING_ERR_SLOT_BUSY);
      if (wait_timeline(vk, 6)) {
        t4_switch_after_ok = (ring.switch_pack(pack_b, &err) == INKLING_OK);
        if (t4_switch_after_ok &&
            ring.begin_load(1, pack_b, 4, 0, 1, 0, 4u * kMiB, 12, &err) == INKLING_OK &&
            ring.wait_io_complete(1, &err) == INKLING_OK) {
          const auto s1_b = ring.slot_snapshot(1);
          if (dispatch_verify(vk, subbufs[s1_b.subbuf_idx], out_buf, s1_b.byte_offset, 4u * kMiB,
                              500u, 0x2468u, 7) &&
              wait_timeline(vk, 7)) {
            const auto exp_b = host_verify_oracle(subbufs[s1_b.subbuf_idx].ptr + s1_b.byte_offset,
                                                  4u * kMiB, 500u, 0x2468u);
            std::vector<std::uint32_t> got_b(128);
            std::memcpy(got_b.data(), out_buf.ptr, 512);
            t4_pack_b_ok = (got_b == exp_b);
          }
        }
      }
    }
  }

  for (auto& b : subbufs) destroy_mapped_buf(vk, b);
  destroy_mapped_buf(vk, out_buf);
  vk.cleanup();

  std::error_code ec;
  fs::remove_all(tmp, ec);

  const bool all_passed = t1_blocked && t1_post_wait_ok && t1_checksum_a_ok &&
                          t1_checksum_reload_ok && t2_multi_range_ok && t3_admit_ok &&
                          t3_reject_ok && t4_cancel_ok && t4_switch_blocked &&
                          t4_switch_after_ok && t4_pack_b_ok;

  std::ostringstream os;
  os << "{\n";
  os << "  \"passed\": " << (all_passed ? "true" : "false") << ",\n";
  os << "  \"device_name\": \"" << vk.props2.properties.deviceName << "\",\n";
  os << "  \"max_storage_buffer_range\": " << vk.props2.properties.limits.maxStorageBufferRange << ",\n";
  os << "  \"non_coherent_atom_size\": " << vk.props2.properties.limits.nonCoherentAtomSize << ",\n";
  os << "  \"ext_memory_budget\": " << (vk.budget_ext_present ? "true" : "false") << ",\n";
  os << "  \"timeline_semaphore_supported\": " << (vk.timeline_sem_supported ? "true" : "false") << ",\n";
  os << "  \"mem_available_bytes\": " << obs.mem_available_bytes << ",\n";
  os << "  \"checks\": {\n";
  os << "    \"t1_timeline_during_dispatch\": " << t1_sem_during << ",\n";
  os << "    \"t1_blocked_while_inflight\": " << (t1_blocked ? "true" : "false") << ",\n";
  os << "    \"t1_post_wait_recycle_ok\": " << (t1_post_wait_ok ? "true" : "false") << ",\n";
  os << "    \"t1_checksum_pack_a_ok\": " << (t1_checksum_a_ok ? "true" : "false") << ",\n";
  os << "    \"t1_checksum_reload_ok\": " << (t1_checksum_reload_ok ? "true" : "false") << ",\n";
  os << "    \"t2_multi_range_192mib_under_128mib_ok\": " << (t2_multi_range_ok ? "true" : "false") << ",\n";
  os << "    \"t3_heap_budget_admit_ok\": " << (t3_admit_ok ? "true" : "false") << ",\n";
  os << "    \"t3_heap_budget_reject_ok\": " << (t3_reject_ok ? "true" : "false") << ",\n";
  os << "    \"t4_delayed_io_cancel_join_ok\": " << (t4_cancel_ok ? "true" : "false") << ",\n";
  os << "    \"t4_switch_blocked_while_gpu_busy\": " << (t4_switch_blocked ? "true" : "false") << ",\n";
  os << "    \"t4_switch_after_wait_ok\": " << (t4_switch_after_ok ? "true" : "false") << ",\n";
  os << "    \"t4_pack_b_checksum_ok\": " << (t4_pack_b_ok ? "true" : "false") << "\n";
  os << "  }\n";
  os << "}\n";

  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    ofs << os.str();
  }
  std::cout << os.str();
  return all_passed ? 0 : 1;
}
