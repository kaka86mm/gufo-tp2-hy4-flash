#include "src/core/diagnostics/system_inventory.h"

#include <cctype>
#include <iomanip>
#include <sstream>

#include "src/core/platform/os_info.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::diagnostics {

namespace {

std::string EscapeJsonStr(std::string_view str) {
  std::ostringstream oss;
  for (const char ch : str) {
    if (ch == '"') {
      oss << "\\\"";
    } else if (ch == '\\') {
      oss << "\\\\";
    } else if (ch == '\n') {
      oss << "\\n";
    } else if (ch == '\t') {
      oss << "\\t";
    } else {
      oss << ch;
    }
  }
  return oss.str();
}

}  // namespace

SystemInventory CollectSystemInventory(const LinuxSysfs& sysfs) {
  SystemInventory inv;

  inv.toolchain.os_name = platform::HostOsName();
  std::string os_id = inv.toolchain.os_name;
  for (char& ch : os_id) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const bool linux_host = os_id == "linux";

  // 1. CPU: /proc/cpuinfo on Linux, the OS processor query elsewhere.
  if (const auto cpu_opt = sysfs.QueryCpuInfo()) {
    inv.cpu.model_name = cpu_opt->model_name;
    inv.cpu.vendor = cpu_opt->vendor_id;
    inv.cpu.architecture = cpu_opt->architecture;
    inv.cpu.logical_cores = cpu_opt->logical_cores;
    inv.cpu.physical_cores = cpu_opt->physical_cores;
    inv.cpu.numa_nodes = cpu_opt->numa_nodes;
  } else if (const auto host_cpu = platform::QueryHostCpu();
             host_cpu && !linux_host) {
    inv.cpu.model_name = host_cpu->model_name.empty()
                             ? "unavailable (processor name not reported)"
                             : host_cpu->model_name;
    inv.cpu.vendor = host_cpu->vendor;
    inv.cpu.logical_cores = host_cpu->logical_cores;
    inv.cpu.physical_cores = host_cpu->physical_cores;
    inv.cpu.source = "OS processor query";
  } else {
    inv.cpu.model_name = "unavailable (could not read /proc/cpuinfo)";
  }
  inv.toolchain.target_platform = inv.cpu.architecture + "-" + os_id;

  // 2. Memory: /proc/meminfo on Linux, the OS memory status elsewhere.
  if (const auto mem_opt = sysfs.QueryMemInfo()) {
    inv.memory.total_bytes = mem_opt->total_bytes;
    inv.memory.available_bytes = mem_opt->available_bytes;
    inv.memory.free_bytes = mem_opt->free_bytes;
    inv.memory.is_unified = mem_opt->is_unified_memory;
  } else if (const auto host_mem = platform::QueryHostMemory();
             host_mem && !linux_host) {
    inv.memory.total_bytes = host_mem->total_bytes;
    inv.memory.available_bytes = host_mem->available_bytes;
    inv.memory.free_bytes = host_mem->available_bytes;
    inv.memory.source = "OS memory status";
  }

  // 3. Linux Kernel & Driver Inventory
  if (const auto uname_opt = sysfs.QueryUname()) {
    inv.toolchain.kernel_release = uname_opt->release;
  } else {
    inv.toolchain.kernel_release = "unknown";
  }

#if defined(GUFO_ROCM_VERSION)
  // The ROCm release Gufo was built against, from rocm-core.
  inv.toolchain.rocm_version = GUFO_ROCM_VERSION;
#endif

  // 4. GPU (Sysfs + HIP query). Without DRM sysfs (Windows) only HIP
  // describes the device.
  const auto gpus = sysfs.QueryDrmGpuDevices();
  if (gpus.empty() && !linux_host) {
    inv.gpu.driver_name = "AMD display driver";
    inv.gpu.pci_id = "unavailable";
    inv.gpu.power_mode = "unavailable";
    inv.gpu.source = "HIP";
  }
  // On an AMD desktop/workstation the CPU's integrated GPU can own DRM
  // `card0` while the accelerator is `card1`: a Ryzen 7000/9000 host reports
  // `gfx1036` first and the R9700 (`1002:7550`/`1002:7551`) second. Report the
  // first supported device, preferring discrete Navi 48 when both are
  // supported, and fall back to index 0 when none matches.
  std::size_t selected_drm_idx = 0;
  bool have_supported = false;
  if (!gpus.empty()) {
    const auto is_supported = [](const std::string& pci_id) {
      return pci_id.find("1002:1586") != std::string::npos ||
             pci_id.find("1002:1587") != std::string::npos ||
             pci_id.find("1002:1588") != std::string::npos ||
             pci_id.find("1002:7550") != std::string::npos ||
             pci_id.find("1002:7551") != std::string::npos;
    };
    const auto is_navi48 = [](const std::string& pci_id) {
      return pci_id.find("1002:7550") != std::string::npos ||
             pci_id.find("1002:7551") != std::string::npos;
    };
    for (std::size_t i = 0; i < gpus.size(); ++i) {
      if (!is_supported(gpus[i].pci_id)) continue;
      if (!have_supported || is_navi48(gpus[i].pci_id)) {
        selected_drm_idx = i;
        have_supported = true;
      }
      if (is_navi48(gpus[i].pci_id)) break;
    }
    const auto& primary_gpu = gpus[selected_drm_idx];
    inv.gpu.driver_name =
        primary_gpu.driver.empty() ? "amdgpu" : primary_gpu.driver;
    inv.gpu.pci_id = primary_gpu.pci_id;
    inv.gpu.pci_slot = primary_gpu.pci_slot;
    inv.gpu.power_mode = primary_gpu.power_mode;
    inv.gpu.temperatures = primary_gpu.hwmon_sensors;
    if (primary_gpu.compute_units != 0)
      inv.gpu.compute_units = primary_gpu.compute_units;

    const std::string_view pci_view = primary_gpu.pci_id;
    if (pci_view.find("1002:1586") != std::string_view::npos ||
        pci_view.find("1002:1587") != std::string_view::npos ||
        pci_view.find("1002:1588") != std::string_view::npos) {
      inv.gpu.architecture = "gfx1151";
      inv.gpu.availability = "available";
    } else if (pci_view.find("1002:7550") != std::string_view::npos ||
               pci_view.find("1002:7551") != std::string_view::npos) {
      // Navi 48: Radeon AI PRO R9700 and its sibling device IDs.
      inv.gpu.architecture = "gfx1201";
      inv.gpu.availability = "available";
    } else {
      inv.gpu.architecture = primary_gpu.pci_id;
      inv.gpu.availability = "unsupported GPU (" + primary_gpu.pci_id + ")";
    }
  }

#if defined(ENGINE_ENABLE_HIP)
  int dev_count = 0;
  const hipError_t err = hipGetDeviceCount(&dev_count);
  if (err == hipSuccess && dev_count > 0) {
    // HIP device 0 is not necessarily the accelerator either: it is the
    // integrated GPU on a Ryzen desktop. Pick the first device whose
    // architecture the kernel tree supports and fall back to device 0.
    int selected = 0;
    hipDeviceProp_t prop{};
    bool found = false;
    for (int d = 0; d < dev_count; ++d) {
      hipDeviceProp_t cand{};
      if (hipGetDeviceProperties(&cand, d) != hipSuccess) {
        (void)hipGetLastError();
        continue;
      }
      const std::string_view arch(cand.gcnArchName);
      if (arch.find("gfx1201") != std::string_view::npos ||
          arch.find("gfx1151") != std::string_view::npos) {
        selected = d;
        prop = cand;
        found = true;
        break;
      }
    }
    bool have_prop = found;
    if (!found) {
      if (hipGetDeviceProperties(&prop, selected) == hipSuccess) {
        have_prop = true;
      } else {
        (void)hipGetLastError();
        prop = hipDeviceProp_t{};
      }
    }
    if (have_prop) {
      inv.gpu.name = prop.name;
      inv.gpu.raw_arch_name = prop.gcnArchName;
      inv.gpu.total_memory_bytes = prop.totalGlobalMem;
      // multiProcessorCount counts WGPs (two CUs each) when HIP runs in WGP
      // mode, the RDNA default; prefer the KFD CU count rocminfo reports.
      if (gpus.empty() || gpus[selected_drm_idx].compute_units == 0) {
        inv.gpu.compute_units =
            static_cast<std::uint32_t>(prop.multiProcessorCount);
      }

      // Normalize the architecture to a name the kernel tree knows.
      const std::string_view raw_view(prop.gcnArchName);
      if (raw_view.find("gfx1151") != std::string_view::npos) {
        inv.gpu.architecture = "gfx1151";
        inv.gpu.availability = "available";
      } else if (raw_view.find("gfx1201") != std::string_view::npos) {
        inv.gpu.architecture = "gfx1201";
        inv.gpu.availability = "available";
      } else {
        inv.gpu.architecture = prop.gcnArchName;
        inv.gpu.availability = "unsupported architecture";
      }

      // A discrete GPU has its own VRAM: HIP reports integrated == 0 there
      // while the APU reports 1. /proc/meminfo only describes the CPU's
      // DRAM, so on a discrete device the unified-memory statement in the
      // inventory would be wrong.
      inv.memory.is_unified = prop.integrated != 0;
      if (!inv.memory.is_unified &&
          (inv.memory.memory_type.empty() ||
           inv.memory.memory_type.find("Unified") !=
               std::string::npos)) {
        inv.memory.memory_type = "GDDR6 (Dedicated VRAM)";
      }
    }
  } else {
    inv.gpu.availability =
        "unavailable (" + std::string(hipGetErrorName(err)) + ")";
  }
#else
  inv.gpu.availability = "uncompiled (ENGINE_ENABLE_HIP=OFF)";
#endif

  if (!linux_host) {
    // No amdgpu module to inspect: the display driver is loaded when HIP
    // enumerates the device.
    inv.toolchain.amdgpu_status =
        inv.gpu.availability == "available" ? "loaded" : "unavailable";
    inv.toolchain.source = "HIP runtime";
  }

  return inv;
}

std::string SystemInventory::ToJson() const {
  std::ostringstream oss;
  oss << "{\n";

  // CPU
  oss << "  \"cpu\": {\n";
  oss << "    \"modelName\": \"" << EscapeJsonStr(cpu.model_name) << "\",\n";
  oss << "    \"vendor\": \"" << EscapeJsonStr(cpu.vendor) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(cpu.architecture)
      << "\",\n";
  oss << "    \"logicalCores\": " << cpu.logical_cores << ",\n";
  oss << "    \"physicalCores\": " << cpu.physical_cores << ",\n";
  oss << "    \"numaNodes\": " << cpu.numa_nodes << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(cpu.source) << "\"\n";
  oss << "  },\n";

  // Memory
  oss << "  \"memory\": {\n";
  oss << "    \"totalBytes\": " << memory.total_bytes << ",\n";
  oss << "    \"availableBytes\": " << memory.available_bytes << ",\n";
  oss << "    \"freeBytes\": " << memory.free_bytes << ",\n";
  oss << "    \"memoryType\": \"" << EscapeJsonStr(memory.memory_type)
      << "\",\n";
  oss << "    \"isUnified\": " << (memory.is_unified ? "true" : "false")
      << ",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(memory.source) << "\"\n";
  oss << "  },\n";

  // GPU
  oss << "  \"gpu\": {\n";
  oss << "    \"name\": \"" << EscapeJsonStr(gpu.name) << "\",\n";
  oss << "    \"architecture\": \"" << EscapeJsonStr(gpu.architecture)
      << "\",\n";
  oss << "    \"rawArchName\": \"" << EscapeJsonStr(gpu.raw_arch_name)
      << "\",\n";
  oss << "    \"computeUnits\": " << gpu.compute_units << ",\n";
  oss << "    \"totalMemoryBytes\": " << gpu.total_memory_bytes << ",\n";
  oss << "    \"driverName\": \"" << EscapeJsonStr(gpu.driver_name) << "\",\n";
  oss << "    \"pciId\": \"" << EscapeJsonStr(gpu.pci_id) << "\",\n";
  oss << "    \"pciSlot\": \"" << EscapeJsonStr(gpu.pci_slot) << "\",\n";
  oss << "    \"powerMode\": \"" << EscapeJsonStr(gpu.power_mode) << "\",\n";
  oss << "    \"clockState\": \"" << EscapeJsonStr(gpu.clock_state) << "\",\n";
  oss << "    \"availability\": \"" << EscapeJsonStr(gpu.availability)
      << "\",\n";
  oss << "    \"temperatures\": {";
  if (!gpu.temperatures.empty()) {
    oss << "\n";
    std::size_t idx = 0;
    for (const auto& [k, v] : gpu.temperatures) {
      oss << "      \"" << EscapeJsonStr(k) << "\": \"" << EscapeJsonStr(v)
          << "\"";
      if (++idx < gpu.temperatures.size()) {
        oss << ",";
      }
      oss << "\n";
    }
    oss << "    },\n";
  } else {
    oss << "},\n";
  }
  oss << "    \"source\": \"" << EscapeJsonStr(gpu.source) << "\"\n";
  oss << "  },\n";

  // Toolchain & Drivers
  oss << "  \"toolchain\": {\n";
  oss << "    \"kernelRelease\": \"" << EscapeJsonStr(toolchain.kernel_release)
      << "\",\n";
  oss << "    \"amdgpuStatus\": \"" << EscapeJsonStr(toolchain.amdgpu_status)
      << "\",\n";
  oss << "    \"rocmVersion\": \"" << EscapeJsonStr(toolchain.rocm_version)
      << "\",\n";
  oss << "    \"cxxCompiler\": \"" << EscapeJsonStr(toolchain.cxx_compiler)
      << "\",\n";
  oss << "    \"cppStandard\": \"" << EscapeJsonStr(toolchain.cpp_standard)
      << "\",\n";
  oss << "    \"source\": \"" << EscapeJsonStr(toolchain.source) << "\"\n";
  oss << "  }\n";

  oss << "}\n";
  return oss.str();
}

std::string SystemInventory::ToHuman() const {
  std::ostringstream oss;
  oss << "=== Hardware and Software Inventory ===\n\n";

  oss << "CPU Model           : " << cpu.model_name << " (" << cpu.logical_cores
      << " threads, " << cpu.architecture << ")\n";
  oss << "System Memory       : "
      << (memory.total_bytes / (1024ULL * 1024 * 1024)) << " GiB ("
      << memory.memory_type << ")\n";
  oss << "GPU Model           : " << gpu.name << " [" << gpu.architecture
      << ", " << gpu.compute_units << " CUs] (" << gpu.availability << ")\n";
  if (toolchain.os_name == "Linux") {
    oss << "Linux Kernel        : " << toolchain.kernel_release << "\n";
  } else {
    oss << "OS Release          : " << toolchain.os_name << " "
        << toolchain.kernel_release << "\n";
  }
  oss << "ROCm Version        : " << toolchain.rocm_version << "\n";

  return oss.str();
}

}  // namespace gufo::diagnostics
