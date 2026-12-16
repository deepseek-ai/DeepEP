#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nccl_device/core.h>
#include <deep_ep/common/compiled.cuh>
#include <deep_jit/backend/cuda/backend.hpp>
#include <deep_jit/python_api.hpp>

#include "../utils/system.hpp"

namespace deep_ep {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>> jit(nullptr);
inline ncclGinType_t jit_gin_type = NCCL_GIN_TYPE_NONE;

inline void apply_gin_nvcc_flags(std::vector<std::string>& nvcc_flags, const ncclGinType_t& gin_type) {
    const auto active_gin_type = gin_type == NCCL_GIN_TYPE_NONE ? NCCL_GIN_TYPE_GDAKI : gin_type;
    std::erase_if(nvcc_flags, [](const std::string& flag) {
        return flag.starts_with("-DNCCL_GIN_") and flag.find("_ENABLE=") != std::string::npos;
    });
    nvcc_flags.emplace_back("-DNCCL_GIN_GDAKI_ENABLE=" + std::to_string(active_gin_type == NCCL_GIN_TYPE_GDAKI));
    nvcc_flags.emplace_back("-DNCCL_GIN_PROXY_ENABLE=" + std::to_string(active_gin_type == NCCL_GIN_TYPE_PROXY));
    nvcc_flags.emplace_back("-DNCCL_GIN_GPI_ENABLE=" + std::to_string(active_gin_type == NCCL_GIN_TYPE_GPI));
    nvcc_flags.emplace_back("-DNCCL_GIN_EFA_GDA_ENABLE=" + std::to_string(active_gin_type == NCCL_GIN_TYPE_EFA_GDA));
}

inline void set_jit_gin_type(const ncclGinType_t& gin_type) {
    switch (gin_type) {
        case NCCL_GIN_TYPE_GDAKI:
        case NCCL_GIN_TYPE_PROXY:
        case NCCL_GIN_TYPE_GPI:
        case NCCL_GIN_TYPE_EFA_GDA:
            break;
        default:
            EP_HOST_ASSERT(false and "Unsupported NCCL GIN backend type for DeepEP JIT compilation.");
    }
    if (jit_gin_type != NCCL_GIN_TYPE_NONE) {
        EP_HOST_ASSERT(jit_gin_type == gin_type and "All GIN-enabled DeepEP contexts must use the same GIN backend.");
        return;
    }
    jit_gin_type = gin_type;
    apply_gin_nvcc_flags(*jit->default_compiler_options.nvcc_flags, gin_type);
}

inline void init_jit(const std::string& library_root_path, const std::string& nccl_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto library_include_dir = library_root / "include";
    const auto nccl_include_dir = std::filesystem::absolute(
        std::filesystem::path(nccl_root_path) / "include");
    const auto config = deep_jit::Config(
        library_root,
        "EP",
        {},
        {library_include_dir},
        {"deep_ep/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([config, nccl_include_dir] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(config);

        // Keep the NCCL include path in compiler options so it participates in the cache key.
        // DeepEP's own include path stays path-independent because its contents are tracked by the parser.
        auto& nvcc_flags = *runtime->default_compiler_options.nvcc_flags;
        nvcc_flags.emplace_back("--diag-suppress=39,161,174,177,186,940,3012");
        nvcc_flags.emplace_back("--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
        nvcc_flags.emplace_back("-I" + nccl_include_dir.string());
        nvcc_flags.emplace_back("-DEP_NUM_TOPK_IDX_BITS=" + std::to_string(EP_NUM_TOPK_IDX_BITS));
        if (get_env<int>("EP_GIN_GDAKI_DEBUG", 0))
            nvcc_flags.emplace_back("-DNCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG=1");
        apply_gin_nvcc_flags(nvcc_flags, jit_gin_type);
        return runtime;
    });
}

inline void register_apis(pybind11::module_& module) {
    deep_jit::register_python_api(module, jit);
    module.def("init_jit", &init_jit);
}

}  // namespace deep_ep
