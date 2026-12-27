#include <cstring>
#include <vector>
#include <string>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <sstream>

#include <nccl.h>
#include <nccl_device/core.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

#include "api.hpp"
#include "../../runtime/jit.hpp"
#include "../../utils/system.hpp"


namespace deep_ep::comm {

pybind11::bytearray get_local_unique_id() {
    ncclUniqueId unique_id;
    NCCL_CHECK(ncclGetUniqueId(&unique_id));
    std::vector<char> result(sizeof(ncclUniqueId));
    std::memcpy(result.data(), &unique_id, sizeof(ncclUniqueId));
    return {result.data(), result.size()};
}

int64_t create_nccl_comm(const pybind11::bytearray& root_unique_id_bytes,
                         const int& num_ranks, const int& rank_idx) {
    // Copy unique ID
    ncclUniqueId root_unique_id;
    const auto root_unique_id_str = root_unique_id_bytes.cast<std::string>();
    std::memcpy(&root_unique_id, root_unique_id_str.c_str(), sizeof(ncclUniqueId));

    // Init
    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, num_ranks, root_unique_id, rank_idx));
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("New NCCL host communicator created (%d/%d)\n", rank_idx, num_ranks);
    return reinterpret_cast<int64_t>(comm);
}

void destroy_nccl_comm(const int64_t& nccl_comm) {
    NCCL_CHECK(ncclCommAbort(reinterpret_cast<ncclComm_t>(nccl_comm)));
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("NCCL host communicator aborted\n");
}

std::tuple<int, int> get_physical_domain_size(const int64_t& nccl_comm) {
    const auto comm = reinterpret_cast<ncclComm_t>(nccl_comm);
    const int num_ranks = ncclTeamWorld(comm).nRanks, num_nvl_ranks = ncclTeamLsa(comm).nRanks;
    EP_HOST_ASSERT(num_ranks % num_nvl_ranks == 0);
    return {num_ranks / num_nvl_ranks, num_nvl_ranks};
}

std::tuple<int, int> get_logical_domain_size(const int64_t& nccl_comm, const bool& allow_hybrid_mode) {
    const auto [num_rdma_ranks, num_nvl_ranks] = get_physical_domain_size(nccl_comm);
    return {allow_hybrid_mode ? num_rdma_ranks : 1,
            allow_hybrid_mode ? num_nvl_ranks : num_rdma_ranks * num_nvl_ranks};
}

std::tuple<int, int> get_gin_min_stride(const int64_t& nccl_comm) {
    const auto comm = reinterpret_cast<ncclComm_t>(nccl_comm);
    const int num_ranks = ncclTeamWorld(comm).nRanks;

    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    EP_HOST_ASSERT(num_ranks % props.ginMinStride == 0);
    return {props.ginMinStride, num_ranks / props.ginMinStride};
}

Context::Context(const int64_t& nccl_comm, const symmetric::shared_comm_t& shared_comm,
                 const int& num_ranks, const int& rank_idx,
                 const int64_t& num_workspace_bytes,
                 const int64_t& num_gpu_buffer_bytes,
                 const int64_t& num_rdma_storage_bytes,
                 const bool& use_cpu_rdma_storage,
                 const bool& allow_hybrid_mode,
                 const std::optional<int>& sl_idx, const int& num_allocated_qps, const int& qp_depth,
                 const int& num_cpu_timeout_secs, const int& num_gpu_timeout_secs,
                 const bool& enable_lsa_multimem,
                 const std::shared_ptr<Context>& main_context):
    rank_idx(rank_idx), num_ranks(num_ranks),
    gin_min_stride(1),
    num_allocated_qps(num_allocated_qps),
    num_cpu_timeout_secs(num_cpu_timeout_secs),
    num_workspace_bytes(num_workspace_bytes),
    num_gpu_buffer_bytes(num_gpu_buffer_bytes),
    num_rdma_storage_bytes(num_rdma_storage_bytes),
    use_cpu_rdma_storage(use_cpu_rdma_storage) {
    EP_HOST_ASSERT(num_ranks > 0 and num_ranks <= kNumMaxRanks);
    EP_HOST_ASSERT(num_allocated_qps > 0 and num_allocated_qps <= kNumMaxQPs);
    EP_HOST_ASSERT(num_workspace_bytes > 0 and num_workspace_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_gpu_buffer_bytes > 0 and num_gpu_buffer_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_rdma_storage_bytes >= 0 and num_rdma_storage_bytes % kNumAllocationAlignmentBytes == 0);

    num_gpu_timeout_cycles = static_cast<int64_t>(num_gpu_timeout_secs) * jit->device.get_clock_rate();
    int nccl_runtime_version;
    NCCL_CHECK(ncclGetVersion(&nccl_runtime_version));
    if (get_env("EP_BUFFER_DEBUG", 0)) {
        printf("DeepEP initialized with NCCL version: %d.%d.%d (loaded library)\n",
               nccl_runtime_version / 10000, (nccl_runtime_version % 10000) / 100, nccl_runtime_version % 100);
    }

    // Reuse the NCCL communicator
    comm = reinterpret_cast<ncclComm_t>(nccl_comm);

    // Print number of allocated QPs
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("EP NCCL device communicator has %d allocated QPs\n", num_allocated_qps);

    // Query props
    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    EP_HOST_ASSERT((not enable_lsa_multimem or props.multimemSupport) and
                   "NCCL multimem is unavailable");

    // Initialize NCCL device communicator
    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaMultimem = enable_lsa_multimem;
    const bool disable_gin = get_env("EP_DISABLE_GIN", 0) != 0;
    if (num_rdma_storage_bytes > 0) {
        // Engram registers NCCL_WIN_GIN_ONLY windows even for GPU storage on a single node.
        EP_HOST_ASSERT(not disable_gin and "Engram RDMA storage requires GIN. Unset EP_DISABLE_GIN.");
    }
    if (not disable_gin) {
        const auto gin_type = allow_hybrid_mode ? props.railedGinType : props.ginType;
        if (num_rdma_storage_bytes > 0 and gin_type == NCCL_GIN_TYPE_NONE)
            EP_HOST_UNREACHABLE("Engram requires NCCL GIN even on a single NVLink node. "
                                "Check RDMA device access and GDAKI support for this communicator.");
        EP_HOST_ASSERT(
            gin_type != NCCL_GIN_TYPE_NONE and
            "NCCL GIN is unavailable. This is usually due to a network configuration issue, "
            "such as `allow_hybrid_mode=0` (disable direct RDMA kernels) in multi-plane network.");
        EP_HOST_ASSERT(
            static_cast<int>(gin_type) >= 0 and static_cast<int>(gin_type) < NCCL_GIN_MAX_TYPES and
            props.ginSupport[gin_type] and
            "Selected NCCL GIN backend is unavailable for this communicator.");

        gin_min_stride = props.ginMinStride;
        reqs.ginType = gin_type;
        // Propagate the runtime-selected GIN backend to DeepJIT for single-backend kernel specialization.
        set_jit_gin_type(gin_type);
        reqs.ginContextCount = num_allocated_qps;
        reqs.ginExclusiveContexts = true;
        reqs.ginQueueDepth = qp_depth > 0 ? qp_depth : kDefaultQPDepth;

        // Customized RDMA barrier needs extra signals
        reqs.ginSignalCount = num_ranks + 2 * 2;
        if (allow_hybrid_mode and num_rdma_storage_bytes > 0) {
            reqs.ginCustomStride = gin_min_stride;
            reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
        } else {
            reqs.ginConnectionType = allow_hybrid_mode ? NCCL_GIN_CONNECTION_RAIL : NCCL_GIN_CONNECTION_FULL;
        }

        // SL index
        if (std::getenv("EP_DEFAULT_RDMA_SL") != nullptr)
            reqs.ginTrafficClass = get_env<int>("EP_DEFAULT_RDMA_SL");
        if (sl_idx.has_value())
            reqs.ginTrafficClass = sl_idx.value();
        if (std::getenv("EP_OVERRIDE_RDMA_SL") != nullptr)
            reqs.ginTrafficClass = get_env<int>("EP_OVERRIDE_RDMA_SL");
    }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    reqs.useRuntimeVersion = true;
    dev_comm.ptr = malloc(props.devCommRuntimeVersionSize);
#else
    EP_HOST_ASSERT(NCCL_VERSION_CODE == nccl_runtime_version and "Prior to NCCL 2.31, NCCL compile-time and runtime versions must be the same. Please re-compile DeepEP.");
    dev_comm.ptr = malloc(sizeof(ncclDevComm_t));
#endif
    EP_HOST_ASSERT(dev_comm.ptr != nullptr);
    NCCL_CHECK(ncclDevCommCreate(comm, &reqs, static_cast<ncclDevComm_t*>(dev_comm.ptr)));

    // Now we know the NVLink domain size
    ncclTeam_t lsaTeam = ncclTeamLsa(comm);
    num_nvl_ranks = lsaTeam.nRanks, nvl_rank_idx = lsaTeam.rank;
    num_rdma_ranks = num_ranks / num_nvl_ranks, rdma_rank_idx = rank_idx / num_nvl_ranks;
    EP_HOST_ASSERT(num_rdma_ranks <= kNumMaxRDMARanks and num_nvl_ranks <= kNumMaxNVLRanks);
    EP_HOST_ASSERT(num_ranks % num_nvl_ranks == 0 and nvl_rank_idx == rank_idx % num_nvl_ranks);
    EP_HOST_ASSERT(rank_idx == rdma_rank_idx * num_nvl_ranks + nvl_rank_idx);

    // Calculate scaleout/up domain size
    if (allow_hybrid_mode) {
        num_scaleout_ranks = num_rdma_ranks, num_scaleup_ranks = num_nvl_ranks;
        scaleout_rank_idx = rdma_rank_idx, scaleup_rank_idx = nvl_rank_idx;
    } else {
        num_scaleout_ranks = 1, num_scaleup_ranks = num_ranks;
        scaleout_rank_idx = 0, scaleup_rank_idx = rank_idx;
    }
    EP_HOST_ASSERT(num_scaleout_ranks <= kNumMaxScaleoutRanks and num_scaleup_ranks <= kNumMaxScaleupRanks);
    is_scaleup_nvlink = num_scaleup_ranks == num_nvl_ranks;

    if (main_context == nullptr) {
        signal_memory = symmetric::alloc(num_workspace_bytes, 0, false);
        data_memory = symmetric::alloc(
            num_gpu_buffer_bytes, num_rdma_storage_bytes,
            use_cpu_rdma_storage,
            allow_hybrid_mode, gin_min_stride, rank_idx / gin_min_stride,
            shared_comm);
    } else {
        signal_memory = main_context->signal_memory;
        data_memory = main_context->data_memory;
    }

    // Register the strict-ordering signal window and relaxed-ordering data window
    // NOTES: `ncclCommWindowRegister` is collective: it internally calls bootstrapBarrier
    // across all ranks, so no explicit barrier is needed after this call.
    NCCL_CHECK(ncclCommWindowRegister(comm, signal_memory->ptr, signal_memory->num_sym_bytes, &signal_window, NCCL_WIN_STRICT_ORDERING));
    NCCL_CHECK(ncclCommWindowRegister(comm, data_memory->ptr, data_memory->num_sym_bytes, &data_window, NCCL_WIN_DEFAULT));
    NCCL_CHECK(ncclGetLsaDevicePointer(signal_window, 0, nvl_rank_idx, &workspace));
    NCCL_CHECK(ncclGetLsaDevicePointer(data_window, 0, nvl_rank_idx, &buffer));
    if (enable_lsa_multimem)
        NCCL_CHECK(ncclGetLsaMultimemDevicePointer(data_window, 0, &buffer_multimem));
    if (main_context == nullptr)
        CUDA_RUNTIME_CHECK(cudaMemset(workspace, 0, num_workspace_bytes));

    if (num_rdma_storage_bytes > 0) {
        auto* storage_base_ptr = math::advance_ptr(data_memory->ptr, data_memory->num_sym_bytes);
        local_rdma_storage_ptr = math::advance_ptr(storage_base_ptr, (rank_idx % gin_min_stride) * num_rdma_storage_bytes);

        rdma_storage_windows.resize(gin_min_stride, nullptr);
        for (int i = 0; i < gin_min_stride; ++ i) {
            auto* storage_ptr = math::advance_ptr(storage_base_ptr, i * num_rdma_storage_bytes);
            NCCL_CHECK(ncclCommWindowRegister(
                comm, storage_ptr, num_rdma_storage_bytes,
                &rdma_storage_windows[i], NCCL_WIN_GIN_ONLY));
        }

        CUDA_RUNTIME_CHECK(cudaMalloc(reinterpret_cast<void**>(&rdma_storage_windows_gpu), sizeof(ncclWindow_t) * gin_min_stride));
        CUDA_RUNTIME_CHECK(cudaMemcpy(
            rdma_storage_windows_gpu, rdma_storage_windows.data(),
            sizeof(ncclWindow_t) * gin_min_stride, cudaMemcpyHostToDevice));
    }
}

void* Context::get_sym_ptr(void* ptr, const int& dst_nvl_rank_idx) const {
    EP_HOST_ASSERT(dst_nvl_rank_idx >= 0 and dst_nvl_rank_idx < num_nvl_ranks);
    void* dst_ptr = nullptr;
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    const auto workspace_addr = reinterpret_cast<uintptr_t>(workspace);
    if (addr >= workspace_addr and addr < workspace_addr + static_cast<uintptr_t>(num_workspace_bytes)) {
        NCCL_CHECK(ncclGetLsaDevicePointer(signal_window, addr - workspace_addr, dst_nvl_rank_idx, &dst_ptr));
        return dst_ptr;
    }
    const auto buffer_addr = reinterpret_cast<uintptr_t>(buffer);
    EP_HOST_ASSERT(addr >= buffer_addr and addr < buffer_addr + static_cast<uintptr_t>(num_gpu_buffer_bytes));
    NCCL_CHECK(ncclGetLsaDevicePointer(data_window, addr - buffer_addr, dst_nvl_rank_idx, &dst_ptr));
    return dst_ptr;
}

std::tuple<int, int> Context::get_physical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_rdma_ranks, num_nvl_ranks};
}

std::tuple<int, int> Context::get_logical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_scaleout_ranks, num_scaleup_ranks};
}

void Context::resize(const int64_t& num_gpu_buffer_bytes,
                     const int64_t& num_rdma_storage_bytes,
                     const bool& allow_hybrid_mode,
                     const std::vector<int64_t>& old_buffer_bytes,
                     const std::vector<int64_t>& new_buffer_bytes) {
    EP_HOST_ASSERT(not finalized);
    EP_HOST_ASSERT(num_gpu_buffer_bytes > 0 and num_gpu_buffer_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(this->num_rdma_storage_bytes == 0 and num_rdma_storage_bytes == 0 and "Resizing RDMA storage is not supported");
    EP_HOST_ASSERT(old_buffer_bytes.size() == new_buffer_bytes.size());
    EP_HOST_ASSERT(data_memory.use_count() == 1 and "Resizing shared symmetric memory is not supported");

    auto new_data_memory = symmetric::alloc(
        num_gpu_buffer_bytes, num_rdma_storage_bytes,
        use_cpu_rdma_storage,
        allow_hybrid_mode, gin_min_stride, rank_idx / gin_min_stride,
        symmetric::shared_comm_t{});

    // Copy old buffer contents to new buffer (signal workspace stays in its own allocation)
    int64_t old_offset = 0, new_offset = 0;
    for (size_t i = 0; i < old_buffer_bytes.size(); ++ i) {
        if (old_buffer_bytes[i] > 0 and new_buffer_bytes[i] > 0) {
            CUDA_RUNTIME_CHECK(cudaMemcpy(
                math::advance_ptr(new_data_memory->ptr, new_offset),
                math::advance_ptr(data_memory->ptr, old_offset),
                std::min(old_buffer_bytes[i], new_buffer_bytes[i]), cudaMemcpyDeviceToDevice));
        }
        old_offset += old_buffer_bytes[i];
        new_offset += new_buffer_bytes[i];
    }

    CUDA_RUNTIME_CHECK(cudaDeviceSynchronize());

    // Register new data window and deregister old window
    ncclWindow_t new_data_window;
    void* new_buffer = nullptr;
    NCCL_CHECK(ncclCommWindowRegister(
        comm, new_data_memory->ptr, new_data_memory->num_sym_bytes,
        &new_data_window, NCCL_WIN_DEFAULT));
    NCCL_CHECK(ncclGetLsaDevicePointer(new_data_window, 0, nvl_rank_idx, &new_buffer));
    void* new_buffer_multimem = nullptr;
    if (buffer_multimem != nullptr)
        NCCL_CHECK(ncclGetLsaMultimemDevicePointer(new_data_window, 0, &new_buffer_multimem));

    NCCL_CHECK(ncclCommWindowDeregister(comm, data_window));
    this->num_gpu_buffer_bytes = num_gpu_buffer_bytes;
    this->num_rdma_storage_bytes = num_rdma_storage_bytes;
    data_memory = new_data_memory;
    data_window = new_data_window;
    buffer = new_buffer;
    buffer_multimem = new_buffer_multimem;
}

void Context::finalize() {
    EP_HOST_ASSERT(not finalized);
    if (rdma_storage_windows_gpu != nullptr) {
        CUDA_RUNTIME_CHECK(cudaFree(rdma_storage_windows_gpu));
        rdma_storage_windows_gpu = nullptr;
    }
    for (const auto storage_window: rdma_storage_windows)
        NCCL_CHECK(ncclCommWindowDeregister(comm, storage_window));
    rdma_storage_windows.clear();
    local_rdma_storage_ptr = nullptr;

    // Deregister windows
    NCCL_CHECK(ncclCommWindowDeregister(comm, data_window));
    data_memory.reset();
    NCCL_CHECK(ncclCommWindowDeregister(comm, signal_window));
    signal_memory.reset();

    // Barrier can no longer be used
    barrier_signals = nullptr;

    // Destroy device communicator
    NCCL_CHECK(ncclDevCommDestroy(comm, static_cast<ncclDevComm_t*>(dev_comm.ptr)));
    free(dev_comm.ptr);
    finalized = true;
}

}  // namespace deep_ep::comm
