// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#if defined(BASALT_HIP)
#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace basalt::core::vmm {
namespace {
// ROCm 7.2's hipMemSetAccess() walks every sub-buffer in the parent reservation's std::set<amd::Memory*>
// and fails with hipErrorInvalidValue if total_size overshoots the requested size. Backing every allocation
// in uniform granularity() pieces keeps all sub-buffers in a reservation the same size so hipMemSetAccess()
// always matches on the first entry.
struct HandleGroup {
    std::vector<hipMemGenericAllocationHandle_t> parts;
};

int current_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}

// On ROCm, hipMemcpyPeerAsync / SDMA P2P accesses require the peer GPU to also be in hipMemSetAccess(),
// otherwise SDMA0/gfxhub raises PERMISSION_FAULTS: 0x5 on VMM-backed buffers (e.g., TP2 ElasticArray).
std::vector<hipMemAccessDesc> device_access_descs(int dev) {
    std::vector<hipMemAccessDesc> desc;
    desc.push_back({{hipMemLocationTypeDevice, dev}, hipMemAccessFlagsProtReadWrite});
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        (void) hipGetLastError();
        return desc;
    }
    for (int d = 0; d < count; ++d) {
        if (d == dev) continue;
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, d, dev) != hipSuccess) {
            (void) hipGetLastError();
            continue;
        }
        if (can != 0) {
            desc.push_back({{hipMemLocationTypeDevice, d}, hipMemAccessFlagsProtReadWrite});
        }
    }
    return desc;
}

unsigned long long group_to_ull(HandleGroup* g) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(g));
}

HandleGroup* ull_to_group(unsigned long long h) {
    return reinterpret_cast<HandleGroup*>(static_cast<uintptr_t>(h));
}
}  // namespace

bool supported() {
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, current_device()) !=
        hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return supported != 0;
}

uint64_t granularity() {
    const hipMemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    constexpr uint64_t kMinGran = 2ull << 20;
    return g ? ((kMinGran + g - 1) / g) * g : 0;
}

uint64_t host_granularity() { return 0; }
uint8_t* alloc_host(uint64_t /*bytes*/, uint64_t& mapped) { mapped = 0; return nullptr; }
void free_host(uint8_t* /*ptr*/, uint64_t /*mapped*/) {}

uint8_t* reserve(uint64_t bytes) {
    const uint64_t align = granularity();
    if (align == 0) return nullptr;
    void* va = nullptr;
    if (hipMemAddressReserve(&va, static_cast<size_t>(bytes), static_cast<size_t>(align), nullptr, 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return static_cast<uint8_t*>(va);
}

void release_range(uint8_t* va, uint64_t bytes) {
    if (va != nullptr && bytes > 0) {
        if (hipMemAddressFree(va, static_cast<size_t>(bytes)) != hipSuccess) (void) hipGetLastError();
    }
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    if (va == nullptr || bytes == 0) return 0;
    const uint64_t gran = granularity();
    if (gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    const std::vector<hipMemAccessDesc> access = device_access_descs(dev);

    auto* grp = new HandleGroup();
    grp->parts.reserve(n_parts);
    const auto rollback = [&]() {
        for (size_t j = 0; j < grp->parts.size(); ++j) {
            if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, static_cast<size_t>(piece)) != hipSuccess)
                (void) hipGetLastError();
            if (hipMemRelease(grp->parts[j]) != hipSuccess) (void) hipGetLastError();
        }
        delete grp;
    };
    for (size_t i = 0; i < n_parts; ++i) {
        uint8_t* const at = va + static_cast<uint64_t>(i) * piece;
        hipMemGenericAllocationHandle_t h = nullptr;
        if (const hipError_t r = hipMemCreate(&h, static_cast<size_t>(piece), &prop, 0); r != hipSuccess) {
            if (out_of_memory) *out_of_memory = (r == hipErrorOutOfMemory || r == hipErrorMemoryAllocation);
            (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemMap(at, static_cast<size_t>(piece), 0, h, 0) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemSetAccess(at, static_cast<size_t>(piece), access.data(), access.size()) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemUnmap(at, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) {
        delete grp;
        return false;
    }
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    bool ok = true;
    for (size_t i = 0; i < n_parts; ++i) {
        if (hipMemUnmap(va + static_cast<uint64_t>(i) * piece, piece) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
        if (hipMemRelease(grp->parts[i]) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
    }
    delete grp;
    return ok;
}

unsigned long long create(uint64_t bytes) {
    if (bytes == 0) return 0;
    const uint64_t gran = granularity();
    if (gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    const hipMemAllocationProp prop = device_prop(current_device());
    auto* grp = new HandleGroup();
    grp->parts.reserve(n_parts);
    for (size_t i = 0; i < n_parts; ++i) {
        hipMemGenericAllocationHandle_t h = nullptr;
        if (hipMemCreate(&h, static_cast<size_t>(piece), &prop, 0) != hipSuccess) {
            (void) hipGetLastError();
            for (hipMemGenericAllocationHandle_t prev : grp->parts) {
                if (hipMemRelease(prev) != hipSuccess) (void) hipGetLastError();
            }
            delete grp;
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    const HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) return false;
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    const std::vector<hipMemAccessDesc> access = device_access_descs(current_device());
    for (size_t i = 0; i < n_parts; ++i) {
        uint8_t* const at = va + static_cast<uint64_t>(i) * piece;
        if (hipMemMap(at, piece, 0, grp->parts[i], 0) != hipSuccess) {
            (void) hipGetLastError();
            for (size_t j = 0; j < i; ++j) {
                if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, piece) != hipSuccess) (void) hipGetLastError();
            }
            return false;
        }
        if (hipMemSetAccess(at, piece, access.data(), access.size()) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemUnmap(at, piece) != hipSuccess) (void) hipGetLastError();
            for (size_t j = 0; j < i; ++j) {
                if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, piece) != hipSuccess) (void) hipGetLastError();
            }
            return false;
        }
    }
    return true;
}

void unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return;
    const uint64_t gran = granularity();
    const uint64_t piece = (gran > 0 && bytes % gran == 0) ? gran : bytes;
    for (uint64_t off = 0; off < bytes; off += piece) {
        if (hipMemUnmap(va + off, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
    }
}

void release(unsigned long long handle) {
    if (handle == 0) return;
    HandleGroup* grp = ull_to_group(handle);
    for (hipMemGenericAllocationHandle_t h : grp->parts) {
        if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
    }
    delete grp;
}
}  // namespace basalt::core::vmm
#else
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>

namespace basalt::core::vmm {
namespace {
struct Fns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetAttribute", x.attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.address_free) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return v;
}

int current_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    CUdevice cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return (uint64_t) g;
}

namespace {
// Separate backing allocations avoid the driver's single-allocation limit while preserving one address range.
constexpr uint64_t kHostPieceBytes = 2ull << 30;

bool host_prop(CUmemAllocationProp& prop, size_t& g) {
    const Fns& v = fns();
    int dev = 0, supported = 0, node = -1;
    CUdevice cu;
    if (!v.ok || cudaGetDevice(&dev) != cudaSuccess || v.device_get(&cu, dev) != CUDA_SUCCESS ||
        v.attribute(&supported, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) != CUDA_SUCCESS ||
        !supported || v.attribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu) != CUDA_SUCCESS) return false;
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_HOST_NUMA, node < 0 ? 0 : node};
    return v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g;
}
}

uint64_t host_granularity() {
    CUmemAllocationProp prop{};
    size_t g = 0;
    return host_prop(prop, g) ? g : 0;
}

uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped) {
    mapped = 0;
    const Fns& v = fns();
    CUmemAllocationProp prop{};
    size_t g = 0;
    if (!bytes || !host_prop(prop, g) || kHostPieceBytes % g != 0) return nullptr;
    const int dev = current_device();
    if (bytes > SIZE_MAX - (g - 1)) return nullptr;
    size_t n = (bytes + g - 1) / g * g;
    CUdeviceptr p = 0;
    const auto refused = [&](const char* op, CUresult error, uint64_t off) {
        basalt::log::warn("basalt memory", "host VMM %s at %.2f of %.2f GiB on CUDA%d failed (driver code %d)",
                          op, off / 1073741824.0, n / 1073741824.0, dev, (int) error);
    };
    CUresult error = v.reserve(&p, n, 0, 0, 0);
    if (error != CUDA_SUCCESS) { refused("reserve", error, 0); return nullptr; }
    uint64_t off = 0;
    for (; off < n;) {
        const uint64_t piece = std::min<uint64_t>(kHostPieceBytes, n - off);
        CUmemGenericAllocationHandle h;
        const char* op = "create";
        error = v.create(&h, piece, &prop, 0);
        if (error == CUDA_SUCCESS) {
            op = "map";
            error = v.map(p + off, piece, 0, h, 0);
            v.release(h);   // a successful mapping owns the physical allocation
            if (error == CUDA_SUCCESS) {
                CUmemAccessDesc a[] = {{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                    {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
                op = "access";
                error = v.set_access(p + off, piece, a, 2);
                if (error == CUDA_SUCCESS) { off += piece; continue; }
                v.unmap(p + off, piece);
            }
        }
        refused(op, error, off);
        for (uint64_t at = 0; at < off; at += kHostPieceBytes)
            v.unmap(p + at, std::min<uint64_t>(kHostPieceBytes, off - at));
        v.address_free(p, n);
        return nullptr;
    }
    mapped = n;
    return reinterpret_cast<uint8_t*>(p);
}

void free_host(uint8_t* ptr, uint64_t mapped) {
    if (!ptr) return;
    auto p = reinterpret_cast<CUdeviceptr>(ptr);
    for (uint64_t off = 0; off < mapped; off += kHostPieceBytes)
        fns().unmap(p + off, std::min<uint64_t>(kHostPieceBytes, mapped - off));
    fns().address_free(p, mapped);
}

uint8_t* reserve(uint64_t bytes) {
    const Fns& v = fns();
    CUdeviceptr va = 0;
    if (!v.ok || v.reserve(&va, (size_t) bytes, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

void release_range(uint8_t* va, uint64_t bytes) {
    const Fns& v = fns();
    if (v.ok && va != nullptr && bytes > 0) v.address_free(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const CUmemAllocationProp prop = device_prop(dev);
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    CUmemGenericAllocationHandle h = 0;
    if (const CUresult r = v.create(&h, (size_t) bytes, &prop, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        return 0;
    }
    if (v.map(p, (size_t) bytes, 0, h, 0) != CUDA_SUCCESS) {
        v.release(h);
        return 0;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.set_access(p, (size_t) bytes, &access, 1) != CUDA_SUCCESS) {
        v.unmap(p, (size_t) bytes);
        v.release(h);
        return 0;
    }
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    const bool a = v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes) == CUDA_SUCCESS;
    const bool b = v.release((CUmemGenericAllocationHandle) handle) == CUDA_SUCCESS;
    return a && b;
}

unsigned long long create(uint64_t bytes) {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    CUmemGenericAllocationHandle h = 0;
    return v.create(&h, (size_t) bytes, &prop, 0) == CUDA_SUCCESS ? (unsigned long long) h : 0;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    if (v.map(p, (size_t) bytes, 0, (CUmemGenericAllocationHandle) handle, 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = current_device();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.set_access(p, (size_t) bytes, &access, 1) == CUDA_SUCCESS) return true;
    v.unmap(p, (size_t) bytes);
    return false;
}

void unmap_only(uint8_t* va, uint64_t bytes) {
    const Fns& v = fns();
    if (v.ok && va != nullptr && bytes > 0) v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
}

void release(unsigned long long handle) {
    const Fns& v = fns();
    if (v.ok && handle != 0) v.release((CUmemGenericAllocationHandle) handle);
}

}  // namespace basalt::core::vmm
#endif
