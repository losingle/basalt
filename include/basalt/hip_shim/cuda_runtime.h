// include/basalt/hip_shim/cuda_runtime.h - CUDA runtime/device compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstdint>
#include <cstdlib>
#include <type_traits>

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaDeviceAttr = hipDeviceAttribute_t;
using cudaFuncAttribute = hipFuncAttribute;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaFunction_t = hipFunction_t;

// Error codes
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled

// Memcpy kinds
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault

// Stream / event / allocation / capture / pointer flags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

// Device attributes
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeReservedSharedMemPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated

#ifndef __grid_constant__
#define __grid_constant__
#endif

// Runtime API mappings
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphGetNodes hipGraphGetNodes
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, hipGraphNode_t* errNode,
                                        char* logBuffer, size_t bufferSize) {
    return hipGraphInstantiate(exec, graph, errNode, logBuffer, bufferSize);
}
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
template <typename F>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F func, cudaFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize);
}
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString

inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/, unsigned int /*flags*/) {
    int prev = 0;
    const cudaError_t g = hipGetDevice(&prev);
    const cudaError_t e = hipSetDevice(device);
    if (e != hipSuccess) return e;
    void* p = nullptr;
    const cudaError_t f = hipFree(p);
    if (g == hipSuccess && prev != device) (void) hipSetDevice(prev);
    return f;
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// gfx1201 uses v_dot4_i32_iu8 (sudot4); sdot4 is not supported on RDNA4.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int res = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int8_t sb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        res += static_cast<int>(sa) * static_cast<int>(sb);
    }
    return res;
#endif
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcg(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint16_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 1) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint8_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
#endif
    return *ptr;
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xffu) != ((b >> (8 * i)) & 0xffu)) res |= 0xffu << (8 * i);
    }
    return res;
}

__device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    const unsigned int lo = ((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu;
    const unsigned int hi = ((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u;
    return lo | hi;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = (((a >> (8 * i)) & 0xffu) - ((b >> (8 * i)) & 0xffu)) & 0xffu;
        res |= d << (8 * i);
    }
    return res;
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    unsigned int res = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int va = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int vb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        int d = va - vb;
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        res |= (static_cast<unsigned int>(d) & 0xffu) << (8 * i);
    }
    return static_cast<int>(res);
}

__device__ __forceinline__ void __nanosleep(unsigned int /*ns*/) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#else
    abort();
#endif
}

template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_sync(MaskT mask, T var, int srcLane, int width = warpSize) {
    return ::__shfl_sync(static_cast<unsigned long long>(mask), var, srcLane, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_up_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_up_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_down_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_down_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_xor_sync(MaskT mask, T var, int laneMask, int width = warpSize) {
    return ::__shfl_xor_sync(static_cast<unsigned long long>(mask), var, laneMask, width);
}
template <typename MaskT>
__device__ __forceinline__ unsigned long long _basalt_ballot_sync(MaskT mask, int predicate) {
    return ::__ballot_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_all_sync(MaskT mask, int predicate) {
    return ::__all_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_any_sync(MaskT mask, int predicate) {
    return ::__any_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT, typename T>
__device__ __forceinline__ unsigned long long _basalt_match_any_sync(MaskT mask, T value) {
    return ::__match_any_sync(static_cast<unsigned long long>(mask), value);
}
#define __shfl_sync _basalt_shfl_sync
#define __shfl_up_sync _basalt_shfl_up_sync
#define __shfl_down_sync _basalt_shfl_down_sync
#define __shfl_xor_sync _basalt_shfl_xor_sync
#define __ballot_sync _basalt_ballot_sync
#define __all_sync _basalt_all_sync
#define __any_sync _basalt_any_sync
#define __match_any_sync _basalt_match_any_sync
#endif
