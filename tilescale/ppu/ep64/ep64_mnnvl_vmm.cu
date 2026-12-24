// Native zero-dependency CUDA/HGGC VMM FABRIC symmetric window for 64-PPU MNNVL-64 IMEX domains.
// Uses cuMemCreate(CU_MEM_HANDLE_TYPE_FABRIC) + cuMemExportToShareableHandle +
// cuMemImportFromShareableHandle + cuMemMap + cuMemSetAccess across all 64 ranks.

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct MnnvlVmmWindow {
    int rank;
    int world;
    int dev_id;
    size_t alloc_bytes;
    CUmemGenericAllocationHandle* handles;  // [world]
    CUdeviceptr* peer_ptrs;                 // [world]
};

static int check_cu(CUresult r, const char* what, int rank) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        fprintf(stderr, "[mnnvl64_vmm rank=%d] %s failed: %d (%s)\n", rank, what, (int)r, s ? s : "?");
        return -1;
    }
    return 0;
}

extern "C" {

// Step 1: Allocate local FABRIC-shareable VMM slab and export its 64-byte CUmemFabricHandle.
void* mnnvl64_vmm_alloc_export(
    int rank,
    int world,
    int dev_id,
    size_t req_bytes,
    size_t* out_alloc_bytes,
    uint8_t* out_fabric_handle_64b
) {
    if (check_cu(cuInit(0), "cuInit", rank) != 0) return nullptr;
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        fprintf(stderr, "[mnnvl64_vmm rank=%d] cudaSetDevice(%d) failed\n", rank, dev_id);
        return nullptr;
    }

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;

    size_t gran = 0;
    if (check_cu(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                 "cuMemGetAllocationGranularity", rank) != 0) {
        return nullptr;
    }
    if (gran < 2 * 1024 * 1024) gran = 2 * 1024 * 1024;
    size_t alloc_bytes = ((req_bytes + gran - 1) / gran) * gran;

    CUmemGenericAllocationHandle local_h = 0;
    if (check_cu(cuMemCreate(&local_h, alloc_bytes, &prop, 0), "cuMemCreate(FABRIC)", rank) != 0) {
        return nullptr;
    }

    CUmemFabricHandle fh;
    memset(&fh, 0, sizeof(fh));
    if (check_cu(cuMemExportToShareableHandle(&fh, local_h, CU_MEM_HANDLE_TYPE_FABRIC, 0),
                 "cuMemExportToShareableHandle", rank) != 0) {
        cuMemRelease(local_h);
        return nullptr;
    }

    MnnvlVmmWindow* w = (MnnvlVmmWindow*)calloc(1, sizeof(MnnvlVmmWindow));
    w->rank = rank;
    w->world = world;
    w->dev_id = dev_id;
    w->alloc_bytes = alloc_bytes;
    w->handles = (CUmemGenericAllocationHandle*)calloc((size_t)world, sizeof(CUmemGenericAllocationHandle));
    w->peer_ptrs = (CUdeviceptr*)calloc((size_t)world, sizeof(CUdeviceptr));
    w->handles[rank] = local_h;

    *out_alloc_bytes = alloc_bytes;
    memcpy(out_fabric_handle_64b, &fh, sizeof(fh) <= 64 ? sizeof(fh) : 64);
    return (void*)w;
}

// Step 2: Import all peers' fabric handles, map all slabs into local VA space, and grant RW access.
int mnnvl64_vmm_import_map_all(
    void* win_ptr,
    const uint8_t* all_fabric_handles_64b,
    uint64_t* out_peer_addrs
) {
    MnnvlVmmWindow* w = (MnnvlVmmWindow*)win_ptr;
    if (!w) return -1;
    if (cudaSetDevice(w->dev_id) != cudaSuccess) return -1;

    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = w->dev_id;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    for (int p = 0; p < w->world; ++p) {
        CUmemGenericAllocationHandle h = w->handles[p];
        if (p != w->rank) {
            CUmemFabricHandle fh;
            memset(&fh, 0, sizeof(fh));
            memcpy(&fh, all_fabric_handles_64b + (size_t)p * 64, sizeof(fh) <= 64 ? sizeof(fh) : 64);
            if (check_cu(cuMemImportFromShareableHandle(&h, &fh, CU_MEM_HANDLE_TYPE_FABRIC),
                         "cuMemImportFromShareableHandle", w->rank) != 0) {
                return -2;
            }
            w->handles[p] = h;
        }
        CUdeviceptr va = 0;
        if (check_cu(cuMemAddressReserve(&va, w->alloc_bytes, 2 * 1024 * 1024, 0, 0),
                     "cuMemAddressReserve", w->rank) != 0) {
            return -3;
        }
        if (check_cu(cuMemMap(va, w->alloc_bytes, 0, h, 0), "cuMemMap", w->rank) != 0) {
            cuMemAddressFree(va, w->alloc_bytes);
            return -4;
        }
        if (check_cu(cuMemSetAccess(va, w->alloc_bytes, &access, 1), "cuMemSetAccess", w->rank) != 0) {
            cuMemUnmap(va, w->alloc_bytes);
            cuMemAddressFree(va, w->alloc_bytes);
            return -5;
        }
        w->peer_ptrs[p] = va;
        out_peer_addrs[p] = (uint64_t)va;
    }

    if (cudaMemset((void*)w->peer_ptrs[w->rank], 0, w->alloc_bytes) != cudaSuccess) return -6;
    cudaDeviceSynchronize();
    return 0;
}

void mnnvl64_vmm_destroy(void* win_ptr) {
    MnnvlVmmWindow* w = (MnnvlVmmWindow*)win_ptr;
    if (!w) return;
    cudaSetDevice(w->dev_id);
    for (int p = 0; p < w->world; ++p) {
        if (w->peer_ptrs && w->peer_ptrs[p]) {
            cuMemUnmap(w->peer_ptrs[p], w->alloc_bytes);
            cuMemAddressFree(w->peer_ptrs[p], w->alloc_bytes);
        }
        if (w->handles && w->handles[p]) {
            cuMemRelease(w->handles[p]);
        }
    }
    free(w->peer_ptrs);
    free(w->handles);
    free(w);
}

}  // extern "C"
