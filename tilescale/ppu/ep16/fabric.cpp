#include <cstdint>
#include <cstring>
#include <hggc.h>
#include <limits>
#include <memory>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>

namespace py = pybind11;
namespace {
void check(HGresult status, const char *name) {
  if (status == HGGC_SUCCESS)
    return;
  const char *reason = nullptr;
  hgGetErrorName(status, &reason);
  throw std::runtime_error(std::string(name) + ": " +
                           (reason ? reason : "HGGC error"));
}
class Allocation {
public:
  HGmemGenericAllocationHandle handle{};
  size_t size = 0;
  HGdeviceptr address = 0;
  bool mapped = false;
  ~Allocation() {
    if (mapped)
      hgMemUnmap(address, size);
    if (address)
      hgMemAddressFree(address, size);
    if (handle)
      hgMemRelease(handle);
  }
  void map(int device) {
    check(hgMemAddressReserve(&address, size, 0, 0, 0), "hgMemAddressReserve");
    check(hgMemMap(address, size, 0, handle, 0), "hgMemMap");
    mapped = true;
    HGmemAccessDesc desc{};
    desc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(hgMemSetAccess(address, size, &desc, 1), "hgMemSetAccess");
  }
};
} // namespace
void register_fabric(py::module_ &m) {
  py::class_<Allocation>(m, "Allocation")
      .def_readonly("address", &Allocation::address)
      .def_readonly("size", &Allocation::size)
      .def("map", &Allocation::map)
      .def("export_handle", [](Allocation &a) {
        HGmemFabricHandle share{};
        check(hgMemExportToShareableHandle(&share, a.handle,
                                           HG_MEM_HANDLE_TYPE_FABRIC, 0),
              "hgMemExportToShareableHandle");
        return py::bytes(reinterpret_cast<char *>(&share), sizeof(share));
      });
  m.def("allocate", [](int device, size_t requested) {
    HGmemAllocationProp prop{};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
    size_t granularity = 0;
    check(hgMemGetAllocationGranularity(&granularity, &prop,
                                        HG_MEM_ALLOC_GRANULARITY_MINIMUM),
          "hgMemGetAllocationGranularity");
    if (!requested || !granularity ||
        requested > std::numeric_limits<size_t>::max() - (granularity - 1))
      throw std::invalid_argument("Invalid FABRIC allocation size");
    auto a = std::make_unique<Allocation>();
    a->size = ((requested + granularity - 1) / granularity) * granularity;
    check(hgMemCreate(&a->handle, a->size, &prop, 0), "hgMemCreate");
    return a;
  });
  m.def("import_handle", [](py::bytes desc, size_t size) {
    std::string bytes = desc;
    if (bytes.size() != sizeof(HGmemFabricHandle))
      throw std::invalid_argument("Invalid FABRIC handle");
    HGmemFabricHandle share{};
    std::memcpy(&share, bytes.data(), sizeof(share));
    auto a = std::make_unique<Allocation>();
    a->size = size;
    check(hgMemImportFromShareableHandle(&a->handle, &share,
                                         HG_MEM_HANDLE_TYPE_FABRIC),
          "hgMemImportFromShareableHandle");
    return a;
  });
}
