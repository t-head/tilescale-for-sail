#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <hggc.h>
#include <torch/csrc/autograd/python_variable.h>

#include <array>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {
constexpr std::size_t input_count = 11;
constexpr std::size_t workspace_count = 17;
constexpr std::size_t tensor_count = input_count + workspace_count;
constexpr char symbol[] = "atrex_ppu_ep16_megamoe_persistent_kernel";

void check(HGresult result, const char *operation) {
  if (static_cast<int>(result) != 0) {
    throw std::runtime_error(std::string(operation) + " failed with code " +
                             std::to_string(result));
  }
}
} // namespace

class RawLaunch {
  py::tuple workspace;
  int device;
  int rank;
  int blocks;
  int shared;
  c10::cuda::CUDAStream stream;
  HGmodule module{};
  HGfunction function{};
  std::array<void *, tensor_count> pointers{};
  std::array<void *, tensor_count + 1> args{};

  void *tensor(py::handle object) const {
    if (!THPVariable_Check(object.ptr())) {
      throw std::invalid_argument("Expected a torch Tensor");
    }
    const auto &tensor = THPVariable_Unpack(object.ptr());
    if (!tensor.is_cuda() || tensor.get_device() != device ||
        !tensor.is_contiguous()) {
      throw std::invalid_argument(
          "Expected a contiguous tensor on the model device");
    }
    return tensor.data_ptr();
  }

public:
  RawLaunch(const py::bytes &image, py::tuple workspace, int device, int rank,
            int blocks, int shared, const py::tuple &order)
      : workspace(std::move(workspace)), device(device), rank(rank),
        blocks(blocks), shared(shared),
        stream(c10::cuda::getCurrentCUDAStream(device)) {
    if (this->workspace.size() != workspace_count ||
        order.size() >= args.size()) {
      throw std::invalid_argument("Unexpected EP16 launch signature");
    }
    for (std::size_t i = 0; i < workspace_count; ++i) {
      pointers[input_count + i] = tensor(this->workspace[i]);
    }
    for (std::size_t i = 0; i < order.size(); ++i) {
      args[i] = &pointers.at(order[i].cast<std::size_t>());
    }
    args[order.size()] = &this->rank;

    c10::cuda::CUDAGuard guard(device);
    const auto binary = image.cast<std::string>();
    check(hgModuleLoadData(&module, binary.data()), "hgModuleLoadData");
    try {
      check(hgModuleGetFunction(&function, module, symbol),
            "hgModuleGetFunction");
      check(hgFuncSetAttribute(function,
                               HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               shared),
            "hgFuncSetAttribute");
    } catch (...) {
      hgModuleUnload(module);
      throw;
    }
  }

  ~RawLaunch() {
    if (module) {
      hgModuleUnload(module);
    }
  }

  void run(py::args inputs) {
    if (inputs.size() != input_count) {
      throw std::invalid_argument("Expected 11 inputs");
    }
    TORCH_CHECK(c10::cuda::getCurrentCUDAStream(device) == stream,
                "EP16 workspace must run on its setup stream");
    static const std::vector<std::vector<int64_t>> shapes = {
        {4, 4096},      {1, 4096},        {512, 4096},    {2048, 4096},
        {4096, 1024},   {32, 2048, 2048}, {32, 2048, 64}, {32, 4096, 512},
        {32, 4096, 16}, {32, 2048},       {32, 4096}};
    static constexpr at::ScalarType types[] = {
        at::kBFloat16, at::kBFloat16, at::kBFloat16, at::kBFloat16,
        at::kBFloat16, at::kByte,     at::kUInt16,   at::kByte,
        at::kUInt16,   at::kFloat,    at::kFloat};
    for (std::size_t i = 0; i < input_count; ++i) {
      pointers[i] = tensor(inputs[i]);
      const auto &value = THPVariable_Unpack(inputs[i].ptr());
      TORCH_CHECK(
          value.sizes().equals(shapes[i]) && value.scalar_type() == types[i] &&
              reinterpret_cast<uintptr_t>(pointers[i]) % 16 == 0,
          "Invalid EP16 shape, dtype, or 16-byte alignment for input ", i);
    }
    c10::cuda::CUDAGuard guard(device);
    check(hgLaunchKernel(function, blocks, 1, 1, 128, 1, 1, shared,
                         reinterpret_cast<HGstream>(stream.stream()),
                         args.data(), nullptr),
          "hgLaunchKernel");
  }
};

void register_fabric(py::module_ &);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  register_fabric(module);
  py::class_<RawLaunch>(module, "RawLaunch")
      .def(py::init<const py::bytes &, py::tuple, int, int, int, int,
                    const py::tuple &>())
      .def("run", &RawLaunch::run);
}
