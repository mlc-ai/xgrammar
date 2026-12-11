// clang-format off
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include "../observation_clock.hpp"
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <string_view>
#include "planner_dma_bridge.h"
// clang-format on
namespace py = pybind11;
static void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
using U = uint32_t;
struct ClassData {
  U groups = 0;
  std::vector<uint8_t> rows;
  std::vector<U> tids, cids;
};
#include "membership_classes.hpp"
struct Layout {
  std::shared_ptr<ClassData> classes;
  FaDecodePlannerDeviceViewV1 view{};
  std::vector<uint8_t> bytes;
  template <class T>
  void reserve(uint64_t& offset, size_t count) {
    const size_t end = (view.logical_bytes + alignof(T) - 1) / alignof(T) * alignof(T);
    offset = end;
    view.logical_bytes = end + count * sizeof(T);
  }
  template <class T>
  void add(uint64_t& offset, const std::vector<T>& v) {
    bytes.resize((bytes.size() + alignof(T) - 1) / alignof(T) * alignof(T));
    offset = bytes.size();
    size_t n = v.size() * sizeof(T);
    bytes.resize(bytes.size() + n);
    if (n) std::memcpy(bytes.data() + offset, v.data(), n);
  }
};
template <class T>
using Column = py::array_t<T, py::array::c_style>;

// The two geometry formats share a membership namespace and a DMA layout.
// Only the application payload differs: triples in three columns or ranges.
static std::shared_ptr<Layout> begin_layout(
    const Column<U>& data,
    U columns,
    const Column<int64_t>& tokens,
    const Column<int64_t>& owners,
    U groups,
    U cells,
    U horizon,
    U vocab,
    U applications,
    std::shared_ptr<ClassData> classes
) {
  if (data.ndim() != 2 || data.shape(1) != columns || tokens.size() != owners.size() || !groups ||
      !cells || !horizon || horizon > 256)
    throw std::invalid_argument("invalid grouped canvas geometry");
  if (classes && classes->groups != groups)
    throw std::invalid_argument("cached membership namespace changed");
  if (!classes) classes = build_classes(tokens.data(), owners.data(), tokens.size(), groups, vocab);
  if (classes->tids.empty()) throw std::invalid_argument("empty token support");

  auto out = std::make_shared<Layout>();
  out->classes = std::move(classes);
  const auto& members = *out->classes;
  auto& v = out->view;
  out->bytes.reserve(
      members.rows.size() + (members.tids.size() + members.cids.size()) * sizeof(U) +
      data.size() * sizeof(U) + cells + 64
  );
  out->add(v.packed_rows_offset, members.rows);
  out->add(v.token_ids_offset, members.tids);
  out->add(v.token_class_ids_offset, members.cids);
  v.packed_row_byte_count = members.rows.size();
  v.packed_class_count = members.rows.size() / ((size_t(groups) + 7) / 8);
  v.token_id_count = members.tids.size();
  v.application_count = applications;
  v.cell_count = cells;
  v.group_count = groups;
  v.horizon = horizon;
  v.group_support_count = size_t(horizon) * groups;
  return out;
}

static void finish_layout(Layout& out, const Column<U>& terminals) {
  auto& v = out.view;
  std::vector<uint8_t> terminal(v.cell_count);
  for (ssize_t i = 0; i < terminals.size(); ++i) {
    U cell = terminals.data()[i];
    if (cell >= v.cell_count) throw std::invalid_argument("terminal bounds");
    terminal[cell] = 1;
  }
  out.add(v.terminal_offset, terminal);
  v.input_bytes = v.logical_bytes = out.bytes.size();
  if (v.application_range_count) {
    out.reserve<U>(v.application_sources_offset, v.application_count);
    out.reserve<U>(v.application_targets_offset, v.application_count);
    out.reserve<U>(v.application_groups_offset, v.application_count);
  }
  out.reserve<int32_t>(v.viability_target_offset, v.cell_count);
  out.reserve<int32_t>(v.viability_source_offset, v.cell_count);
  out.reserve<uint8_t>(v.group_support_offset, size_t(v.horizon) * v.group_count);
}

std::shared_ptr<Layout> pack(
    Column<U> edges,
    Column<U> terminals,
    Column<int64_t> tokens,
    Column<int64_t> owners,
    U groups,
    U cells,
    U h,
    U vocab,
    std::shared_ptr<ClassData> reuse
) {
  py::gil_scoped_release release;
  // The dimensionality check precedes indexing shape(0), including scalar input.
  auto out = begin_layout(
      edges, 3, tokens, owners, groups, cells, h, vocab, edges.size() / 3, std::move(reuse)
  );
  std::vector<U> src, dst, label;
  src.reserve(edges.shape(0));
  dst.reserve(edges.shape(0));
  label.reserve(edges.shape(0));
  for (ssize_t i = 0; i < edges.shape(0); ++i) {
    const auto* p = edges.data() + i * 3;
    if (p[0] >= cells || p[1] >= groups || p[2] >= cells)
      throw std::invalid_argument("edge bounds");
    src.push_back(p[0]);
    label.push_back(p[1]);
    dst.push_back(p[2]);
  }
  auto& v = out->view;
  out->add(v.application_sources_offset, src);
  out->add(v.application_targets_offset, dst);
  out->add(v.application_groups_offset, label);
  finish_layout(*out, terminals);
  return out;
}

std::shared_ptr<Layout> pack_ranges(
    Column<U> ranges,
    Column<U> terminals,
    Column<int64_t> tokens,
    Column<int64_t> owners,
    U groups,
    U cells,
    U h,
    U vocab,
    U applications,
    std::shared_ptr<ClassData> reuse
) {
  py::gil_scoped_release release;
  auto out = begin_layout(
      ranges, 5, tokens, owners, groups, cells, h, vocab, applications, std::move(reuse)
  );
  std::vector<FaDecodeApplicationRangeV1> native;
  native.reserve(ranges.shape(0));
  uint64_t count = 0;
  for (ssize_t i = 0; i < ranges.shape(0); ++i) {
    const auto* p = ranges.data() + i * 5;
    if (!p[1] || p[0] != count || uint64_t(p[2]) + p[1] > cells || uint64_t(p[3]) + p[1] > cells ||
        p[4] >= groups)
      throw std::invalid_argument("application range bounds/order");
    count += p[1];
    native.push_back({p[0], p[1], p[2], p[3], p[4]});
  }
  if (count != applications || native.empty())
    throw std::invalid_argument("application range count/support");
  out->view.application_range_count = native.size();
  out->add(out->view.application_ranges_offset, native);
  finish_layout(*out, terminals);
  return out;
}

using Clock = std::chrono::steady_clock;
struct DeviceScope {
  int previous = 0;
  explicit DeviceScope(int device) {
    ck(cudaGetDevice(&previous));
    ck(cudaSetDevice(device));
  }
  ~DeviceScope() { cudaSetDevice(previous); }
};
// A slot is reusable only after both all host owners and all GPU consumers
// have released it. Destruction synchronizes only at explicit pool shutdown.
struct Buffer {
  mutable std::mutex mutex;
  void* pinned = nullptr;
  void* device = nullptr;
  int32_t* viability = nullptr;
  size_t input_capacity = 0, device_capacity = 0;
  int ordinal = 0;
  bool quarantined = false;
  cudaEvent_t ready = nullptr;
  std::unordered_map<uintptr_t, cudaEvent_t> consumed;
  explicit Buffer(int d) : ordinal(d) {}
  bool available(bool evict = false) const {
    std::lock_guard<std::mutex> lock(mutex);
    if (quarantined) return evict;
    if (ready && cudaEventQuery(ready) != cudaSuccess) return false;
    for (auto e : consumed)
      if (cudaEventQuery(e.second) != cudaSuccess) return false;
    return true;
  }
  ~Buffer() {
    DeviceScope scope(ordinal);
    if (quarantined) cudaDeviceSynchronize();
    if (ready) {
      cudaEventSynchronize(ready);
      cudaEventDestroy(ready);
    }
    for (auto e : consumed) {
      cudaEventSynchronize(e.second);
      cudaEventDestroy(e.second);
    }
    if (device) cudaFree(device);
    if (pinned) cudaFreeHost(pinned);
    if (viability) cudaFreeHost(viability);
  }
};
struct Publication : std::enable_shared_from_this<Publication> {
  FaDecodePlannerDmaBridgeV1 bridge{};
  FaDecodePlannerDeviceViewV1 view{};
  std::shared_ptr<Buffer> buffer;
  bool active = false, applications_bound = false;
  uintptr_t active_stream = 0;
  explicit Publication(std::shared_ptr<Buffer> b) : buffer(std::move(b)) {
    bridge = {
        FA_DECODE_PLANNER_DMA_BRIDGE_ABI, this, wait, record, record, no_sampling, no_weighted
    };
  }
  static int wait(
      void* ctx,
      uintptr_t s,
      FaDecodePlannerDeviceViewV1* out,
      FaDecodePlannerBindApplicationsV1 bind
  ) {
    auto& p = *static_cast<Publication*>(ctx);
    std::lock_guard<std::mutex> lock(p.buffer->mutex);
    if (!out || p.buffer->quarantined) return 9;
    if (p.active) return 11;
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d != p.buffer->ordinal) return 9;
    if (cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s), p.buffer->ready, 0) != cudaSuccess)
      return 9;
    for (auto e : p.buffer->consumed)
      if (cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s), e.second, 0) != cudaSuccess)
        return 8;
    // Allocate the consumer fence before handing out the view. record() must
    // be able to fence an already running kernel without a host allocation.
    auto [event, added] = p.buffer->consumed.try_emplace(s, nullptr);
    if (added && cudaEventCreateWithFlags(&event->second, cudaEventDisableTiming) != cudaSuccess) {
      p.buffer->consumed.erase(event);
      return 9;
    }
    if (!p.applications_bound && p.view.application_range_count) {
      if (!bind) return 9;
      if (bind(&p.view, s) != 0) {
        p.buffer->quarantined = true;
        return 9;
      }
      p.applications_bound = true;
    }
    p.active = true;
    p.active_stream = s;
    *out = p.view;
    return 5;
  }
  static int record(void* ctx, uintptr_t s) {
    auto& p = *static_cast<Publication*>(ctx);
    std::lock_guard<std::mutex> lock(p.buffer->mutex);
    if (!p.active || p.active_stream != s) return 8;
    if (cudaEventRecord(p.buffer->consumed.at(s), reinterpret_cast<cudaStream_t>(s)) !=
        cudaSuccess) {
      p.buffer->quarantined = true;
      return 9;
    }
    p.active = false;
    return 5;
  }
  static int no_sampling(void*, FaDecodePlannerSamplingSchemaV1*) { return 9; }
  static int no_weighted(void*, FaDecodePlannerWeightedMetadataV1*) { return 9; }
  py::capsule capsule() {
    auto owner = std::make_unique<std::shared_ptr<Publication>>(shared_from_this());
    py::capsule cap(&bridge, FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE, [](PyObject* c) {
      delete static_cast<std::shared_ptr<Publication>*>(PyCapsule_GetContext(c));
    });
    if (PyCapsule_SetContext(cap.ptr(), owner.get()) < 0) throw py::error_already_set();
    owner.release();
    return cap;
  }
};
struct PublicationPool {
  int ordinal = 0;
  cudaStream_t stream = nullptr;
  std::mutex mutex;
  std::vector<std::shared_ptr<Buffer>> buffers;
  size_t bytes = 0;
  static constexpr size_t limit = size_t(2) << 30;
  static constexpr size_t slot_limit = 64;
  explicit PublicationPool(int device) : ordinal(device) {
    DeviceScope scope(ordinal);
    int supported = 0;
    ck(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, ordinal));
    if (!supported) throw std::runtime_error("stream-ordered CUDA allocation unsupported");
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  std::shared_ptr<Publication> publish(std::shared_ptr<Layout> layout) {
    std::lock_guard<std::mutex> lock(mutex);
    DeviceScope scope(ordinal);

    std::shared_ptr<Buffer> slot;
    for (const auto& candidate : buffers)
      if (candidate.use_count() == 1 && candidate->available() &&
          candidate->input_capacity >= layout->view.input_bytes &&
          candidate->device_capacity >= layout->view.logical_bytes) {
        if (!slot || candidate->device_capacity < slot->device_capacity) slot = candidate;
      }
    if (!slot) {
      // Keep completed size classes for reuse. Under capacity pressure, evict
      // only buffers with no host leases and completed producer/consumer events.
      auto round = [](size_t n) {
        size_t v = 4096;
        while (v < n) v *= 2;
        return v;
      };
      size_t input = round(layout->view.input_bytes), device = round(layout->view.logical_bytes);
      if (input + device > limit)
        throw std::runtime_error("stack publication exceeds pool byte budget");
      for (auto it = buffers.begin(); it != buffers.end() && (buffers.size() >= slot_limit ||
                                                              input + device > limit - bytes);) {
        if (it->use_count() == 1 && (*it)->available(true)) {
          bytes -= (*it)->input_capacity + (*it)->device_capacity;
          it = buffers.erase(it);
        } else
          ++it;
      }
      if (buffers.size() >= slot_limit || input + device > limit - bytes)
        throw std::runtime_error("stack publication pool budget exceeded");
      slot = std::make_shared<Buffer>(ordinal);
      ck(cudaMallocHost(&slot->pinned, input));
      slot->input_capacity = input;
      ck(cudaMallocAsync(&slot->device, device, stream));
      slot->device_capacity = device;
      ck(cudaMallocHost(reinterpret_cast<void**>(&slot->viability), sizeof(int32_t)));
      ck(cudaEventCreateWithFlags(&slot->ready, cudaEventDisableTiming));
      // Register ownership before enqueueing: failure keeps the backing alive.
      buffers.push_back(slot);
      bytes += input + device;
    }
    auto result = std::make_shared<Publication>(slot);
    result->view = layout->view;
    std::memcpy(slot->pinned, layout->bytes.data(), layout->view.input_bytes);
    *slot->viability = 0;
    result->view.device_address = reinterpret_cast<uintptr_t>(slot->device);
    result->view.pinned_viability_address = reinterpret_cast<uintptr_t>(slot->viability);
    // Once a copy is submitted an older event cannot establish completion.
    // A failed publication stays quarantined until destruction fences the device.
    slot->quarantined = true;
    ck(cudaMemcpyAsync(
        slot->device, slot->pinned, layout->view.input_bytes, cudaMemcpyHostToDevice, stream
    ));
    ck(cudaEventRecord(slot->ready, stream));
    slot->quarantined = false;
    return result;
  }
  ~PublicationPool() {
    DeviceScope scope(ordinal);
    if (stream) cudaStreamSynchronize(stream);
    buffers.clear();
    if (stream) cudaStreamDestroy(stream);
  }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<ClassData, std::shared_ptr<ClassData>>(m, "ClassData");
  py::class_<Layout, std::shared_ptr<Layout>>(m, "Layout")
      .def_readonly("classes", &Layout::classes)
      .def_property_readonly("info", [](Layout& p) {
        py::dict d;
        auto& v = p.view;
        d["cells"] = v.cell_count;
        d["edges"] = v.application_count;
        d["groups"] = v.group_count;
        d["classes"] = v.packed_class_count;
        d["tokens"] = v.token_id_count;
        d["bytes"] = v.logical_bytes;
        d["input_bytes"] = v.input_bytes;
        d["ranges"] = v.application_range_count;
        return d;
      });
  m.def(
      "pack",
      &pack,
      py::arg("edges"),
      py::arg("terminals"),
      py::arg("tokens"),
      py::arg("owners"),
      py::arg("groups"),
      py::arg("cells"),
      py::arg("h"),
      py::arg("vocab"),
      py::arg("reuse") = nullptr
  );
  m.def(
      "pack_ranges",
      &pack_ranges,
      py::arg("ranges"),
      py::arg("terminals"),
      py::arg("tokens"),
      py::arg("owners"),
      py::arg("groups"),
      py::arg("cells"),
      py::arg("h"),
      py::arg("vocab"),
      py::arg("applications"),
      py::arg("reuse") = nullptr
  );
  py::class_<Publication, std::shared_ptr<Publication>>(m, "Publication")
      .def_property_readonly("capsule", &Publication::capsule);
  py::class_<PublicationPool, std::shared_ptr<PublicationPool>>(m, "PublicationPool")
      .def(py::init<int>(), py::call_guard<py::gil_scoped_release>())
      .def("publish", &PublicationPool::publish, py::call_guard<py::gil_scoped_release>());
}
