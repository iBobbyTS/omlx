// SPDX-License-Identifier: Apache-2.0
// Bounded expert read buffers; only owner threads allocate or hand off to MLX.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <array>
#include <atomic>
#include <climits>
#include <dispatch/dispatch.h>
#include <system_error>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <mlx/array.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::moe_staging {
namespace {

using Destination = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Mapped = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Source = std::array<int64_t, 3>;
using Placement = std::array<int, 2>;

struct SlotBatch {
  struct Column {
    int fd;
    int64_t offset;
    size_t bytes;
    uint8_t* base;
    size_t stride;
    const uint8_t* mapped;
  };
  std::array<Column, 9> columns;
  const Placement* requests;
  std::atomic<int> error{0};

  static void load(void* opaque, size_t index) {
    auto& batch = *static_cast<SlotBatch*>(opaque);
    if (batch.error.load(std::memory_order_relaxed)) return;
    const auto& field = batch.columns[index % 9];
    const auto& request = batch.requests[index / 9];
    auto* address = field.base + request[1] * field.stride;
    if (field.mapped) {
      std::memcpy(address, field.mapped + request[0] * field.bytes, field.bytes);
      return;
    }
    const auto offset = field.offset + request[0] * field.bytes;
    size_t done = 0;
    while (done < field.bytes) {
      const auto n = ::pread(field.fd, address + done, field.bytes - done, offset + done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        batch.error.store(n < 0 ? errno : EIO);
        return;
      }
      done += static_cast<size_t>(n);
    }
  }
};

// Each destination is a flat writable byte view of an existing Metal buffer.
// Gate and up occupy the first and second halves of the same slot.
void read_stacked(const std::vector<Source>& src, const std::vector<Destination>& dst,
                  const std::vector<Placement>& moves, int capacity, int experts,
                  const std::vector<Mapped>& mapped) {
  if (src.size() != 9 || dst.size() != 6 || capacity <= 0 ||
      (!mapped.empty() && mapped.size() != src.size()) ||
      experts <= 0 || experts > 256 || capacity > experts || moves.size() > size_t(capacity))
    throw std::invalid_argument("Invalid expert transfer geometry.");
  for (size_t i = 0; i < dst.size(); ++i) {
    const auto first = reinterpret_cast<uintptr_t>(dst[i].data());
    for (size_t j = 0; j < i; ++j) {
      const auto other = reinterpret_cast<uintptr_t>(dst[j].data());
      if (first < other + dst[j].size() && other < first + dst[i].size())
        throw std::invalid_argument("Overlapping expert destination buffers.");
    }
  }
  SlotBatch batch;
  batch.requests = moves.data();
  std::vector<bool> occupied(capacity);
  for (auto [id, slot] : moves) {
    if (id < 0 || id >= experts || slot < 0 || slot >= capacity || occupied[slot])
      throw std::invalid_argument("Invalid or duplicate expert destination.");
    occupied[slot] = true;
  }
  for (size_t i = 0; i < src.size(); ++i) {
    auto [fd, start, n] = src[i];
    const auto& output = dst[i < 6 ? i % 3 : i - 3];
    if (fd < 0 || fd > INT_MAX || n <= 0 || start < 0 ||
        n > (INT64_MAX - start) / experts ||
        size_t(n) > output.size() / capacity ||
        output.size() / capacity != size_t(n) * (i < 6 ? 2 : 1) ||
        output.size() % capacity != 0)
      throw std::invalid_argument("Incompatible stacked expert field.");
    auto* base = output.data() + (i >= 3 && i < 6 ? n : 0);
    const uint8_t* input = nullptr;
    if (!mapped.empty()) {
      if (mapped[i].size() != size_t(n) * experts)
        throw std::invalid_argument("Invalid mapped expert field.");
      input = mapped[i].data();
      const auto first = reinterpret_cast<uintptr_t>(input);
      for (const auto& target : dst) {
        const auto address = reinterpret_cast<uintptr_t>(target.data());
        if (first < address + target.size() && address < first + mapped[i].size())
          throw std::invalid_argument("Overlapping expert input and output.");
      }
    }
    batch.columns[i] = {int(fd), start, size_t(n), base, output.size() / capacity, input};
  }
  {
    nb::gil_scoped_release release;
    dispatch_apply_f(moves.size() * 9, DISPATCH_APPLY_AUTO, &batch, &SlotBatch::load);
  }
  if (const int error = batch.error.load())
    throw std::system_error(error, std::generic_category(), "Expert slot read");
}

struct Slot {
  mx::allocator::Buffer buffer;
  void* address;
  size_t size;
  bool busy = false;
};
struct State {
  std::mutex mutex;
  std::vector<Slot> slots;
  size_t reads = 0, fallbacks = 0, high_water = 0, busy = 0;
  std::thread::id owner = std::this_thread::get_id();
  ~State() {
    for (auto& slot : slots) mx::allocator::allocator().free(slot.buffer);
  }
  void release(size_t index) {
    std::lock_guard<std::mutex> lock(mutex);
    slots[index].busy = false;
    --busy;
  }
  void check_owner() const {
    if (std::this_thread::get_id() != owner)
      throw std::runtime_error("MLX handoff must run on the pool owner");
  }
};
struct Lease : std::enable_shared_from_this<Lease> {
  std::shared_ptr<State> state;
  size_t index;
  Lease(std::shared_ptr<State> state, size_t index)
      : state(std::move(state)), index(index) {}
  ~Lease() { state->release(index); }
};
struct Pool {
  std::shared_ptr<State> state = std::make_shared<State>();
  explicit Pool(const std::vector<size_t>& sizes) {
    state->slots.reserve(sizes.size());
    for (auto size : sizes) {
      if (!size) throw std::invalid_argument("Zero-size staging buffer");
      auto buffer = mx::allocator::allocator().malloc(size);
      // Resolve Metal contents only on owner; workers use this raw address.
      state->slots.push_back({buffer, buffer.raw_ptr(), size});
    }
  }
  std::shared_ptr<Lease> read(int fd, int64_t offset, size_t size) {
    std::shared_ptr<Lease> lease;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      for (size_t i = 0; i < state->slots.size(); ++i) {
        auto& slot = state->slots[i];
        if (slot.size != size || slot.busy) continue;
        // Construct before marking busy so allocation failure changes no state.
        lease = std::make_shared<Lease>(state, i);
        slot.busy = true;
        state->high_water = std::max(state->high_water, ++state->busy);
        ++state->reads;
        break;
      }
      if (!lease) { ++state->fallbacks; return nullptr; }
    }
    // Match CPython os.pread: retry positive partial reads and EINTR unless
    // the Python signal handler raises; fail at EOF and propagate other errno.
    size_t got = 0;
    while (got < size) {
      auto address = static_cast<char*>(state->slots[lease->index].address);
      auto n = ::pread(fd, address + got, size - got, offset + got);
      if (n < 0) {
        auto error = errno;
        nb::gil_scoped_acquire gil;
        if (error == EINTR) {
          if (PyErr_CheckSignals() < 0) throw nb::python_error();
          continue;
        }
        errno = error;
        PyErr_SetFromErrno(PyExc_OSError);
        throw nb::python_error();
      }
      if (!n) {
        std::ostringstream message;
        message << "short read of " << size << " bytes at " << offset;
        nb::gil_scoped_acquire gil;
        PyErr_SetString(PyExc_OSError, message.str().c_str());
        throw nb::python_error();
      }
      got += n;
    }
    return lease;
  }
};

} // namespace

void register_bindings(nb::module_& parent) {
  auto m = parent.def_submodule("moe_staging", "Bounded expert read buffers");
  m.def("read_stacked", &read_stacked, nb::arg("sources"), nb::arg("buffers").noconvert(),
        nb::arg("moves"), nb::arg("capacity"), nb::arg("experts"),
        nb::arg("mapped").noconvert() = std::vector<Mapped>{});
  nb::class_<Lease>(m, "Lease");
  nb::class_<Pool>(m, "Pool")
      .def(nb::init<const std::vector<size_t>&>())
      .def("read", &Pool::read, nb::call_guard<nb::gil_scoped_release>())
      .def("stats", [](const Pool& p) {
        nb::dict out;
        std::lock_guard<std::mutex> lock(p.state->mutex);
        out["reads"] = p.state->reads; out["fallbacks"] = p.state->fallbacks;
        out["busy"] = p.state->busy; out["high_water"] = p.state->high_water;
        size_t logical = 0, allocated = 0;
        for (auto& slot : p.state->slots) {
          logical += slot.size;
          allocated += mx::allocator::allocator().size(slot.buffer);
        }
        out["logical_bytes"] = logical; out["allocated_bytes"] = allocated;
        return out;
      });
  m.def("to_array", [](Lease& borrowed,
                       const std::vector<int>& shape, mx::Dtype dtype) {
    // A Python->shared_ptr caster can install a GIL-taking py_deleter.
    // Recover the ORIGINAL C++ control block; completion must never need GIL.
    auto lease = borrowed.shared_from_this();
    lease->state->check_owner();
    size_t count = 1;
    for (auto dim : shape) {
      if (dim <= 0 || count > SIZE_MAX / static_cast<size_t>(dim))
        throw std::invalid_argument("Invalid staging shape");
      count *= dim;
    }
    if (count > SIZE_MAX / mx::size_of(dtype) ||
        count * mx::size_of(dtype) != lease->state->slots[lease->index].size)
      throw std::invalid_argument("Staging shape/dtype byte length mismatch");
    auto buffer = lease->state->slots[lease->index].buffer;
    // MLX's lazy graph and Metal completion handlers retain shared Data.
    // No reuse on Python-wrapper death, install return, or async_eval return.
    return mx::array(
        mx::allocator::Data(buffer, [lease = std::move(lease)](mx::allocator::Buffer) {}),
        mx::Shape(shape.begin(), shape.end()), dtype);
  });
}

} // namespace omlx::moe_staging

