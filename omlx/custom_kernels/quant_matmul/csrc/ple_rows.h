// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <mlx/transforms.h>
#include <mlx/ops.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <dispatch/dispatch.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>

namespace omlx::ple {
namespace mx = mlx::core;
namespace nb = nanobind;

struct Rows {
  using Triple = std::array<const char*, 3>;
  std::mutex mutex;
  std::vector<Triple> shards;
  std::array<size_t, 3> bytes{64, 8, 8};
  size_t shard_size;
  uint64_t eos;
  std::vector<uint64_t> multipliers;
  std::vector<uint64_t> boundaries;
  const size_t page = getpagesize();

  void gather(const int64_t* history, size_t length,
              const std::array<char*, 3>& destinations) {
    std::lock_guard<std::mutex> lock(mutex);
    if (shards.empty()) throw std::runtime_error("PLE map is closed.");
    std::array<Triple, 8 * 16> sources;
    for (size_t i = 0; i < length; ++i) {
      const uint64_t prev = history[i + 1];
      const uint64_t prev2 = prev == eos ? eos : history[i];
      const uint64_t mixed = uint64_t(history[i + 2]) * multipliers[0] ^
                             prev * multipliers[1];
      const uint64_t triple = mixed ^ (prev2 * multipliers[2]);
      for (size_t j = 0; j < 16; ++j) {
        const auto start = boundaries[j];
        const auto id = start + (j < 8 ? mixed : triple) % (boundaries[j + 1] - start);
        const auto& file = shards[id / shard_size];
        for (int k = 0; k < 3; ++k) {
          const char* src = file[k] + (id % shard_size) * bytes[k];
          sources[i * 16 + j][k] = src;
          const auto extra = reinterpret_cast<uintptr_t>(src) % page;
          if (madvise(const_cast<char*>(src - extra), bytes[k] + extra, MADV_WILLNEED)) {
            throw std::system_error(errno, std::generic_category(), "PLE madvise");
          }
        }
      }
    }
    for (size_t i = 0; i < length * 16; ++i) {
      for (int k = 0; k < 3; ++k) {
        std::memcpy(destinations[k] + i * bytes[k], sources[i][k], bytes[k]);
      }
    }
  }
};

class Gather : public mx::Primitive {
 public:
  explicit Gather(std::shared_ptr<Rows> rows)
      : Primitive(mx::default_stream(mx::Device::cpu)), rows_(std::move(rows)) {}

  void eval_cpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& encoder = mx::cpu::get_command_encoder(stream());
    const auto& history = inputs[0];
    encoder.set_input_array(history);
    std::array<char*, 3> dst;
    for (int k = 0; k < 3; ++k) {
      outputs[k].set_data(mx::allocator::malloc(outputs[k].nbytes()));
      encoder.set_output_array(outputs[k]);
      dst[k] = outputs[k].data<char>();
    }
    encoder.dispatch([rows = rows_, dst, n = history.size() - 2,
                      tokens = history.data<int64_t>()] {
      rows->gather(tokens, n, dst);
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("Mapped PLE rows require a CPU stream.");
  }
  DEFINE_NAME(Gather);

 private:
  std::shared_ptr<Rows> rows_;
};

// The Python owner exports each existing read-only mmap once. The MLX worker
// holds only a native plan, and a close drains an active copy before unpinning.
class MappedRows {
 public:
  MappedRows(const nb::list& mappings,
             const std::vector<std::vector<uint64_t>>& layout,
             size_t shard_size, uint64_t eos, const std::vector<uint64_t>& mult,
             const std::vector<uint64_t>& offsets)
      : owner_(getpid()), rows_(std::make_shared<Rows>()) {
    if (!shard_size || layout.empty() || offsets.size() != 17 || offsets[0] != 0 ||
        offsets.back() == 0 || (offsets.back() - 1) / shard_size >= layout.size() ||
        mult.size() != 3) {
      throw std::invalid_argument("Invalid PLE n-gram geometry.");
    }
    for (size_t i = 0; i < 16; ++i) {
      if (offsets[i] >= offsets[i + 1]) throw std::invalid_argument("Invalid PLE offsets.");
    }
    rows_->shard_size = shard_size;
    rows_->eos = eos;
    rows_->multipliers = mult;
    rows_->boundaries = offsets;
    try {
      for (nb::handle mapping : mappings) {
        views_.emplace_back();
        if (PyObject_GetBuffer(mapping.ptr(), &views_.back(), PyBUF_SIMPLE) != 0) {
          views_.pop_back();
          throw nb::python_error();
        }
        if (!views_.back().readonly ||
            reinterpret_cast<uintptr_t>(views_.back().buf) % rows_->page) {
          throw std::invalid_argument("PLE needs read-only mmap inputs.");
        }
      }
      for (const auto& entry : layout) {
        if (entry.size() != 6) throw std::invalid_argument("Invalid PLE file references.");
        Rows::Triple shard;
        for (int k = 0; k < 3; ++k) {
          const auto& view = views_.at(entry[2 * k]);
          const uint64_t start = entry[2 * k + 1];
          if (start >= uint64_t(view.len) ||
              shard_size > (uint64_t(view.len) - start) / rows_->bytes[k]) {
            throw std::invalid_argument("PLE row exceeds mapped file.");
          }
          shard[k] = static_cast<const char*>(view.buf) + start;
        }
        rows_->shards.push_back(shard);
      }
    } catch (...) {
      close();
      throw;
    }
  }

  ~MappedRows() { close(); }

  void close() {
    if (owner_ == getpid()) {
      std::scoped_lock lock(rows_->mutex, prefill_lock_);
      rows_->shards.clear();
      std::vector<Bucket>().swap(buckets_);
    }
    for (auto& view : views_) PyBuffer_Release(&view);
    views_.clear();
  }

  std::vector<mx::array> read(const mx::array& history) {
    if (getpid() != owner_ || views_.empty()) throw std::runtime_error("PLE map is unavailable.");
    if (history.dtype() != mx::int64 || history.ndim() != 2 ||
        history.shape(0) != 1 || history.shape(1) < 3 || history.shape(1) > 10) {
      throw std::invalid_argument("Expected one to eight PLE tokens with two prior tokens.");
    }
    const int n = (history.shape(1) - 2) * 16;
    auto contiguous = mx::contiguous(history);
    auto result = mx::array::make_arrays(
        {{n, 16}, {n, 4}, {n, 4}}, {mx::uint32, mx::bfloat16, mx::bfloat16},
        std::make_shared<Gather>(rows_), {contiguous});
    mx::async_eval(contiguous);
    mx::async_eval(result);
    return result;
  }

  using Ids = nb::ndarray<nb::numpy, const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  using Packed = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

  size_t read_prefill(const Ids& indices, const Packed& output) {
    if (getpid() != owner_) throw std::runtime_error("PLE map belongs to the parent.");
    if (output.shape(0) != indices.shape(0) || output.shape(1) != width)
      throw std::invalid_argument("Expected one 80 byte destination per PLE row.");
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> guard(prefill_lock_);
    if (rows_->shards.empty()) throw std::runtime_error("PLE map is closed.");
    if (buckets_.empty()) buckets_.resize(size_t{1} << bucket_bits);
    std::vector<Pending> pending;
    pending.reserve(indices.shape(0));
    for (size_t i = 0; i < indices.shape(0); ++i) {
      const uint64_t id = indices.data()[i];
      if (id / rows_->shard_size >= rows_->shards.size())
        throw std::out_of_range("PLE row outside mapped shards.");
      auto* dst = output.data() + i * width;
      const auto& bucket = slot(id);
      const auto* match = bucket.find(id);
      if (match) {
        std::memcpy(dst, match->bytes, width);
      } else {
        pending.push_back({id, dst});
      }
    }

    if (!pending.empty()) {
      Batch batch{*rows_, pending};
      dispatch_apply_f((pending.size() + chunk - 1) / chunk,
                       DISPATCH_APPLY_AUTO, &batch, &copy_batch);
      const auto error = batch.error.load();
      if (error) throw std::system_error(error, std::generic_category(), "PLE advise");
      for (const auto& item : pending) {
        auto& bucket = slot(item.id);
        auto& line = bucket.lines[bucket.next++ % ways];
        line.tag = item.id + 1;
        std::memcpy(line.bytes, item.dst, width);
      }
    }
    return pending.size();
  }

  size_t storage() {
    if (owner_ != getpid()) throw std::runtime_error("PLE map belongs to the parent.");
    std::lock_guard<std::mutex> guard(prefill_lock_);
    return sizeof(Bucket) * buckets_.capacity();
  }

 private:
  // The joint row holds the original weight, scales and biases from one shard.
  static constexpr size_t width = 64 + 8 + 8;
  static constexpr size_t ways = 8;
  static constexpr unsigned bucket_bits = 16;
  static constexpr size_t chunk = 64;
  struct Line {
    uint64_t tag = 0;
    uint8_t bytes[width];
  };
  struct Bucket {
    Line lines[ways];
    uint32_t next = 0;
    const Line* find(uint64_t id) const {
      for (const auto& line : lines) {
        if (line.tag == id + 1) return &line;
      }
      return nullptr;
    }
  };
  // The parent waits for dispatch_apply_f before updating any tags or
  // releasing the mapping lock. Workers only write disjoint output rows.
  struct Pending {
    uint64_t id;
    uint8_t* dst;
  };
  struct Batch {
    const Rows& plan;
    const std::vector<Pending>& items;
    std::atomic<int> error{0};
  };
  Bucket& slot(uint64_t id) {
    return buckets_[(id * 0x9e3779b97f4a7c15ULL) >> (64 - bucket_bits)];
  }
  static void copy_batch(void* raw, size_t block) {
    auto& batch = *static_cast<Batch*>(raw);
    const auto& plan = batch.plan;
    const size_t start = block * chunk;
    const size_t stop = std::min(start + chunk, batch.items.size());
    Rows::Triple ptr[chunk];
    for (size_t i = start; i < stop; ++i) {
      const auto id = batch.items[i].id;
      const auto& shard = plan.shards[id / plan.shard_size];
      for (size_t k = 0; k < 3; ++k) {
        auto* src = shard[k] + (id % plan.shard_size) * plan.bytes[k];
        ptr[i - start][k] = src;
        auto offset = reinterpret_cast<uintptr_t>(src) % plan.page;
        if (madvise(const_cast<char*>(src - offset), plan.bytes[k] + offset, MADV_WILLNEED)) {
          batch.error.store(errno);
          return;
        }
      }
    }
    for (size_t i = start; i < stop; ++i) {
      auto* dst = batch.items[i].dst;
      for (size_t k = 0; k < 3; ++k) {
        std::memcpy(dst, ptr[i - start][k], plan.bytes[k]);
        dst += plan.bytes[k];
      }
    }
  }
  std::vector<Bucket> buckets_;
  std::mutex prefill_lock_;
  pid_t owner_;
  std::shared_ptr<Rows> rows_;
  std::vector<Py_buffer> views_;
};

inline void register_rows(nb::module_& m) {
  nb::class_<MappedRows>(m, "MappedPleRows")
      .def(nb::init<const nb::list&, const std::vector<std::vector<uint64_t>>&,
                    size_t, uint64_t, const std::vector<uint64_t>&,
                    const std::vector<uint64_t>&>())
      .def("read_prefill", &MappedRows::read_prefill, nb::arg("indices").noconvert(),
           nb::arg("output").noconvert())
      .def("storage", &MappedRows::storage)
      .def("read", &MappedRows::read)
      .def("close", &MappedRows::close);
}
}  // namespace omlx::ple
