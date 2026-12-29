#ifndef CPUINFER_MAPPED_BYTES_HPP_
#define CPUINFER_MAPPED_BYTES_HPP_

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cpuinfer {

struct Unmap {
  std::size_t size = 0;

  void operator()(std::uint8_t *address) const noexcept {
    munmap(address, size);
  }
};

using MappedBytes = std::unique_ptr<std::uint8_t, Unmap>;

} // namespace cpuinfer

#endif
