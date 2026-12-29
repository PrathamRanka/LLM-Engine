#ifndef CPUINFER_GGUF_HPP_
#define CPUINFER_GGUF_HPP_

#include <array>
#include <string>
#include <optional>
#include <cstddef>
#include <memory>
#include <cstddef>

#include "cpuinfer/mapped_bytes.hpp"

struct gguf_context;

namespace cpuinfer {
    enum class GgmlType : uint32_t {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q8_0 = 8,
        Q6_K = 12,
        Q4_K = 14,

    };

const char *GgmlTypeName(Ggml Type type);

struct GgufTensorInfo {
    std::array<int64_t, 4> dimensions;
    GgmlType type;
    const void *data;
    size_t nbytes;
};

class GgufFile{
public:
    static GgufFile Open(const std::string &path);

     std::string GetString(const std::string &key, const std::string &fallback = "") const;  // getsrting("general.architecture") -> qwen3
     uint64_t GetUnsigned(const std::string &key, uint64_t fallback = 0) const; // (qwen3.blockcount) -> 28
     float GetFloat(const std::string &key, float fallback = 0) const; // qwem3.rope.freq_base -> 1,000,000
    std::optional<GgufTensorInfo> FindTensor(const std::string &name) const;
     GgufTensorInfo RequireTensor(const std::string &name) const;

private:
    struct FreeMetadata {
    void operator()(gguf_context *metadata) const noexcept;
  };
   GgufFile() = default;

  std::string path_;
  MappedBytes mapping_;
  std::unique_ptr<gguf_context, FreeMetadata> metadata_;
};

}

#endif