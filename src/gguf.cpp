#include "cpuinfer/gguf.hpp"

// Linux ke headers:
// mmap() file ko directly virtual memory mein map karta hai.
// stat() file ki information jaise size aur type check karta hai.
#include <sys/mman.h>
#include <sys/stat.h>

#include <cstdio>
#include <stdexcept>
#include <type_traits>

#include "ggml.h"
#include "gguf.h"

namespace cpuinfer {
namespace {

// Ye ek generic function hai jo GGUF metadata se number read karta hai.
//
// T = kis type ka number chahiye (jaise float, uint64_t)
// metadata = GGUF file ka metadata
// key = metadata mein jis value ko search karna hai
// fallback = agar key nahi mili ya type match nahi hua toh default value
//
// Example:
// ReadNumber<float>(metadata, "general.alignment", 32.0f);
template <typename T>
T ReadNumber(const gguf_context *metadata, const std::string &key, T fallback) {

  // GGUF metadata mein di hui key ko search karo.
  // Agar key milti hai toh uska ID milega.
  // Agar nahi milti toh -1 milega.
  const int64_t id = gguf_find_key(metadata, key.c_str());

  // Key nahi mili toh default value return kar do.
  if (id < 0) {
    return fallback;
  }

  // GGUF mein har metadata value ka ek data type hota hai.
  // Pehle check kar rahe hain ki value kis type ki hai.
  switch (gguf_get_kv_type(metadata, id)) {

  // Unsigned 8-bit integer ko read karke T mein convert karo.
  case GGUF_TYPE_UINT8:
    return static_cast<T>(gguf_get_val_u8(metadata, id));

  // Signed 8-bit integer.
  case GGUF_TYPE_INT8:
    return static_cast<T>(gguf_get_val_i8(metadata, id));

  // Unsigned 16-bit integer.
  case GGUF_TYPE_UINT16:
    return static_cast<T>(gguf_get_val_u16(metadata, id));

  // Signed 16-bit integer.
  case GGUF_TYPE_INT16:
    return static_cast<T>(gguf_get_val_i16(metadata, id));

  // Unsigned 32-bit integer.
  case GGUF_TYPE_UINT32:
    return static_cast<T>(gguf_get_val_u32(metadata, id));

  // Signed 32-bit integer.
  case GGUF_TYPE_INT32:
    return static_cast<T>(gguf_get_val_i32(metadata, id));

  // Unsigned 64-bit integer.
  case GGUF_TYPE_UINT64:
    return static_cast<T>(gguf_get_val_u64(metadata, id));

  // Signed 64-bit integer.
  case GGUF_TYPE_INT64:
    return static_cast<T>(gguf_get_val_i64(metadata, id));

  // 32-bit floating-point number.
  case GGUF_TYPE_FLOAT32:

    // Agar humein float chahiye tabhi float value return karo.
    // if constexpr compile time par condition check karta hai.
    if constexpr (std::is_same_v<T, float>) {
      return gguf_get_val_f32(metadata, id);
    }

    // Agar requested type float nahi hai toh fallback return karo.
    return fallback;

  // 64-bit floating-point number (double).
  case GGUF_TYPE_FLOAT64:
    if constexpr (std::is_same_v<T, float>) {
      // Double ko float mein convert kar rahe hain.
      return static_cast<float>(gguf_get_val_f64(metadata, id));
    }
    return fallback;

  // Agar metadata ka type supported nahi hai.
  default:
    return fallback;
  }
}

} // Anonymous namespace: ye helper function sirf isi file mein accessible hai.

// GGML tensor type ka readable naam return karta hai.
// Example: F32, F16, Q4_0 etc.
const char *GgmlTypeName(GgmlType type) {
  return ::ggml_type_name(static_cast<ggml_type>(type));
}

// Ye custom deleter hai.
// Jab GGUF metadata ka unique_ptr destroy hoga,
// automatically gguf_free() call hoga.
// Isse memory leak hone se bachate hain.
void GgufFile::FreeMetadata::operator()(gguf_context *metadata) const noexcept {
  gguf_free(metadata);
}

// GGUF file open karne aur uska metadata load karne ka main function.
GgufFile GgufFile::Open(const std::string &path) {

  // File ko binary read mode ("rb") mein open karo.
  //
  // unique_ptr automatically file close kar dega
  // jab ye object destroy hoga.
  const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
      std::fopen(path.c_str(), "rb"), std::fclose);

  // Agar file open nahi hui toh error throw karo.
  if (!file) {
    throw std::runtime_error("Cannot open GGUF: " + path);
  }

  // File ki information store karne ke liye struct.
  struct stat info{};

  // Opened file ka file descriptor nikalo.
  // File descriptor OS ka integer handle hota hai
  // jisse hum file ko identify kar sakte hain.
  const int descriptor = fileno(file.get());

  // Check kar rahe hain:
  // 1. File information successfully mili?
  // 2. Kya ye normal file hai, directory nahi?
  // 3. Kya file empty nahi hai?
  //
  // Inmein se koi bhi condition fail hui toh error.
  if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
      info.st_size <= 0) {
    throw std::runtime_error("Expected a nonempty regular GGUF file: " + path);
  }

  // GgufFile ka object create karo.
  GgufFile result;

  // File ka size bytes mein nikalo.
  const auto size = static_cast<size_t>(info.st_size);

  // mmap() file ko virtual memory mein map karta hai.
  //
  // nullptr = OS khud memory address decide karega.
  // size = kitne bytes map karne hain.
  // PROT_READ = sirf read kar sakte hain, modify nahi.
  // MAP_SHARED = mapping file ke saath shared rahegi.
  // descriptor = kaunsi file map karni hai.
  // 0 = file ke beginning se mapping start karo.
  void *mapping = mmap(nullptr, size, PROT_READ, MAP_SHARED, descriptor, 0);

  // Agar mmap fail hua toh MAP_FAILED return hota hai.
  if (mapping == MAP_FAILED) {
    throw std::runtime_error("Cannot map GGUF: " + path);
  }

  // Mapping ko result object mein save kar rahe hain.
  //
  // MappedBytes ka destructor mapping ko automatically unmap karega.
  // Isliye manually munmap() call karne ki zarurat nahi.
  result.mapping_ = MappedBytes(static_cast<uint8_t *>(mapping), Unmap{size});

  // OS ko hint de rahe hain ki file ko sequentially read kiya jayega.
  // Matlab generally data beginning se end ki taraf access hoga.
  madvise(mapping, size, MADV_SEQUENTIAL);

  // GGUF library ko mapped memory se metadata read karne do.
  //
  // no_alloc = true:
  // Tensor weights ke liye alag memory allocate mat karo.
  //
  // ctx = nullptr:
  // Abhi koi existing GGML context provide nahi kar rahe.
  //
  // Important: Is stage par hum tensor data copy nahi kar rahe.
  result.metadata_.reset(gguf_init_from_buffer(
      mapping, size, gguf_init_params{.no_alloc = true, .ctx = nullptr}));

  // Agar GGUF metadata successfully read nahi hua toh error.
  if (!result.metadata_) {
    throw std::runtime_error("Cannot read GGUF metadata: " + path);
  }

  // GGML tensor offsets ko increasing aur contiguous validate karta hai.
  // Lekin metadata-only mode mein humein extra check karna hai
  // ki last tensor ka actual data file ke andar fit hota hai ya nahi.

  // GGUF file mein total kitne tensors hain?
  const int64_t count = gguf_get_n_tensors(result.metadata_.get());

  // Metadata ka pointer nikalo.
  const auto *metadata = result.metadata_.get();

  // GGUF file mein tensor data kis byte position se start hota hai?
  const size_t data_offset = gguf_get_data_offset(metadata);

  // Agar file mein at least ek tensor present hai:
  if (count > 0) {

    // Last tensor ka starting offset nikalo.
    const size_t last = gguf_get_tensor_offset(metadata, count - 1);

    // Last tensor ka total size bytes mein nikalo.
    const size_t bytes = gguf_get_tensor_size(metadata, count - 1);

    // Check kar rahe hain ki last tensor file ke bahar toh nahi ja raha.
    //
    // data_offset = tensor data ka starting point
    // last = last tensor ka relative offset
    // bytes = tensor ka size
    //
    // Subtraction-based checks integer overflow se bachne mein help karte hain.
    if (data_offset > size || last > size - data_offset ||
        bytes > size - data_offset - last) {

      // Tensor ka data file ke available bytes se bada hai.
      // Matlab GGUF file incomplete ya corrupt ho sakti hai.
      throw std::runtime_error("GGUF tensor data extends past end of file: " +
                               path);
    }
  }

  // Successfully opened GGUF file ka path save karo.
  result.path_ = path;

  // Complete GgufFile object return karo.
  // Iske saath memory mapping aur metadata dono available rahenge.
  return result;
}

// GGUF metadata se STRING value read karta hai.
//
// key = metadata ki key
// fallback = key missing ho ya string na ho toh default value.
std::string GgufFile::GetString(const std::string &key,
                                const std::string &fallback) const {

  // Metadata mein key search karo.
  const int64_t id = gguf_find_key(metadata_.get(), key.c_str());

  // Key nahi mili ya uska type STRING nahi hai
  // toh fallback return kar do.
  if (id < 0 || gguf_get_kv_type(metadata_.get(), id) != GGUF_TYPE_STRING) {
    return fallback;
  }

  // Actual string value return karo.
  return gguf_get_val_str(metadata_.get(), id);
}

// GGUF metadata se unsigned integer read karta hai.
// Example: number of layers, context size, embedding dimensions etc.
uint64_t GgufFile::GetUnsigned(const std::string &key,
                               uint64_t fallback) const {

  // ReadNumber internally actual metadata type check karega
  // aur value ko uint64_t mein convert karega.
  return ReadNumber(metadata_.get(), key, fallback);
}

// GGUF metadata se floating-point value read karta hai.
// Example: model ka temperature ya RMS normalization epsilon.
float GgufFile::GetFloat(const std::string &key, float fallback) const {

  // Same generic ReadNumber function use kar rahe hain,
  // bas is baar expected return type float hai.
  return ReadNumber(metadata_.get(), key, fallback);
}

// GGUF file mein kisi particular tensor ko search karta hai.
//
// Example tensor names:
// token_embd.weight
// output.weight
// blk.0.attn_q.weight
//
// Tensor mila toh uski information return hogi.
// Nahi mila toh std::nullopt.
std::optional<GgufTensorInfo>
GgufFile::FindTensor(const std::string &name) const {

  // Metadata ka pointer nikalo.
  const gguf_context *metadata = metadata_.get();

  // GGUF file ke andar given tensor name search karo.
  // ID -1 ka matlab tensor nahi mila.
  const int64_t id = gguf_find_tensor(metadata, name.c_str());

  // Tensor missing hai toh empty optional return karo.
  if (id < 0) {
    return std::nullopt;
  }

  // Tensor ke dimensions/shape ka pointer nikalo.
  //
  // Example:
  // Tensor shape = [4096, 4096, 1, 1]
  //
  // GGML maximum 4 dimensions support karta hai.
  const int64_t *shape = gguf_get_tensor_ne(metadata, id);

  // Compile time check:
  // Ensure GGML_MAX_DIMS exactly 4 hai.
  static_assert(GGML_MAX_DIMS == 4);

  // Tensor ki complete information return karo.
  return GgufTensorInfo{

      // Tensor ka shape/dimensions.
      .dimensions = {shape[0], shape[1], shape[2], shape[3]},

      // Tensor ka data type.
      // Example: F32, F16, Q4_0, Q8_0 etc.
      .type = static_cast<GgmlType>(gguf_get_tensor_type(metadata, id)),

      // Tensor ka actual data memory mein kahan present hai?
      //
      // mapping_.get() = mapped file ka starting address
      // data_offset = tensor section ka starting offset
      // tensor_offset = is specific tensor ka offset
      //
      // In teeno ko add karke actual tensor data ka address milta hai.
      //
      // Important: Ye data copy nahi karta.
      // Sirf existing mapped memory ka pointer deta hai.
      .data = mapping_.get() + gguf_get_data_offset(metadata) +
              gguf_get_tensor_offset(metadata, id),

      // Tensor ka total size bytes mein.
      .nbytes = gguf_get_tensor_size(metadata, id),
  };
}

// Ye function tab use hota hai jab tensor ka hona compulsory hai.
//
// FindTensor() tensor missing hone par nullopt deta hai.
// RequireTensor() tensor missing hone par error throw karta hai.
GgufTensorInfo GgufFile::RequireTensor(const std::string &name) const {

  // Pehle tensor search karo.
  // Agar mil gaya toh uski information return kar do.
  if (auto tensor = FindTensor(name)) {
    return *tensor;
  }

  // Tensor nahi mila toh program ko error do.
  throw std::runtime_error("Missing GGUF tensor: " + name);
}

} // namespace cpuinfer