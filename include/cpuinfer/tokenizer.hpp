// This file defines the Tokenizer interface, which converts user-provided text
// into token IDs for LLM inference and converts generated token IDs back into readable text.
// It also manages the loaded tokenizer model and detects special tokens like EOS.

#ifndef CPUINFER_TOKENIZER_HPP_
#define CPUINFER_TOKENIZER_HPP_

// Standard C++ libraries
#include <cstdint>     // Fixed-width integer types, e.g. int32_t
#include <memory>      // Smart pointers (unique_ptr) for automatic memory management
#include <string>      // std::string
#include <string_view> // Lightweight, non-owning view of a string
#include <vector>      // Dynamic arrays, used here to store token IDs

// Forward declarations from llama.cpp.
//
// Hum poori llama.cpp definitions yahan include nahi kar rahe.
// Sirf compiler ko bata rahe hain ki ye structs exist karte hain.
// Isse unnecessary header dependencies avoid hoti hain.
struct llama_model;
struct llama_vocab;

namespace cpuinfer {

// GGUF model file ko represent karne wali class.
// Iski actual implementation GgufFile ki header/source file mein hogi.
class GgufFile {

};

// Tokenizer ka kaam:
// 1. Input text ko numerical token IDs mein convert karna (Encode).
// 2. Token IDs ko wapas readable text mein convert karna (Decode).
// 3. Check karna ki token EOS (End Of Sequence) hai ya nahi.
//
// LLM directly normal English/Hindi text process nahi karta.
// Woh token IDs ke through input aur output handle karta hai.
class Tokenizer {
public:

  // GGUF file se tokenizer initialize/create karta hai.
  //
  // FromGguf ek static factory method hai.
  // Static ka matlab: object banaye bina class ke through call kar sakte hain.
  //
  // Example:
  // auto tokenizer = Tokenizer::FromGguf(gguf_file);
  //
  // Model ki vocabulary aur tokenizer configuration load karne
  // ke liye llama.cpp ka backend use kiya jayega.
  static Tokenizer FromGguf(const GgufFile &file);


  // ENCODING:
  // Normal text ko token IDs mein convert karta hai.
  //
  // Example:
  // Input:  "Hello world"
  // Output: [9707, 1879] (illustrative token IDs)
  //
  // std::string_view input string ki copy nahi banata.
  // const function ka matlab ye method Tokenizer object ko modify nahi karega.
  std::vector<int32_t> Encode(std::string_view text) const;


  // DECODING:
  // Ek token ID ko uske corresponding text representation mein convert karta hai.
  //
  // Example:
  // Input:  9707
  // Output: "Hello" (illustrative)
  //
  // Note: Ye single token decode karta hai, complete sequence nahi.
  std::string DecodeToken(int32_t id) const;


  // EOS CHECK:
  // Check karta hai ki given token ID end-of-sequence token hai ya nahi.
  //
  // LLM generation mein EOS ka matlab hota hai ki model ne
  // apna response complete kar diya hai.
  //
  // Example:
  // if (tokenizer.IsEos(token_id)) {
  //     break; // Generation stop kar do
  // }
  bool IsEos(int32_t id) const;


private:

  // Custom deleter for llama_model.
  //
  // llama_model ek C-style resource hai jo llama.cpp allocate karta hai.
  // Usko properly release karne ke liye llama.cpp ka corresponding
  // cleanup function call karna zaroori hai.
  //
  // unique_ptr automatically FreeModel ko call karega
  // jab model_ destroy hoga.
  struct FreeModel {
    void operator()(llama_model *model) const noexcept;
  };


  // Private constructor:
  // Tokenizer ko directly bahar se construct nahi kar sakte.
  //
  // Sirf class ke internal factory method FromGguf() ke through
  // properly initialized Tokenizer create hoga.
  //
  // unique_ptr owns the llama_model and automatically manages its lifetime.
  explicit Tokenizer(std::unique_ptr<llama_model, FreeModel> model);


  // Loaded llama_model se vocabulary ka pointer retrieve karta hai.
  //
  // Vocabulary mein tokenizer ke token definitions aur mappings hoti hain.
  // Example:
  // "Hello" -> token ID
  // token ID -> token representation
  //
  // const llama_vocab* ka matlab vocabulary ko modify nahi kar sakte.
  const llama_vocab *vocab() const;


  // Actual loaded llama.cpp model ka ownership yahan stored hai.
  //
  // unique_ptr ensure karta hai ki model ki memory automatically
  // release ho jab Tokenizer object destroy hota hai.
  //
  // FreeModel custom deleter decide karta hai ki model ka cleanup
  // kaise hoga.
  std::unique_ptr<llama_model, FreeModel> model_;


  // Special EOS token IDs.
  //
  // -1 means ID abhi initialize nahi hua.
  //
  // end_of_text_id_:
  // Text generation ke end ko represent karne wala token ID.
  int32_t end_of_text_id_ = -1;


  // im_end_id_:
  // Chat/instruction formats mein message end represent karne wala
  // special token ID (e.g. <|im_end|>).
  //
  // EOS aur IM_END related concepts hain, lekin necessarily same nahi.
  int32_t im_end_id_ = -1;

};

} // namespace cpuinfer

#endif // CPUINFER_TOKENIZER_HPP_
