
// This file implements the Tokenizer using llama.cpp and vocabulary loaded from a GGUF model.
// It converts input text into token IDs, decodes generated token IDs into text,
// detects special ending tokens, and manages the tokenizer model's memory.

#include "cpuinfer/tokenizer.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cpuinfer/gguf.hpp"
#include "llama.h"

using namespace std;

namespace cpuinfer {

// ---------------------------------------------------------
// 1. CUSTOM MEMORY CLEANUP
// ---------------------------------------------------------

// llama.cpp model ko release karne ke liye llama_model_free() call karna padta hai.
//
// Ye custom deleter hai, jo unique_ptr automatically call karega
// jab model ki lifetime end hogi.
// Isse manually memory free karne ki zaroorat nahi padti.
void Tokenizer::FreeModel::operator()(llama_model *model) const noexcept {
  llama_model_free(model);
}


// ---------------------------------------------------------
// 2. TOKENIZER CONSTRUCTOR
// ---------------------------------------------------------

// Constructor loaded llama_model ka ownership receive karta hai.
//
// move() ownership transfer karta hai unique_ptr mein.
// Ab Tokenizer object model ki memory manage karega.
//
// Constructor special tokens ke numerical IDs bhi identify karta hai:
// - <|endoftext|>
// - <|im_end|>
Tokenizer::Tokenizer(unique_ptr<llama_model, FreeModel> model)
    : model_(move(model)) {

  // Special end-of-text token ko numerical token ID mein convert karo.
  const auto end_of_text = Encode("<|endoftext|>");

  // Agar exactly ek token mila, toh uska ID store kar lo.
  if (end_of_text.size() == 1) {
    end_of_text_id_ = end_of_text.front();
  }

  // Chat message ending token ko identify karo.
  const auto im_end = Encode("<|im_end|>");

  if (im_end.size() == 1) {
    im_end_id_ = im_end.front();
  }
}


// ---------------------------------------------------------
// 3. LOAD TOKENIZER FROM GGUF
// ---------------------------------------------------------

// GGUF file se tokenizer initialize karta hai.
//
// Humein yahan complete model weights load nahi karne.
// Sirf vocabulary aur tokenizer configuration chahiye.
//
// Isliye vocab_only = true set kiya gaya hai.
Tokenizer Tokenizer::FromGguf(const GgufFile &file) {

  // llama.cpp ke default model loading parameters.
  auto params = llama_model_default_params();

  // Sirf vocabulary load karo, neural network weights nahi.
  params.vocab_only = true;

  // GPU par model layers load nahi karni.
  params.n_gpu_layers = 0;

  // GGUF metadata ke through llama.cpp model initialize karo.
  //
  // unique_ptr automatically loaded model ki memory manage karega.
  unique_ptr<llama_model, FreeModel> model(llama_model_init_from_user(
      file.metadata_.get(), nullptr, nullptr, params));

  // Agar vocabulary/model load nahi hua toh exception throw karo.
  if (!model) {
    throw runtime_error("Cannot load GGUF vocabulary: " + file.path_);
  }

  // Successfully loaded model ka ownership Tokenizer ko transfer karo.
  return Tokenizer(move(model));
}


// ---------------------------------------------------------
// 4. GET MODEL VOCABULARY
// ---------------------------------------------------------

// Loaded llama_model se vocabulary retrieve karta hai.
//
// Vocabulary mein token definitions aur token-to-ID mappings hoti hain.
//
// model_.get() raw pointer return karta hai.
// Yahan ownership transfer nahi hota.
const llama_vocab *Tokenizer::vocab() const {
  return llama_model_get_vocab(model_.get());
}


// ---------------------------------------------------------
// 5. ENCODE: TEXT -> TOKEN IDs
// ---------------------------------------------------------

// User ke input text ko numerical token IDs mein convert karta hai.
//
// Example (illustrative):
// Input:  "Hello world"
// Output: [9707, 1879]
//
// Actual token IDs model ki vocabulary par depend karte hain.
vector<int32_t> Tokenizer::Encode(string_view text) const {

  // Empty input hai toh empty vector return karo.
  if (text.empty()) {
    return {};
  }

  // llama_tokenize() input length int32_t mein accept karta hai.
  // Maximum limit exceed hone par input reject karo.
  if (text.size() > numeric_limits<int32_t>::max()) {
    throw length_error("Prompt is too large to tokenize");
  }

  // Input string ki length ko int32_t mein convert karo.
  const int32_t length = static_cast<int32_t>(text.size());

  // Initially input size jitni capacity ka token buffer allocate karo.
  //
  // Is vector mein tokenizer numerical token IDs store karega.
  vector<int32_t> tokens(text.size());

  // Lambda function actual tokenization operation perform karta hai.
  // a small function written right where it is used it will see there current values not there copies
  // llama_tokenize() text ko vocabulary ke according token IDs mein convert karta hai.
  auto tokenize = [&] {
    return llama_tokenize(vocab(), text.data(), length, tokens.data(),
                          static_cast<int32_t>(tokens.size()),
                          /*add_special=*/false, /*parse_special=*/true); // dont want any special token at start add_bos_token = false, recognise control token like i am end 
  };

  // First tokenization attempt.
  int32_t count = tokenize();

  // INT32_MIN ko negate karne se integer overflow ho sakta hai.
  // Isliye pehle explicitly check kar rahe hain.
  if (count == numeric_limits<int32_t> ::min()) {
    throw length_error("Prompt has too many tokens");
  }

  // Negative return value ka matlab provided buffer chhota tha.
  //
  // llama_tokenize() negative count ke through required buffer size batata hai.
  if (count < 0) {

    // Required capacity ke according vector resize karo.
    tokens.resize(static_cast<size_t>(-count));

    // Larger buffer ke saath tokenization dobara perform karo.
    count = tokenize();
  }

  // Second attempt bhi fail hua toh error throw karo.
  if (count < 0) {
    throw runtime_error("Could not tokenize prompt");
  }

  // Extra allocated elements remove karke actual token count rakho.
  tokens.resize(static_cast<size_t>(count));

  // Final numerical token IDs return karo.
  return tokens;
}


// ---------------------------------------------------------
// 6. DECODE: TOKEN ID -> TEXT
// ---------------------------------------------------------

// Ek numerical token ID ko readable text representation mein convert karta hai.
//
// Example (illustrative):
// Input:  9707
// Output: "Hello"
//
// Note: Ye single token decode karta hai, complete sequence nahi.
string Tokenizer::DecodeToken(int32_t id) const {

  // Check karo ki token ID valid vocabulary range mein hai ya nahi.
  //
  // Invalid ID ke liye empty string return karo.
  if (id < 0 || id >= llama_vocab_n_tokens(vocab())) {
    return {};
  }

  // Initially 64 bytes ka temporary buffer allocate karo.
  //
  // array fixed-size container hai.
  // Iska size compile time par decide hota hai.
  array<char, 64> buffer;

  // Token ID ko corresponding text piece mein convert karo.
  //
  // lstrip = 0: Leading whitespace remove nahi karni.
  // special = true: Special tokens ko bhi decode karna hai.
  const int32_t length = llama_token_to_piece(
      vocab(), id, buffer.data(), static_cast<int32_t>(buffer.size()),
      /*lstrip=*/0, /*special=*/true);

  // Non-negative length means token successfully buffer mein fit ho gaya.
  if (length >= 0) {

    // Buffer se exactly length bytes ki string create karo.
    return string(buffer.data(), static_cast<size_t>(length));
  }

  // -------------------------------------------------------
  // BUFFER TOO SMALL: RETRY WITH REQUIRED SIZE
  // -------------------------------------------------------

  // Negative return value indicate karta hai ki buffer chhota tha.
  // Its absolute value tells us the exact number of bytes required.
  //
  // Ab required size ki string allocate karenge.
  string piece(static_cast<size_t>(-length), '\0');

  // Token ko larger buffer mein dobara decode karo.
  //
  // Agar returned length expected length se match nahi karti,
  // toh decoding failure consider karo.
  if (llama_token_to_piece(vocab(), id, piece.data(), -length, 0, true) !=
      -length) {
    throw runtime_error("Could not decode vocabulary piece");
  }

  // Successfully decoded text return karo.
  return piece;
}


// ---------------------------------------------------------
// 7. CHECK EOS: END OF SEQUENCE
// ---------------------------------------------------------

// Check karta hai ki given token ID generation-ending token hai ya nahi.
//
// LLM generation mein ending tokens detect karna important hai.
// Inke milne par generation stop karne ka decision liya ja sakta hai.
//
// Yahan 3 possible ending tokens check ho rahe hain:
// 1. Vocabulary ka standard EOS token.
// 2. <|endoftext|>
// 3. <|im_end|>
bool Tokenizer::IsEos(int32_t id) const {

  // Negative IDs invalid hain.
  //
  // Valid ID ko teeno ending tokens ke against compare karo.
  return id >= 0 && (id == llama_vocab_eos(vocab()) || id == end_of_text_id_ ||
                     id == im_end_id_);
}

} // namespace cpuinfer
