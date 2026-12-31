#ifndef CPUINFER_MODEL_HPP_
#define CPUINFER_MODEL_HPP_

#include <cstdint>
#include <vector>

#include "cpuinfer/gguf.hpp"

namespace cpuinfer {

// RoPE (Rotary Positional Embedding) mein Query aur Key vectors ke elements
// ko pairs mein kaise group aur rotate kiya jayega, ye enum define karta hai.
enum class RopeType {
  NEOX = 0, // Split-half pairing: (j, j + head_dim/2).
              // Is format mein vector ke first aur second half ke elements pair bante hain.
              // Qwen3 aur GPT-NeoX jaise architectures mein use hota hai.

  NORM = 1, // Adjacent pairing: (2j, 2j+1).
              // Is format mein consecutive elements ek pair banate hain.
              // Llama GGUF models mein commonly use hota hai.
};

// Model ki architecture aur inference-related configuration store karta hai.
// Ye configuration GGUF metadata se derive hoti hai aur model execution ke
// different stages mein dimensions aur operations determine karne ke kaam aati hai.
struct ModelConfig {
  int32_t vocab_size = 0; // Model ki vocabulary mein total available tokens ki count.
                          // Har token ko ek unique token ID assign hoti hai.

  int32_t hidden_dim = 0; // Hidden representation ka dimension.
                          // Har token ko Transformer layers ke andar isi size ke vector
                          // ke through represent aur process kiya jaata hai.

  int32_t ffn_dim = 0; // Feed Forward Network (FFN) ka intermediate dimension.
                       // FFN processing ke dauraan hidden representation ko temporarily
                       // larger dimension mein project kiya jaata hai.

  int32_t num_layers = 0; // Model ke andar total Transformer layers/blocks ki count.

  int32_t num_q_heads = 0; // Multi-Head Attention mein total Query heads ki count.
                           // Har head independently attention computation perform karta hai.

  int32_t num_kv_heads = 0; // Key aur Value heads ki total count.
                            // GQA mein multiple Query heads ek KV head share kar sakte hain.

  int32_t head_dim = 0; // Har individual attention head ka vector dimension.
                       // Example: 1024 hidden dimension aur 8 heads hone par
                       // head_dim = 1024 / 8 = 128 ho sakta hai.

  float rope_theta = 10000.0f; // RoPE ka base frequency parameter.
                               // Is value se positional rotation ke different
                               // frequency components calculate kiye jaate hain.

  float rms_norm_eps = 1e-6f; // RMSNorm mein numerical stability maintain karne ke liye
                             // denominator mein add ki jaane wali small epsilon value.

  RopeType rope_type = RopeType::NEOX; // Model mein use hone wala RoPE pairing convention.
                                       // Iski actual value model architecture aur GGUF
                                       // metadata ke according determine hoti hai.

  bool has_qk_norm = false; // Indicates whether Query aur Key par separate normalization
                            // apply hoti hai. Qwen3 jaise architectures mein QK-Norm
                            // configuration available ho sakti hai.

  // Total Query dimension calculate karta hai.
  // Formula: Number of Query heads * Dimension per head.
  // Example: 16 Query heads * 128 = 2048.
  int32_t q_dim() const { return num_q_heads * head_dim; }

  // Total Key/Value dimension calculate karta hai.
  // Formula: Number of KV heads * Dimension per head.
  // Example: 8 KV heads * 128 = 1024.
  int32_t kv_dim() const { return num_kv_heads * head_dim; }
};

// TensorView ek existing tensor ke memory region ko represent karta hai.
// Ismein tensor ka data copy nahi hota. Ye uske memory address aur metadata
// ka reference maintain karta hai, jisse inference operations directly
// mapped model weights access kar sakte hain.
struct TensorView {
  const void *data = nullptr; // Tensor ke actual data ka memory address.
                              // void pointer hone ki wajah se underlying data type
                              // explicitly specify nahi hota.
                              // const ensure karta hai ki is reference ke through
                              // original tensor data modify nahi kiya ja sakta.

  GgmlType type = GgmlType::F32; // Tensor ka underlying numerical/storage format.
                                // Examples: F32, F16, Q4_0.
                                // Iske basis par tensor data ko correctly interpret
                                // aur computation ke liye decode kiya jaata hai.

  int64_t in_dim = 0;  // Matrix/tensor ka input dimension.
                       // Projection operations mein input vector ka expected size
                       // represent karta hai.

  int64_t out_dim = 0; // Matrix/tensor ka output dimension.
                       // Projection operation ke baad resulting vector ka size
                       // represent karta hai.

  size_t nbytes = 0; // Tensor ke underlying memory region ka total size in bytes.
                     // Example: 1024 F32 elements = 1024 * 4 = 4096 bytes.

  // Tensor data ko const float pointer ke form mein expose karta hai.
  // Ye sirf pointer cast karta hai, underlying data ko F32 mein convert nahi karta.
  // Isliye ise tabhi use karna chahiye jab tensor ka actual storage format F32 ho.
  const float *f32() const { return static_cast<const float *>(data); }
};

// Ek Transformer layer ke learnable weights aur normalization parameters
// ke references ko group karta hai.
//
// Har Transformer layer ke apne independent weights hote hain.
// Ye structure attention aur Feed Forward Network dono ke required
// tensors ko ek common interface ke through access karne deta hai.
struct LayerWeights {
  TensorView attn_norm; // Attention sublayer se pehle apply hone wale RMSNorm ke weights.
                        // Input hidden representation ko normalize karne ke liye use hota hai.
                        // Shape: [hidden_dim]

  TensorView w_q; // Query projection matrix.
                  // Hidden representation ko Query vectors mein transform karta hai.
                  // Shape: [q_dim, hidden_dim]

  TensorView w_k; // Key projection matrix.
                  // Hidden representation ko Key vectors mein transform karta hai.
                  // Shape: [kv_dim, hidden_dim]

  TensorView w_v; // Value projection matrix.
                  // Hidden representation ko Value vectors mein transform karta hai.
                  // Shape: [kv_dim, hidden_dim]

  TensorView w_o; // Attention output projection matrix.
                  // Multiple attention heads ke concatenated output ko
                  // original hidden dimension mein project karta hai.
                  // Shape: [hidden_dim, q_dim]

  TensorView q_norm; // Query heads ke liye optional normalization weights.
                     // QK-Norm enabled architectures mein har Query head ke
                     // representation ko normalize karne ke liye use hota hai.
                     // Shape: [head_dim]

  TensorView k_norm; // Key heads ke liye optional normalization weights.
                     // QK-Norm enabled architectures mein Key representations
                     // ko normalize karne ke liye use hota hai.
                     // Shape: [head_dim]

  TensorView ffn_norm; // Feed Forward Network se pehle apply hone wale RMSNorm weights.
                       // Attention sublayer ke baad FFN processing se pehle
                       // hidden representation ko normalize karta hai.
                       // Shape: [hidden_dim]

  TensorView w_gate; // SwiGLU Feed Forward Network ka gate projection matrix.
                     // Input representation ko gating branch mein project karta hai.
                     // Is branch ka output activation ke baad up projection ke
                     // output ke saath element-wise combine hota hai.
                     // Shape: [ffn_dim, hidden_dim]

  TensorView w_up; // SwiGLU Feed Forward Network ka up projection matrix.
                   // Input hidden representation ko larger intermediate dimension
                   // mein project karta hai.
                   // Shape: [ffn_dim, hidden_dim]

  TensorView w_down; // FFN ka down projection matrix.
                     // Intermediate representation ko original hidden dimension
                     // mein project karta hai.
                     // Shape: [hidden_dim, ffn_dim]
};

// Complete model ki configuration aur tensor references ko represent karta hai.
// Is structure mein embeddings, final normalization, language model head
// aur individual Transformer layers ke weights grouped hote hain.
struct ModelWeights {
  ModelConfig cfg; // Model ki architecture-related configuration.
                   // Ismein vocabulary size, hidden dimension, attention heads,
                   // layer count aur RoPE parameters included hain.

  TensorView token_embd; // Token embedding matrix.
                         // Input token IDs ko corresponding hidden-dimensional
                         // embedding vectors mein map karta hai.
                         // Shape: [vocab_size, hidden_dim]

  TensorView output_norm; // Final Transformer layer ke output par apply hone wale
                          // RMSNorm ke learnable weights.
                          // Normalized hidden representation ko LM head tak
                          // pass karne se pehle use hota hai.
                          // Shape: [hidden_dim]

  TensorView lm_head; // Language Model Head projection matrix.
                      // Final hidden representation ko vocabulary-sized logits
                      // mein project karta hai, jinke basis par next-token
                      // prediction perform hoti hai.
                      // Shape: [vocab_size, hidden_dim]
                      // Weight tying enabled hone par ye token_embd ke same
                      // underlying tensor ko reference kar sakta hai.

  std::vector<LayerWeights> layers; // Model ki saari Transformer layers ke weights.
                                    // Har vector element ek layer ke attention aur
                                    // FFN weights ko represent karta hai.
                                    // Example: num_layers = 28 hone par vector
                                    // mein 28 LayerWeights objects honge.

  // Existing GGUF file se model configuration aur tensor references construct karta hai.
  // Input: gguf, an already opened and parsed GGUF file.
  // Output: ModelWeights containing the model configuration and mapped tensor references.
  //
  // TensorView ke through existing tensor memory ko reference kiya jaata hai,
  // isliye complete weight data ko dobara allocate ya copy karna necessary nahi hai.
  static ModelWeights LoadFromGguf(const GgufFile &gguf);
};

} // namespace cpuinfer

#endif // CPUINFER_MODEL_HPP_