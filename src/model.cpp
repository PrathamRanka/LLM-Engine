#include "cpuinfer/model.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace cpuinfer {

namespace {

// GgufTensorInfo se TensorView construct karta hai.
// Tensor ka data copy nahi hota. Existing GGUF memory ke address aur
// metadata ko TensorView mein map kiya jaata hai.
TensorView ToTensorView(const GgufTensorInfo &info) {
  TensorView view;

  view.data = info.data; // Tensor ke actual data ka memory address.
  view.type = info.type; // Tensor ka storage format, jaise F32, F16 ya Q4_0.
  view.in_dim = info.dimensions[0]; // Tensor ka first dimension.
  view.out_dim = info.dimensions[1]; // Tensor ka second dimension.
  view.nbytes = info.nbytes; // Tensor ka total memory size in bytes.

  return view;
}

// Matrix tensor ka storage format aur dimensions validate karta hai.
// Unsupported format ya unexpected shape hone par exception throw hota hai.
void CheckMatrixShape(const TensorView &view, int64_t expected_in_dim,
                      int64_t expected_out_dim, const std::string &name) {

  // Inference engine currently sirf in numerical formats ko support karta hai.
  // Tensor ka format is list mein nahi mila toh computation safely proceed nahi kar sakti.
  constexpr std::array supported = {GgmlType::F32,  GgmlType::F16,
                                    GgmlType::Q4_0, GgmlType::Q8_0,
                                    GgmlType::Q4_K, GgmlType::Q6_K};

  // std::ranges::find supported formats mein current tensor type search karta hai.
  // Agar type list mein nahi hai, toh unsupported format error throw hota hai.
  if (std::ranges::find(supported, view.type) == supported.end()) {
    throw std::runtime_error("Unsupported weight format in " + name);
  }

  // Actual tensor dimensions ko expected dimensions ke saath compare karta hai.
  // Mismatch hone par error mein tensor ka actual aur expected shape dono show hote hain.
  if (view.in_dim != expected_in_dim || view.out_dim != expected_out_dim) {
    throw std::runtime_error("Tensor shape mismatch for " + name + ": got [" +
                             std::to_string(view.in_dim) + "," +
                             std::to_string(view.out_dim) + "], expected [" +
                             std::to_string(expected_in_dim) + "," +
                             std::to_string(expected_out_dim) + "]");
  }
}

// Normalization tensor ko validate karta hai.
// Norm weights expected dimension ke hone chahiye aur currently F32 format mein hone chahiye.
void CheckNormVector(const TensorView &view, int64_t expected_dim,
                     const std::string &name) {

  // Normalization weights ke liye abhi sirf F32 storage supported hai.
  if (view.type != GgmlType::F32) {
    throw std::runtime_error("Norm tensor must be F32: " + name);
  }

  // Norm tensor ek vector hona chahiye.
  // First dimension expected size aur second dimension 1 honi chahiye.
  if (view.in_dim != expected_dim || view.out_dim != 1) {
    throw std::runtime_error("Norm tensor shape mismatch for " + name);
  }
}

} // namespace

// GGUF file se complete model configuration aur weights ke references load karta hai.
// Metadata read karta hai, architecture validate karta hai aur har Transformer
// layer ke required tensors ko corresponding LayerWeights fields mein map karta hai.
ModelWeights ModelWeights::LoadFromGguf(const GgufFile &gguf) {
  ModelWeights weights;
  auto &cfg = weights.cfg; // ModelWeights ke andar stored configuration ka reference.

  // GGUF metadata se model architecture identify karta hai.
  // Agar architecture metadata available nahi hai, toh default "llama" assume hota hai.
  const std::string arch = gguf.GetString("general.architecture", "llama");

  // Architecture-specific metadata keys construct karne ke liye helper.
  // Example: arch = "qwen3" aur suffix = "embedding_length"
  // Result: "qwen3.embedding_length".
  auto arch_key = [&](const std::string &suffix) {
    return arch + "." + suffix;
  };

  // Model architecture ke dimensions GGUF metadata se read karta hai.
  // GetUnsigned metadata value return karta hai, aur missing key par default value use hoti hai.

  cfg.hidden_dim =
      static_cast<int32_t>(gguf.GetUnsigned(arch_key("embedding_length"), 0));

  cfg.ffn_dim = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("feed_forward_length"), 0));

  cfg.num_layers =
      static_cast<int32_t>(gguf.GetUnsigned(arch_key("block_count"), 0));

  cfg.num_q_heads = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("attention.head_count"), 0));

  // Agar KV heads ki metadata missing hai, toh Query heads ki count use hoti hai.
  // Ye Multi-Head Attention (MHA) configuration ke liye useful default hai.
  // GQA architectures mein actual KV head count separately specified hoti hai.
  cfg.num_kv_heads = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("attention.head_count_kv"), cfg.num_q_heads));

  // Head dimension read karta hai.
  // Agar metadata available nahi hai, toh hidden_dim / num_q_heads se calculate hota hai.
  cfg.head_dim = static_cast<int32_t>(gguf.GetUnsigned(
      arch_key("attention.key_length"),
      cfg.num_q_heads > 0 ? cfg.hidden_dim / cfg.num_q_heads : 0));

  // RoPE ke dimensions read karta hai.
  // Default full head dimension hai, yani poore attention head par RoPE apply hoga.
  const int32_t rope_dims = static_cast<int32_t>(
      gguf.GetUnsigned(arch_key("rope.dimension_count"), cfg.head_dim));

  // RoPE ki base frequency aur RMSNorm ka epsilon metadata se read karta hai.
  cfg.rope_theta = gguf.GetFloat(arch_key("rope.freq_base"), 10000.0f);

  cfg.rms_norm_eps =
      gguf.GetFloat(arch_key("attention.layer_norm_rms_epsilon"), 1e-6f);

  // Basic architecture validation.
  // Dimensions aur head counts positive hone chahiye.
  // Head dimension even hona chahiye, kyunki RoPE elements ko pairs mein rotate karta hai.
  // Query heads ki count KV heads se divisible honi chahiye, jo supported GQA grouping
  // ke liye required hai.
  if (cfg.hidden_dim <= 0 || cfg.ffn_dim <= 0 || cfg.num_layers <= 0 ||
      cfg.num_q_heads <= 0 || cfg.num_kv_heads <= 0 || cfg.head_dim <= 0 ||
      (cfg.head_dim % 2 != 0) || (cfg.num_q_heads % cfg.num_kv_heads != 0)) {
    throw std::runtime_error("Invalid model hyperparameters in GGUF");
  }

  // Current implementation sirf full-dimensional RoPE support karti hai.
  // Partial RoPE mein head dimension ka sirf ek portion rotate hota hai,
  // jiska support abhi implement nahi hua hai.
  if (rope_dims != cfg.head_dim) {
    throw std::runtime_error(
        "Partial RoPE (rope_dims != head_dim) is not yet supported");
  }

  // Attention projection biases currently supported nahi hain.
  // Q bias tensor milne par model loading reject hoti hai.
  // Qwen2 jaise architectures mein attention biases present ho sakte hain.
  if (gguf.FindTensor("blk.0.attn_q.bias")) {
    throw std::runtime_error(
        "Models with Q/K/V attention biases (e.g. Qwen2) are not yet "
        "supported");
  }

  // Architecture ke basis par RoPE pairing convention select karta hai.
  // Qwen3 ke liye split-half NEOX pairing, baaki supported architecture ke liye NORM.
  cfg.rope_type = (arch == "qwen3") ? RopeType::NEOX : RopeType::NORM;

  // Token embedding matrix locate karke TensorView mein map karta hai.
  // Ye matrix token IDs ko hidden-dimensional vectors mein convert karti hai.
  weights.token_embd = ToTensorView(gguf.RequireTensor("token_embd.weight"));

  // Embedding matrix ke output dimension se vocabulary size derive karta hai.
  cfg.vocab_size = static_cast<int32_t>(weights.token_embd.out_dim);

  // Vocabulary size valid aur positive honi chahiye.
  if (cfg.vocab_size <= 0) {
    throw std::runtime_error("Invalid vocab size in token_embd.weight");
  }

  // Embedding matrix ka expected shape validate karta hai.
  // Input dimension = hidden_dim, output dimension = vocab_size.
  CheckMatrixShape(weights.token_embd, cfg.hidden_dim, cfg.vocab_size,
                   "token_embd.weight");

  // Final output normalization tensor load aur validate karta hai.
  // Ye final hidden representation ko normalize karne ke liye use hota hai.
  weights.output_norm = ToTensorView(gguf.RequireTensor("output_norm.weight"));
  CheckNormVector(weights.output_norm, cfg.hidden_dim, "output_norm.weight");

  // Language Model Head ka output projection tensor locate karta hai.
  // Ye final hidden representation ko vocabulary-sized logits mein project karta hai.
  if (const auto output_tensor = gguf.FindTensor("output.weight")) {
    weights.lm_head = ToTensorView(*output_tensor);

    // LM head ka expected matrix shape validate karta hai.
    CheckMatrixShape(weights.lm_head, cfg.hidden_dim, cfg.vocab_size,
                     "output.weight");
  } else {
    // Agar separate output.weight available nahi hai, toh token embedding matrix
    // ko LM head ke roop mein reuse karta hai. Is arrangement ko weight tying kehte hain.
    weights.lm_head = weights.token_embd;
  }

  // First Transformer layer mein QK-Norm tensors ki presence check karta hai.
  // Agar Query normalization tensor present hai, toh model QK-Norm enabled maana jaata hai.
  cfg.has_qk_norm = gguf.FindTensor("blk.0.attn_q_norm.weight").has_value();

  // Model ki total Transformer layers ke liye storage allocate karta hai.
  // Har index corresponding Transformer block ke weights represent karega.
  weights.layers.resize(static_cast<size_t>(cfg.num_layers));

  // Har Transformer layer ke tensors ko sequentially locate aur validate karta hai.
  for (int32_t layer_idx = 0; layer_idx < cfg.num_layers; ++layer_idx) {

    // Current layer ke tensor names ka common prefix construct karta hai.
    // Example: layer_idx = 0 => "blk.0."
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    auto &layer = weights.layers[static_cast<size_t>(layer_idx)];

    // Matrix tensors load karne ke liye local helper function.
    // Suffix se complete tensor name construct hota hai, GGUF se tensor locate hota hai
    // aur expected input/output dimensions validate kiye jaate hain.
    auto matrix = [&](const char *suffix, int64_t in, int64_t out) {
      const std::string name = prefix + suffix;
      const TensorView view = ToTensorView(gguf.RequireTensor(name));

      // Tensor ka storage format aur matrix dimensions validate karta hai.
      CheckMatrixShape(view, in, out, name);
      return view;
    };

    // Normalization vectors load karne ke liye helper function.
    // Ye tensor locate karta hai aur expected vector dimension validate karta hai.
    auto norm = [&](const char *suffix, int64_t dim) {
      const std::string name = prefix + suffix;
      const TensorView view = ToTensorView(gguf.RequireTensor(name));

      // Norm tensor ka F32 format aur expected shape validate karta hai.
      CheckNormVector(view, dim, name);
      return view;
    };

    // Attention sublayer ke normalization weights load karta hai.
    layer.attn_norm = norm("attn_norm.weight", cfg.hidden_dim);

    // Query, Key aur Value projection matrices load karta hai.
    // Ye hidden representation se attention ke Q, K aur V vectors generate karte hain.
    layer.w_q = matrix("attn_q.weight", cfg.hidden_dim, cfg.q_dim());
    layer.w_k = matrix("attn_k.weight", cfg.hidden_dim, cfg.kv_dim());
    layer.w_v = matrix("attn_v.weight", cfg.hidden_dim, cfg.kv_dim());

    // Attention output projection matrix load karta hai.
    // Concatenated attention heads ko original hidden dimension mein project karta hai.
    layer.w_o = matrix("attn_output.weight", cfg.q_dim(), cfg.hidden_dim);

    // QK-Norm enabled hone par Query aur Key normalization weights bhi load karta hai.
    // Ye tensors individual attention heads ke dimensions ke according validate hote hain.
    if (cfg.has_qk_norm) {
      layer.q_norm = norm("attn_q_norm.weight", cfg.head_dim);
      layer.k_norm = norm("attn_k_norm.weight", cfg.head_dim);
    }

    // FFN sublayer ke normalization weights load karta hai.
    layer.ffn_norm = norm("ffn_norm.weight", cfg.hidden_dim);

    // SwiGLU FFN ke three projection matrices load karta hai.
    // Gate aur Up projections hidden_dim se ffn_dim mein transform karte hain.
    // Down projection intermediate representation ko hidden_dim mein project karta hai.
    layer.w_gate = matrix("ffn_gate.weight", cfg.hidden_dim, cfg.ffn_dim);
    layer.w_up = matrix("ffn_up.weight", cfg.hidden_dim, cfg.ffn_dim);
    layer.w_down = matrix("ffn_down.weight", cfg.ffn_dim, cfg.hidden_dim);
  }

  // Saare metadata, tensor references aur layer weights successfully load
  // aur validate hone ke baad complete ModelWeights object return karta hai.
  return weights;
}

} // namespace cpuinfer