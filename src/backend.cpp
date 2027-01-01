#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpuinfer/backend.hpp"

namespace cpuinfer {

// RoPE (Rotary Positional Embedding) ke liye precomputed
// sine aur cosine values ki lookup tables generate karta hai.
//
// Har token position aur har frequency pair ke liye sin(angle)
// aur cos(angle) calculate hote hain. In values ko inference ke
// time repeatedly calculate karne ki jagah directly lookup kiya ja sakta hai.
RopeTable RopeTable::build(int32_t max_pos, int32_t head_dim, float theta) {
  RopeTable table;

  // RoPE mein head dimension ke elements ko pairs mein process kiya jaata hai.
  // Isliye total independent rotation pairs = head_dim / 2.
  table.half_dim = head_dim / 2;

  // Har position ke liye half_dim cosine aur sine values store hongi.
  // Total elements = max_pos * half_dim.
  table.cos_table.resize(static_cast<size_t>(max_pos) * table.half_dim);
  table.sin_table.resize(static_cast<size_t>(max_pos) * table.half_dim);

  // Har rotation pair ki inverse frequency calculate karne ke liye array.
  // Double precision intermediate calculations mein numerical error reduce karti hai.
  std::vector<double> inv_freq(table.half_dim);

  for (int32_t pair = 0; pair < table.half_dim; ++pair) {

    // RoPE frequency ka exponent calculate karta hai.
    // Formula: exponent = 2 * pair / head_dim.
    const double exponent =
        (2.0 * static_cast<double>(pair)) / static_cast<double>(head_dim);

    // Inverse frequency = 1 / theta^exponent.
    // Different pairs ko different rotation frequencies milti hain.
    inv_freq[pair] = 1.0 / std::pow(static_cast<double>(theta), exponent);
  }

  // Har possible token position ke liye rotation values precompute karta hai.
  for (int32_t pos = 0; pos < max_pos; ++pos) {

    // Current position ki cosine/sine table ka starting index.
    // Har position ke paas exactly half_dim values hoti hain.
    const size_t row_base = static_cast<size_t>(pos) * table.half_dim;

    for (int32_t pair = 0; pair < table.half_dim; ++pair) {

      // Rotation angle = token position * pair ki inverse frequency.
      const double angle = static_cast<double>(pos) * inv_freq[pair];

      // Calculated trigonometric values ko corresponding table positions par store karta hai.
      // Final values float format mein store hoti hain to reduce memory usage.
      table.cos_table[row_base + pair] = static_cast<float>(std::cos(angle));
      table.sin_table[row_base + pair] = static_cast<float>(std::sin(angle));
    }
  }

  // Fully populated lookup table return karta hai.
  return table;
}

namespace {

// RMSNorm (Root Mean Square Normalization) ka scalar CPU implementation.
//
// Har input row ko independently normalize karta hai.
// Formula:
// RMS(x) = sqrt(sum(x[i]^2) / dim + eps)
// output[i] = x[i] / RMS(x) * weight[i]
//
// Yahan weight learnable RMSNorm parameters hain.
void scalar_rmsnorm(float *out, const float *input, const float *weight,
                    int32_t num_rows, int32_t dim, float eps) {

  // Har token/vector ko independently process karta hai.
  for (int32_t row = 0; row < num_rows; ++row) {

    // Current input aur output row ke starting memory addresses.
    // Row-major layout mein har row ke dim elements contiguous hote hain.
    const float *in_row = input + static_cast<size_t>(row) * dim;
    float *out_row = out + static_cast<size_t>(row) * dim;

    // Current vector ke elements ke squared values ka sum calculate karta hai.
    // Double precision accumulation rounding error ko reduce karti hai.
    double sum_sq = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
      const double val = static_cast<double>(in_row[i]);
      sum_sq += val * val;
    }

    // Inverse RMS calculate karta hai.
    // 1/RMS se multiply karna division ke equivalent hai.
    // Epsilon zero denominator aur numerical instability se protect karta hai.
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) +
                                           static_cast<double>(eps)));

    // Normalized value ko corresponding learnable weight se multiply karta hai.
    for (int32_t i = 0; i < dim; ++i) {
      out_row[i] = in_row[i] * inv_rms * weight[i];
    }
  }
}

// RoPE ko input vectors par apply karta hai.
//
// Har token position aur attention head ke Query/Key vector elements
// ko rotation formula ke according update karta hai.
// RopeType decide karta hai ki elements ki pairing kaise hogi.
void scalar_rope(float *vecs, int32_t num_tokens, int32_t num_heads,
                 int32_t head_dim, const int32_t *positions,
                 const RopeTable &table, RopeType type) {

  const int32_t half_dim = head_dim / 2;

  // Batch ke har token ko process karta hai.
  for (int32_t tok = 0; tok < num_tokens; ++tok) {

    // Current token ki actual sequence position.
    // Ye batch index se different ho sakti hai.
    const int32_t pos = positions[tok];

    // Current position ki precomputed cosine aur sine values access karta hai.
    const float *cos_row =
        table.cos_table.data() + static_cast<size_t>(pos) * half_dim;
    const float *sin_row =
        table.sin_table.data() + static_cast<size_t>(pos) * half_dim;

    // Current token ke saare attention heads process karta hai.
    for (int32_t head = 0; head < num_heads; ++head) {

      // Current token aur head ke vector ka starting address.
      // Layout: [num_tokens, num_heads, head_dim].
      float *head_vec =
          vecs + (static_cast<size_t>(tok) * num_heads + head) * head_dim;

      if (type == RopeType::NEOX) {

        // NEOX format mein first half aur second half ke elements pair bante hain.
        // Pair: (pair, pair + half_dim).
        for (int32_t pair = 0; pair < half_dim; ++pair) {

          // Rotation se pehle original values preserve karta hai.
          const float x0 = head_vec[pair];
          const float x1 = head_vec[pair + half_dim];

          // 2D rotation formula apply karta hai:
          // x0' = x0*cos - x1*sin
          // x1' = x0*sin + x1*cos
          head_vec[pair] = x0 * cos_row[pair] - x1 * sin_row[pair];
          head_vec[pair + half_dim] = x0 * sin_row[pair] + x1 * cos_row[pair];
        }

      } else {

        // NORM format mein adjacent elements pair bante hain.
        // Pair: (2*pair, 2*pair + 1).
        for (int32_t pair = 0; pair < half_dim; ++pair) {

          // Rotation se pehle original adjacent values preserve karta hai.
          const float x0 = head_vec[2 * pair];
          const float x1 = head_vec[2 * pair + 1];

          // Same 2D rotation formula adjacent element pairs par apply hota hai.
          head_vec[2 * pair] = x0 * cos_row[pair] - x1 * sin_row[pair];
          head_vec[2 * pair + 1] = x0 * sin_row[pair] + x1 * cos_row[pair];
        }
      }
    }
  }
}

// Linear projection / matrix multiplication ka scalar implementation.
//
// Mathematical operation:
// Output = Activations * Weights^T
//
// Weights ka layout [out_dim, in_dim] hai.
// Har token ke input vector ko weight matrix ke har output row
// ke saath dot product karke output generate hota hai.
void scalar_linear(float *out, const float *activations,
                   const TensorView &weights, int32_t num_tokens,
                   int32_t out_dim, int32_t in_dim) {

  // Ye backend currently sirf F32 weight tensors support karta hai.
  // Quantized ya F16 weights ke liye separate decoding/kernel implementation required hai.
  if (weights.type != GgmlType::F32) {
    throw std::runtime_error(
        std::string("scalar_f32 backend only supports F32 weights, got ") +
        GgmlTypeName(weights.type));
  }

  // TensorView se underlying F32 weight data ka pointer obtain karta hai.
  const float *w_f32 = weights.f32();

  // Batch mein har token ke activation vector ko independently process karta hai.
  for (int32_t tok = 0; tok < num_tokens; ++tok) {

    // Current token ke input aur output vectors ke starting addresses.
    const float *act_row = activations + static_cast<size_t>(tok) * in_dim;
    float *out_row = out + static_cast<size_t>(tok) * out_dim;

    // Weight matrix ki har row ek output neuron represent karti hai.
    for (int32_t col = 0; col < out_dim; ++col) {

      // Current output neuron ke corresponding weight vector ka address.
      const float *w_row = w_f32 + static_cast<size_t>(col) * in_dim;

      // Input aur weight vector ka dot product accumulate karta hai.
      float acc = 0.0f;
      for (int32_t k = 0; k < in_dim; ++k) {
        acc += act_row[k] * w_row[k];
      }

      // Dot product ka result current output neuron mein store karta hai.
      out_row[col] = acc;
    }
  }
}

// SwiGLU activation ka scalar implementation.
//
// Formula:
// output = SiLU(gate) * up
// SiLU(x) = x / (1 + exp(-x))
//
// Gate branch input ko control karti hai, jabki up branch
// intermediate representation provide karti hai.
// Dono outputs element-wise multiply hote hain.
void scalar_swiglu(float *out, const float *gate, const float *up,
                   int64_t count) {

  // Total count elements par activation aur element-wise multiplication apply karta hai.
  for (int64_t i = 0; i < count; ++i) {
    out[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
  }
}

// Token IDs ko token embedding matrix se corresponding vectors mein map karta hai.
//
// Embedding lookup matrix multiplication nahi hai.
// Har token ID directly embedding table ki corresponding row select karti hai.
void scalar_embed_lookup(float *out, const TensorView &token_embd,
                         const int32_t *tokens, int32_t num_tokens,
                         int32_t hidden_dim) {

  // Current scalar backend mein embedding matrix F32 format mein honi chahiye.
  if (token_embd.type != GgmlType::F32) {
    throw std::runtime_error("scalar_f32 embed_lookup requires F32 token_embd");
  }

  // Embedding matrix ka underlying data pointer obtain karta hai.
  // Layout: [vocab_size, hidden_dim].
  const float *table = token_embd.f32();

  // Batch mein har token ID ka embedding vector retrieve karta hai.
  for (int32_t tok = 0; tok < num_tokens; ++tok) {

    // Current token ki vocabulary ID.
    const int32_t token_id = tokens[tok];

    // Embedding table ki token_id-th row ko output buffer mein copy karta hai.
    // memcpy poore hidden_dim-sized vector ko efficiently copy karta hai.
    std::memcpy(out + static_cast<size_t>(tok) * hidden_dim,
                table + static_cast<size_t>(token_id) * hidden_dim,
                static_cast<size_t>(hidden_dim) * sizeof(float));
  }
}

// Causal Self-Attention ka scalar implementation with Grouped Query Attention (GQA).
//
// Har Query head apne corresponding KV head ke Key aur Value vectors use karta hai.
// Causal constraint ensure karta hai ki token sirf current aur previous positions
// ko attend kar sake, future tokens ko nahi.
//
// Attention formula:
// Scores = (Q * K^T) * scale
// Probabilities = Softmax(Scores)
// Output = Probabilities * V
void scalar_causal_attention(float *out, const float *q, const float *k,
                             const float *v, int32_t num_tokens,
                             int32_t num_q_heads, int32_t num_kv_heads,
                             int32_t head_dim, float scale) {

  // Har KV head ke saath kitne Query heads grouped hain.
  // Example: 16 Query heads / 8 KV heads = 2 Query heads per KV head.
  const int32_t gqa_group = num_q_heads / num_kv_heads;

  // Current Query token ke valid Key positions ke attention scores store karta hai.
  // Maximum required entries = num_tokens.
  std::vector<float> scores(static_cast<size_t>(num_tokens));

  // Har KV head ko independently process karta hai.
  for (int32_t kv_head = 0; kv_head < num_kv_heads; ++kv_head) {

    // Current KV head se associated Query heads process karta hai.
    for (int32_t g = 0; g < gqa_group; ++g) {

      // Current KV head ke corresponding Query head ka index.
      const int32_t q_head = kv_head * gqa_group + g;

      // Har Query token ke liye causal attention calculate karta hai.
      for (int32_t tok = 0; tok < num_tokens; ++tok) {

        // Current token aur Query head ka Query vector access karta hai.
        // Q layout: [num_tokens, num_q_heads, head_dim].
        const float *q_vec =
            q + (static_cast<size_t>(tok) * num_q_heads + q_head) * head_dim;

        // ---------------------------------------------------------
        // Step 1: Attention scores calculate karna.
        // ---------------------------------------------------------

        // Stable softmax calculation ke liye maximum score track karta hai.
        float max_score = -std::numeric_limits<float>::infinity();

        // Causal masking:
        // Current token position tok sirf positions 0 se tok tak attend kar sakta hai.
        // Future positions (tok + 1 onwards) process hi nahi hoti.
        for (int32_t k_pos = 0; k_pos <= tok; ++k_pos) {

          // Current KV head aur Key position ka Key vector access karta hai.
          // K layout: [num_tokens, num_kv_heads, head_dim].
          const float *k_vec =
              k +
              (static_cast<size_t>(k_pos) * num_kv_heads + kv_head) * head_dim;

          // Query aur Key vectors ka dot product calculate karta hai.
          // Ye measure karta hai ki current Query aur Key kitne relevant hain.
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
          }

          // Scaled dot-product attention score.
          // Scaling large dot products ko control karta hai,
          // jisse softmax numerical stability maintain karne mein help milti hai.
          const float score = dot * scale;

          // Raw score ko corresponding Key position par store karta hai.
          scores[static_cast<size_t>(k_pos)] = score;

          // Maximum score update karta hai.
          if (score > max_score) {
            max_score = score;
          }
        }

        // ---------------------------------------------------------
        // Step 2: Softmax apply karna.
        // ---------------------------------------------------------

        // Exponentials ka sum double precision mein accumulate karta hai.
        // Maximum score subtract karna softmax overflow risk reduce karta hai.
        double sum_exp = 0.0;
        for (int32_t k_pos = 0; k_pos <= tok; ++k_pos) {

          // Numerically stable softmax ka numerator:
          // exp(score - max_score).
          const float weight =
              std::exp(scores[static_cast<size_t>(k_pos)] - max_score);

          // Raw score ko exponential weight se replace karta hai.
          scores[static_cast<size_t>(k_pos)] = weight;
          sum_exp += static_cast<double>(weight);
        }

        // Exponential weights ke sum ka reciprocal calculate karta hai.
        const float inv_sum = static_cast<float>(1.0 / sum_exp);

        // Har exponential weight ko normalize karta hai.
        // Iske baad saari attention probabilities ka sum approximately 1 hota hai.
        for (int32_t k_pos = 0; k_pos <= tok; ++k_pos) {
          scores[static_cast<size_t>(k_pos)] *= inv_sum;
        }

        // ---------------------------------------------------------
        // Step 3: Attention probabilities se weighted Value output.
        // ---------------------------------------------------------

        // Current token aur Query head ke output vector ka address.
        // Output layout: [num_tokens, num_q_heads, head_dim].
        float *out_vec =
            out + (static_cast<size_t>(tok) * num_q_heads + q_head) * head_dim;

        // Output vector ko zero initialize karta hai,
        // taaki weighted Value vectors accumulate kiye ja sakein.
        std::memset(out_vec, 0, static_cast<size_t>(head_dim) * sizeof(float));

        // Har valid Key position ke corresponding Value vector ko process karta hai.
        for (int32_t k_pos = 0; k_pos <= tok; ++k_pos) {

          // Current KV head aur Key position ka Value vector access karta hai.
          // V layout: [num_tokens, num_kv_heads, head_dim].
          const float *v_vec =
              v +
              (static_cast<size_t>(k_pos) * num_kv_heads + kv_head) * head_dim;

          // Current Key position ki normalized attention probability.
          const float prob = scores[static_cast<size_t>(k_pos)];

          // Value vector ko attention probability se scale karke output mein add karta hai.
          // Final output valid Value vectors ka weighted sum hota hai.
          for (int32_t d = 0; d < head_dim; ++d) {
            out_vec[d] += prob * v_vec[d];
          }
        }
      }
    }
  }
}

} // namespace

// Scalar CPU backend ke supported operations configure karta hai.
//
// BackendOps ek collection of function pointers hai.
// Model execution ke dauraan inference engine in pointers ke through
// required mathematical operations invoke kar sakta hai.
BackendOps MakeScalarBackend() {
  BackendOps ops;

  // Backend ko identify karne ke liye name.
  // F32 indicates that this implementation uses 32-bit floating-point operations.
  ops.name = "scalar_f32";

  // Individual operations ko unke scalar CPU implementations ke saath register karta hai.
  ops.rmsnorm = scalar_rmsnorm;
  ops.rope = scalar_rope;
  ops.linear = scalar_linear;
  ops.swiglu = scalar_swiglu;
  ops.embed_lookup = scalar_embed_lookup;
  ops.causal_attention = scalar_causal_attention;

  // Configured backend return karta hai.
  return ops;
}

} // namespace cpuinfer