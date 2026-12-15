#pragma once

#include "metal_arena.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "quant_spec.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mi {

class Inkling2Model : public Model {
public:
    /** <= 0 auto-sizes max_seq_len to the machine's GPU working-set RAM (up to model_max_length), with growable KV cache. */
    static constexpr int kDefaultMaxContext = 0;
    Inkling2Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = kDefaultMaxContext,
                  bool exact_nvfp4_act = true, const std::string& mtp_dir = "", int mtp_depth = 3);
    ~Inkling2Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    bool rewind_to(int target_pos) override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return mtp_loaded_; }
    spec::SpecCapabilities spec_capabilities() const override {
        return spec::SpecCapabilities{false, false, mtp_loaded_, false};
    }
    int mtp_depth() const override { return mtp_loaded_ ? mtp_depth_ : 0; }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override;
    bool has_pending_save() const override;
    void wait_pending_save() override;
    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;

private:
    struct LinearWeight {
        QuantSpec qspec = QuantSpec::bf16();
        TensorView w;
        TensorView s;
        TensorView b;
        uint32_t out_dim = 0;
        uint32_t in_dim = 0;

        bool is_aligned16() const noexcept {
            return w.valid() && (w.offset & 15u) == 0u && ((qspec.row_bytes(in_dim) & 15u) == 0u);
        }
        LinearWeight slice_rows(uint32_t row_start, uint32_t num_rows) const;
    };

    enum class ExpertFmt { NVFP4, MXFP8, MLX_AFFINE };

    struct ExpertProj {
        ExpertFmt fmt = ExpertFmt::NVFP4;
        QuantSpec qspec = QuantSpec::q4_g64(); // active when fmt == MLX_AFFINE
        TensorView w;
        TensorView s;
        TensorView b;
        TensorView amax;  // NVFP4 f32 [E] (native amax or oMLX global_scale)
        TensorView denom; // NVFP4 f32 [1] (native denom or shared 2688.0f)

        bool is_aligned16(uint32_t in_dim) const noexcept {
            return w.valid() && (w.offset & 15u) == 0u && ((qspec.row_bytes(in_dim) & 15u) == 0u);
        }
    };

    struct ControllerWeights {
        TensorView down;   // bf16 [64, 4608]
        TensorView forget; // bf16 [2304, 64]
        TensorView gain;   // bf16 [2304, 64]
    };

    struct LayerWeights {
        bool is_sliding = true;
        bool is_boundary = false;
        bool has_controllers = false;

        TensorView attn_query;  // f32 [D] or [3, D] (unset for layer 0)
        TensorView mlp_query;   // f32 [D]

        // Input norms
        TensorView attn_norm;    // sliding only
        TensorView q_input_norm; // global only
        TensorView k_input_norm;
        TensorView v_input_norm;
        TensorView mlp_norm;

        // Attention projections
        LinearWeight wq_du;
        LinearWeight wk_dv;
        LinearWeight wv_dv;
        LinearWeight wr_du;
        LinearWeight sink_proj;
        LinearWeight gate_attn;
        LinearWeight wo_ud;
        bool has_fused_in_proj = false;
        LinearWeight in_proj_all; // sliding oMLX: [q, k, v, r, gate, sink]
        LinearWeight w_rgs;       // sliding oMLX: [r, gate, sink]
        LinearWeight q_proj_all;  // global oMLX:  [q, r, gate, sink]
        LinearWeight k_proj_all;  // global oMLX:  [k, dyn_w_k]
        LinearWeight v_proj_all;  // global oMLX:  [v, dyn_w_v]

        TensorView q_scale;   // bf16 [Hq, D]
        TensorView r_scale;   // bf16 [Hq, d_rel]
        TensorView rel_basis; // bf16 [d_rel, rel_extent]

        // Short convolutions
        TensorView   k_sconv_w;        // static: [1024, 4], dynamic: static_w [4, 1024]
        LinearWeight k_sconv_dyn_proj; // dynamic only: [32, 2304] (BF16 or dynamic quant)
        TensorView   v_sconv_w;
        LinearWeight v_sconv_dyn_proj;
        TensorView   attn_sconv_w;     // [2304, 4]
        TensorView   mlp_sconv_w;      // [2304, 4]

        // MoE router + independent per-projection NVFP4 / MXFP8 / MLX-affine experts
        bool router_w_f32 = false;
        TensorView router_w;    // bf16 or f32 [128, 2304]
        TensorView router_bias; // f32 [128]
        ExpertProj w13;
        ExpertProj w2;

        // Loop controllers (layers core_start..core_end-1)
        ControllerWeights ctrl[4]; // 0=attn(q), 1=k, 2=v, 3=mlp
    };

    struct VisitState {
        bool is_sliding = true;
        int kv_cap = 1184;
        id k_cache = nil;   // half [kv_cap, Hkv, head_dim]
        id v_cache = nil;   // half [kv_cap, Hkv, head_dim]
        id conv_k = nil;    // f32 [3, Hkv*head_dim]
        id conv_v = nil;    // f32 [3, Hkv*head_dim]
        id conv_attn = nil; // f32 [3, D]
        id conv_mlp = nil;  // f32 [3, D]
        // Conv state after each token of a verify chunk, [4, 3, C]. An MTP rollback restores from it without a replay.
        id tape_k = nil;
        id tape_v = nil;
        id tape_attn = nil;
        id tape_mlp = nil;
    };

    struct DraftBlockWeights {
        bool is_sliding = true;
        TensorView dflare_norm;
        TensorView input_layernorm;
        TensorView post_attn_layernorm;
        TensorView q_proj, k_proj, v_proj, o_proj;
        TensorView k_proj_ctx, v_proj_ctx;
        TensorView q_norm, k_norm, k_norm_ctx;
        TensorView gate_proj, up_proj, down_proj;
    };

    struct DraftBlockState {
        bool is_sliding = true;
        int kv_cap = 1024;
        id k_cache = nil; // half [kv_cap, Hkv, head_dim]
        id v_cache = nil; // half [kv_cap, Hkv, head_dim]
    };

    MetalContext& ctx_;
    SafetensorsStore store_;
    SafetensorsStore mtp_store_;
    ModelInfo info_;

    // Hyperparameters
    int hidden_size_ = 2304;
    int num_layers_ = 24;
    int core_start_ = 6;
    int core_end_ = 18;
    int num_passes_ = 3;
    int gate_rank_ = 64;
    int vocab_size_ = 201024;
    int unpadded_vocab_size_ = 200058;
    int num_heads_ = 24;
    int num_kv_heads_ = 8;
    int head_dim_ = 128;
    int d_rel_ = 16;
    int rel_extent_ = 1024;
    int sliding_window_ = 1024;
    int attn_res_block_ = 6;
    int num_experts_ = 128;
    int top_k_ = 8;
    int moe_inter_ = 1152;
    float route_scale_ = 8.0f;
    float gate_softcap_ = 4.0f;
    float up_softcap_ = 25.0f;
    float logit_softcap_ = 30.0f;
    float qk_clip_ = 22.627416997969522f;
    float rel_clip_ = 8.0f;
    float log_alpha_ = 0.1f;
    float log_floor_ = 8192.0f;
    float rms_eps_ = 1e-6f;
    int max_seq_len_ = 8192;
    int model_max_length_ = 1048576;
    int full_kv_cap_ = 0;
    int chunk_size_ = 128;
    int pos_ = 0;
    bool exact_nvfp4_act_ = true;

    std::vector<int> visit_order_;
    LinearWeight embed_;
    TensorView embed_norm_;
    TensorView final_norm_;
    TensorView output_query_;
    LinearWeight unembed_;
    std::vector<id> msg_queries_buf_; // one shared f32[4, D] buffer per core layer (12), assembled at load time
    std::vector<LayerWeights> layers_;
    std::vector<VisitState> visit_states_;

    // Scratch buffers
    id buf_token_ids_ = nil;     // shared int[chunk_size]
    id buf_x_ = nil;             // private f32[chunk_size, D]
    id buf_entry_x_ = nil;       // private f32[chunk_size, D]
    id buf_closed_ = nil;        // private f32[6, chunk_size, D]
    id buf_entry_closed_ = nil;  // private f32[4, chunk_size, D]
    id buf_msg_bank_ = nil;      // private f32[4, chunk_size, D]
    id buf_msg_out_ = nil;       // private f32[4, chunk_size, D]
    id buf_read_out_ = nil;      // private f32[3, chunk_size, D]
    id buf_q_in_ = nil;          // private f32[chunk_size, D]
    id buf_k_in_ = nil;          // private f32[chunk_size, D]
    id buf_v_in_ = nil;          // private f32[chunk_size, D]
    id buf_q_lin_ = nil;         // private f32[chunk_size, Hq*head_dim]
    id buf_k_lin_ = nil;         // private f32[chunk_size, Hkv*head_dim]
    id buf_v_lin_ = nil;         // private f32[chunk_size, Hkv*head_dim]
    id buf_k_conv_ = nil;        // private f32[chunk_size, Hkv*head_dim]
    id buf_v_conv_ = nil;        // private f32[chunk_size, Hkv*head_dim]
    id buf_dyn_w_k_ = nil;       // private f32[chunk_size, Hkv*4]
    id buf_dyn_w_v_ = nil;       // private f32[chunk_size, Hkv*4]
    id buf_router_logits_ = nil; // private f32[chunk_size, 128]
    id buf_r_lin_ = nil;         // private f32[chunk_size, Hq*d_rel]
    id buf_sink_ = nil;          // private f32[chunk_size, Hq]
    id buf_gate_ = nil;          // private f32[chunk_size, Hq*head_dim]
    id buf_q_ready_ = nil;       // private f32[chunk_size, Hq*head_dim]
    id buf_r_ready_ = nil;       // private f32[chunk_size, Hq*d_rel]
    id buf_profiles_ = nil;      // private f32[chunk_size, Hq*rel_extent]
    id buf_attn_out_ = nil;      // private f32[chunk_size, Hq*head_dim]
    id buf_attn_part_o_ = nil;   // private f32[16, Hq, 32, head_dim] for Split-K attention
    id buf_attn_part_lse_ = nil; // private f32[16, Hq, 32] for Split-K attention
    id buf_in_proj_tmp_ = nil;   // private f32[...] for M=1 fused attention in_proj
    id buf_ctrl_cat_ = nil;      // private f32[max(chunk_size, 24), 2*D] for fast loop controllers
    id buf_ctrl_state_ = nil;    // private f32[max(chunk_size, 24), gate_rank]
    id buf_proj_out_ = nil;      // private f32[chunk_size, D]
    id buf_residual_ = nil;      // private f32[chunk_size, D]
    id buf_ffn_in_ = nil;        // private f32[chunk_size, D]
    id buf_ffn_f16_ = nil;       // private half[chunk_size, D] for FP16-X MoE prefill
    id buf_ffn_q_ = nil;         // private f32[chunk_size, D]
    id buf_ffn_outer_ = nil;     // private f32[chunk_size]
    id buf_top_idx_ = nil;       // private uint32[chunk_size, 8]
    id buf_top_w_ = nil;         // private f32[chunk_size, 8]
    id buf_moe_mid_ = nil;       // private f32[chunk_size, 8, moe_inter]
    id buf_moe_mid_q_ = nil;     // private f32[chunk_size, 8, moe_inter]
    id buf_moe_mid_outer_ = nil; // private f32[chunk_size, 8]
    id buf_moe_out_ = nil;       // private f32[chunk_size, D]
    id buf_moe_exp_cnt_ = nil;   // private uint32[128]
    id buf_moe_exp_off_ = nil;   // private uint32[128]
    id buf_moe_sorted_ = nil;    // private uint32[chunk_size * 8]
    id buf_moe_items_ = nil;     // private uint4[max_items] worklist for MoE prefill
    id buf_moe_n_items_ = nil;   // private uint32[1]
    id buf_moe_slot_out_ = nil;  // private f32[chunk_size * 8, D]
    id buf_logits_ = nil;        // shared f32[vocab_size]
    id buf_argmax_parts_ = nil;  // private ArgmaxOut[4 * 1024]
    id buf_argmax_out_ = nil;    // shared uint32[4]
    id buf_m4_q_f16_ = nil;      // private half[chunk_size, max(D, Hq*head_dim)] for Metal 4 NAX dense prefill
    id buf_m4_k_f16_ = nil;      // private half[chunk_size, D]
    id buf_m4_v_f16_ = nil;      // private half[chunk_size, D]
    id buf_nvfp4_denom_2688_ = nil; // shared f32[1] = {2688.0f} for oMLX NVFP4 experts
    bool metal4_nax_active_ = false;

    // MTP drafter state
    bool mtp_loaded_ = false;
    int mtp_depth_ = 3;          // 1..3 draft tokens (verify M = depth + 1 <= 4)
    int max_spec_tokens_ = 0;    // <= 0 means unlimited
    int mtp_num_layers_ = 3;
    int mtp_inter_ = 9216;
    int mtp_block_size_ = 8;
    int mtp_markov_rank_ = 256;
    float mtp_rope_theta_ = 1000000.0f;
    int mtp_pos_ = 0;            // committed tokens observed by the drafter
    int target_capture_ids_[4] = {5, 23, 41, 48};
    float mtp_blend_[4][4] = {}; // softmax(fuse_weight, axis=-1)
    TensorView mtp_mask_embed_;
    TensorView mtp_output_norm_;
    TensorView mtp_markov_dflare_norm_;
    TensorView mtp_markov_w1_;
    TensorView mtp_markov_rnn_w_;
    TensorView mtp_markov_rnn_b_;
    TensorView mtp_markov_hid_w_;
    TensorView mtp_markov_hid_b_;
    std::vector<DraftBlockWeights> mtp_blocks_;
    std::vector<DraftBlockState> mtp_states_;

    id buf_mtp_cap_[4] = {nil, nil, nil, nil}; // private f32[chunk_size, D]
    id buf_mtp_mix_ = nil;       // private f32[chunk_size, D]
    id buf_mtp_markov_ctx_ = nil;// private f32[D]
    id buf_mtp_h_ = nil;         // private f32[8, D]
    id buf_mtp_res_ = nil;       // private f32[8, D]
    id buf_mtp_normed_ = nil;    // private f32[8, D]
    id buf_mtp_k_self_ = nil;    // private half[8, Hkv, head_dim]
    id buf_mtp_v_self_ = nil;    // private half[8, Hkv, head_dim]
    id buf_mtp_mlp_g_ = nil;     // private f32[8, 9216]
    id buf_mtp_mlp_u_ = nil;     // private f32[8, 9216]
    id buf_mtp_rnn_in_ = nil;    // private f32[5120]
    id buf_mtp_rnn_out_ = nil;   // private f32[768]
    id buf_mtp_rnn_state_ = nil; // private f32[256]
    id buf_mtp_signal_ = nil;    // private f32[256]
    id buf_mtp_eff_h_ = nil;     // private f32[D]
    id buf_mtp_tok_ring_ = nil;  // shared uint32[8] ([anchor, draft0, draft1, ...])
    id buf_mtp_verify_logits_ = nil; // private f32[4, unpadded_vocab_size]

    PlacementArena scratch_arena_;

    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    struct RamSnapshot {
        std::vector<int> tokens;
        int position = 0;
        int mtp_pos = 0;
        id state_buf = nil;
        size_t state_bytes = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool valid = false;
    };
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0;
    uint64_t mem_shedder_id_ = 0;
    std::atomic<uint8_t> pending_pressure_shed_{0};
    std::vector<int> token_history_;
    std::thread save_thread_;
    std::atomic<bool> save_in_flight_{false};
    std::atomic<uint64_t> save_tmp_seq_{0};

    void ensure_kv_capacity(int needed_tokens);
    size_t ram_snapshot_budget_bytes() const noexcept;
    void service_snapshot_pressure_and_volatility();
    size_t compute_state_bytes(int pos, int mtp_pos) const;
    void encode_state_copy_out(id blit, id dst_buf, int pos, int mtp_pos) const;
    void encode_state_copy_in(id blit, id src_buf, size_t base_off, int pos, int mtp_pos) const;

    // Cached pipelines
    id pso_qmm_bf16_ = nil;
    id pso_qmm_bf16_b4_ = nil;
    id pso_qmm_bf16_tiled_ = nil;
    id pso_qmm_f32w_ = nil;
    id pso_qmm_f32w_b4_ = nil;
    id pso_qmm_f32w_tiled_ = nil;
    id pso_f32_to_f16_ = nil;
    id pso_rmsnorm_ = nil;
    id pso_swiglu_ = nil;
    id pso_copy_ = nil;
    id pso_argmax1_ = nil;
    id pso_argmax2_ = nil;

    // Lazy caches for dynamic-quant specialized PSOs keyed by (qscheme << 1) | aligned16
    std::unordered_map<uint64_t, id> pso_dyn_embed_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_f32_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_mr4_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_m8_fast_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_argmax_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_m8_argmax_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_tiled64_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_lin_tiled64_f16x_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w13_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w2_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w2_slot_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w13_grp_gemv_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w2_grp_gemv_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w13_grp32_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w2_grp32_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w13_grp128_cache_;
    std::unordered_map<uint64_t, id> pso_dyn_moe_w2_grp128_cache_;
    std::unordered_map<uint64_t, id> pso_m4_lin_dyn_cache_;
    std::unordered_map<uint64_t, id> pso_m4_moe_w13_wl_cache_;
    std::unordered_map<uint64_t, id> pso_m4_moe_w2_wl_cache_;

    id pso_ink_embed_ = nil;
    id pso_ink_attn_res_ = nil;
    id pso_ink_attn_res_norm1_ = nil;
    id pso_ink_ctrl_fused_ = nil;
    id pso_ink_ctrl_prep_ = nil;
    id pso_ink_ctrl_down_small_ = nil;
    id pso_ink_ctrl_up_small_ = nil;
    id pso_ink_ctrl_up_tiled_ = nil;
    id pso_ink_sconv_st_ = nil;
    id pso_ink_sconv_dy_ = nil;
    id pso_ink_sconv_st_pf_ = nil;
    id pso_ink_sconv_dy_pf_ = nil;
    id pso_ink_q_rel_prep_ = nil;
    id pso_ink_kv_prep_ = nil;
    id pso_ink_rel_prof_ = nil;
    id pso_ink_rel_prof_m1_ = nil;
    id pso_ink_rel_prof_tiled_ = nil;
    id pso_ink_attn_ = nil;
    id pso_ink_attn_splitk_ = nil;
    id pso_ink_attn_combine_ = nil;
    id pso_ink_flash_attn_ = nil;
    id pso_ink_router_gemv_bf16_ = nil;
    id pso_ink_router_gemv_f32_ = nil;
    id pso_ink_router_sel_ = nil;
    id pso_ink_act_q_ = nil;
    id pso_ink_mxfp8_act_q_ = nil;
    id pso_ink_moe_w13_ = nil;
    id pso_ink_moe_w2_ = nil;
    id pso_ink_moe_mxfp8_w13_ = nil;
    id pso_ink_moe_mxfp8_w2_ = nil;
    id pso_ink_moe_sort_ = nil;
    id pso_ink_moe_sort_items_ = nil;
    id pso_ink_moe_w13_grp_ = nil;
    id pso_ink_moe_w2_grp_ = nil;
    id pso_ink_moe_mxfp8_w13_grp_ = nil;
    id pso_ink_moe_mxfp8_w2_grp_ = nil;
    id pso_ink_moe_reduce_ = nil;
    id pso_ink_moe_reduce_v4_ = nil;
    id pso_ink_moe_reduce_f16_ = nil;
    id pso_ink_softcap_ = nil;

    id pso_mtp_mix_norm_ = nil;
    id pso_mtp_k_rope_ = nil;
    id pso_mtp_qkv_prep_ = nil;
    id pso_mtp_attn_ = nil;
    id pso_mtp_attn_splitk_ = nil;
    id pso_mtp_attn_combine_ = nil;
    id pso_mtp_add_norm_ = nil;
    id pso_mtp_fill_masks_ = nil;
    id pso_mtp_markov_prep_ = nil;
    id pso_mtp_markov_gate_ = nil;
    id pso_mtp_add_h_bias_ = nil;

    LinearWeight load_linear_native(const std::string& full_key, const std::unordered_map<std::string, int>& quant_bits,
                                    uint32_t expected_out = 0, uint32_t expected_in = 0, bool min_out_only = false);
    LinearWeight load_linear_omlx(const std::string& prefix, const QuantConfigMap& qcfg,
                                  uint32_t expected_out = 0, uint32_t expected_in = 0, bool min_out_only = false);
    ExpertProj load_expert_omlx(const std::string& prefix, const QuantConfigMap& qcfg,
                                uint32_t out_dim, uint32_t in_dim, const TensorView& denom_2688);

    id get_dyn_pso(std::unordered_map<uint64_t, id>& cache, const char* fn, uint32_t qscheme, bool a16);
    id get_m4_lin_pso(uint32_t qscheme, bool a16);
    id get_m4_moe_pso(std::unordered_map<uint64_t, id>& cache, const char* fn, uint32_t qscheme, bool a16);

    void encode_f32_to_f16(id enc, id src_buf, size_t src_off, id dst_buf, size_t dst_off, uint32_t count);
    void encode_embed_norm(id enc, id ids_buf, id out_buf, uint32_t M);
    void encode_linear(id enc, const LinearWeight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
                       uint32_t M, bool add_res = false, id x_f16_buf = nil);
    void encode_dense_mat(id enc, const TensorView& w, bool is_f32, uint32_t out_dim, uint32_t in_dim,
                          id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res = false);
    void encode_bf16_mat(id enc, const TensorView& w, uint32_t out_dim, uint32_t in_dim,
                         id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res = false);
    void encode_copy(id enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t count);
    void encode_rmsnorm(id enc, id x_buf, size_t x_off, const TensorView& w, id y_buf, size_t y_off, uint32_t M);
    void encode_dyn_lmhead_argmax(id enc, const LinearWeight& w, id x_buf, size_t x_off,
                                  uint32_t M, id out_tok_buf, size_t out_tok_off);
    void encode_ctrl_norm_group(id enc, const LayerWeights& lw, int count,
                                id const x_bufs[3], const size_t x_offs[3], const size_t msg_offs[3],
                                const TensorView* const norms[3], id const dst_bufs[3],
                                const int ctrl_indices[3], uint32_t M);
    struct ProfCtx;
    const float* forward_impl(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats, bool skip_logits);
    void encode_chunk(id enc, int M, int start_pos, bool compute_logits, bool compute_argmax,
                      bool verify_all_logits = false, bool save_conv_tape = false, bool capture_mtp = false,
                      ProfCtx* prof = nullptr, bool skip_logits = false);
    void encode_mtp_observe(id enc, int M, int start_pos);
    void encode_mtp_propose(id enc, int anchor_token, int count);
    void encode_rollback_conv_tapes(id blit, int kept_minus_one);
    void rollback_conv_tapes(int kept_minus_one);
};

} // namespace mi
