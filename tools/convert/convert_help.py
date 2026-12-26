"""Command-line help for tools/convert/convert.py."""

HELP = """Build the single .basalt model file from the source GGUF shards.

    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \\
        [--mtp-source DIR] [--mtp-dense FILE] [--draft-vocab FILE] [--name NAME] [--compat-bf16] [--no-vision] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --sections-from BASE.basalt --out MODEL.basalt [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --hf-dir HF_DIR --out MODEL.basalt [--name NAME] [--force]
    python3 tools/convert/convert.py --gguf Hy4-flash-BF16.gguf --nvfp4 --hf-dir HF_DIR --mmproj MMPROJ.gguf [--dfly FILE] --out MODEL.basalt \\
        [--dense-q6k] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --verify PACK.basalt --gguf MODEL-00001-of-0000N.gguf
    python3 tools/convert/convert.py --dspark FILE --into PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --drafter DFLASH2_DIR --into QWEN4EXP_PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --dmtp DMTP_DIR --into QWEN4EXP_PACK.basalt --undo-dir DIR
    python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint DIR --out MODEL.basalt [--dense-q8-0] [--mtp-dense FILE] \\
        [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint DEEPSEEK_V41_DIR --out MODEL.basalt [--stream-shards] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN35_DIR --out MODEL.basalt [--drafter DFLASH2_DIR] [--head nvfp4] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint INKLING2_DIR --out MODEL.basalt [--dflash2 DFLASH2_DIR] [--trunk bf16] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint ERNIE55_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint MISTRAL5_DIR --out MODEL.basalt [--no-vision] [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --sections-from BASE.basalt --exl3 DIR --out MODEL.basalt [--dense-q8-0] [--ngram-from-base] \\
        [--name NAME] [--workers N] [--force]

Inputs
  --gguf FILE        the model's GGUF: shard 1 of a split model (the others are found beside it) or --gguf per shard
  --sections-from BASE.basalt  with --gguf: the drafter, DSpark and vision sections are copied from BASE byte for byte
                     (BASE's vocabulary must be the GGUF's; an unused id may be [PADn] in one and <|reserved_token_n|> in
                     the other); replaces --mmproj, --mtp-*, --draft-vocab and --dspark. A tensor with a section of its own
                     (the Engram table) whose shard stops after its header is copied from BASE's section of the same
                     tensor. An MTP layer whose hyper-connection matrices only BASE's hc_fp8 holds is left out
  --mmproj FILE      the vision projector GGUF (required unless --no-vision)
  --hf-dir DIR       hy_v4_flash only: the tencent/Hy4-flash directory (LICENSE and config.json are embedded, the
                     weights are not read); the pack is the GGUF's tensors as they are, with the next-n block as mtp/*
  --nvfp4            hy4flash: the release pack from the BF16 GGUF (tools/convert/hy4flash_bf16.py): routed experts rounded
                     to NVFP4, projections to Q8_0 (--dense-q6k: Q6_K where rows are whole blocks), the Engram table to
                     E4M3; needs --hf-dir (its tokenizer files must equal the GGUF's); --dfly FILE adds the drafter
  --verify PACK      read PACK back against its source --gguf (a mistral5 or museglimmer pack: its release, --checkpoint DIR): every section's SHA-256, and every source tensor's
                     bytes (type, shape and SHA-256) at the place the pack's index and layout name; writes nothing.
                     A pack made with --nvfp4 is checked by repeating its roundings
  --dspark FILE|DIR  deepseek41 only: the drafter GGUF or the matching release directory with its mtp.* shards
  --mtp-source DIR   the draft layer's BF16 tensors from `mtp_fetch.py fetch --out DIR`; without it there is no drafter
  --mtp-dense FILE   a tuned `mtp/dense` section (raw bytes, same layout as the source; needs --mtp-source); the packs
                     with a self-distilled MTP layer carry one. Its size is checked and its SHA-256 goes to meta.mtp.
                     With --sections-from and --checkpoint it replaces the mtp/dense copied from BASE (same size required)
  --draft-vocab FILE the token subset the draft head may propose (int32 ids; needs --mtp-source)

From an NVFP4 checkpoint (--sections-from with --checkpoint)
  --checkpoint DIR   NVIDIA Model Optimizer's NVFP4 safetensors (config.json, the model-NNNNN-of-NNNNN shards, the FP8
                     n-gram table shards, tokenizer files, generation_config.json, README.md). The routed experts keep
                     their E2M1 codes and UE4M3 scales, moved into Basalt's blocks with the FP32 tail {s_gate, s_up,
                     s_down, 0} from weight_scale_2. A dense projection the checkpoint stores in a quantized form is
                     decoded to its values and quantized once: MXFP8 (E4M3 codes, one E8M0 scale per 32) and FP8 (one
                     FP32 scale) to Q6_K, NVFP4 (as NVIDIA's quantization-aware distillation exports its shared
                     experts) likewise to Q6_K or Q8_0, and BF16 where the checkpoint has BF16. Each form goes to Q6_K
                     where rows are whole 256-value blocks, Q8_0 elsewhere and for the output head and token embedding;
                     the other tensors keep BF16 or become F32/F16 as the engine reads them; the n-gram table (FP8
                     code x scale, or BF16) as Q8_0, or as IQ4_NL with --ple-q. The GGUF metadata and the tokenizer come from the
                     checkpoint's files.
                     Model Optimizer's FP4-Local layout is read too: the shards in tensors/, expert scales as CSF stream
                     pairs (decoded bit for bit), MXFP8 projections, F32 norm weights, and an NVFP4 n-gram table (E2M1
                     code x UE4M3 block scale x weight_scale_2 as Q8_0)
  --dense-q8-0       Q8_0 projections instead of Q6_K (the 8-bit dense variant)
  The drafter and vision sections come from BASE byte for byte; BASE's vocabulary must be the checkpoint's.

From DeepSeek's DeepSeek-V4.1 release (tools/convert/checkpoint_deepseek41.py)
  --checkpoint DIR   config.json, model.safetensors.index.json, the shards, tokenizer.json, tokenizer_config.json and
                     chat_template.jinja. The whole pack comes from DIR and holds the released values exactly: the
                     routed experts' MXFP4 bit for bit, the FP8 projections as MXFP8 (their codes, each 32 x 32 block's
                     scale on its rows), the Engram tables as MXFP8 rows, BF16 and F32 tensors as stored or widened to
                     F32; the DSpark drafter (mtp.*) as dspark/gguf, the vision tower as vision/mmproj; the metadata,
                     tokenizer and Engram hash constants from the config and tokenizer files
  --stream-shards    the shards may arrive while the conversion runs, in file order (another process downloads them), and
                     each is deleted once its tensors are written: the disk holds the pack and a shard or two

From a Qwen4-MoE checkpoint (no --sections-from; the Qwen4-Exp architecture at the widths of its config.json)
  --checkpoint DIR   the same NVFP4 safetensors layout as above (transformers' tensor names, per-expert NVFP4 matrices, BF16
                     dense tensors, the n-gram table as NVFP4, FP8, BF16 or F32 shards). The pack has no drafter or vision
                     sections; the architecture is qwen4exp, its widths come from the metadata.

From a dense qwen35 NVFP4 checkpoint (no --sections-from; tools/convert/checkpoint_qwen35.py)
  --checkpoint DIR   an NVFP4 checkpoint of a Qwen3.5-family dense model, NVIDIA Model Optimizer's
                     (nvidia/Qwen3.8-27B-NVFP4) or compressed-tensors' (QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4): NVFP4
                     projections keep their codes and scales, FP8 ones their E4M3 codes, NVFP4 GDN a / b become BF16 of
                     their values, a BF16 head becomes FP8 E4M3 rows, the drafter's BF16 projections Q8_0, the vision
                     tower an mmproj GGUF; tokenizer and metadata from the checkpoint's files. Everything comes from DIR.
  --drafter DIR      z-lab's DFlash 2 block drafter for the model (z-lab/Qwen3.8-27B-DFlash2), added as dflash.* tensors;
                     with a gemma4 checkpoint, Google's assistant drafter (google/gemma-4-*-it-assistant) as assistant.*
  --head fp8|nvfp4   a BF16 head as FP8 E4M3 rows with an FP32 scale per row (amax / 448, the default) or rounded once
                     to NVFP4 (UE4M3 scale of least squared error per 16 values); a head already NVFP4 is kept
  --mlp-nvfp4        with a gemma4 checkpoint (tools/convert/checkpoint_gemma4.py): the MLP's projections rounded once to
                     NVFP4 planes, the attention's FP8 (a dense model too large for its card in FP8)

From an Inkling 2 checkpoint (no --sections-from; tools/convert/checkpoint_inkling2.py)
  --checkpoint DIR   Thinking Machines' Inkling 2 checkpoint (NVFP4 / MXFP8 experts, BF16 dense projections and vision
                     tower, mtp.safetensors beside the shards)
  --dflash2 DIR      a DFlash 2 block drafter for Inkling 2 (incoai/Inkling-2-Mini-DFlash2), embedded as dflash2.*
                     tensors in place of dspark.*
  --trunk bf16       store the fused attention projections (q, k, v, output, gate, rel, sink) BF16 instead of Q8_0:
                     the trunk is then lossless in the pack (decode reads twice the trunk bytes)

From an ERNIE-5.5-Flash checkpoint (no --sections-from; tools/convert/checkpoint_ernie55.py)
  --checkpoint DIR   Baidu's ERNIE-5.5-Flash-Preview checkpoint (baidu/ERNIE-5.5-Flash-Preview): MXFP4 routed experts
                     kept bit for bit, 128x128 FP8 dense projections rounded once to Q8_0, embeddings and head BF16,
                     norms / mHC / sinks / routers F32. Attach the bundled DSpark drafter (`model.mtp.*`) afterwards
                     with tools/convert/dspark_ernie55_attach.py --checkpoint DIR --into MODEL.basalt.

From Meta's Muse Glimmer 1.5 NVFP4 release (no --sections-from; tools/convert/checkpoint_museglimmer.py)
  --checkpoint DIR   meta-models/Muse-Glimmer-1.5-30B-NVFP4: every NVFP4 matrix (projections, embedding, head) keeps its
                     codes and scales as NVFP4_PLANES, an attention layer's q, gate, k and v as one matrix; norms F32;
                     tokenizer and metadata from the release's files. The text model only (no vision)
  --drafter DIR      Meta's DFlash 2 drafter for it (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) as dflash.*
                     tensors: its NVFP4 projections as NVFP4_PLANES, the rest BF16, every byte as released. --verify
                     takes the same --drafter DIR and compares every drafter tensor byte for byte
  A BF16 checkpoint of the model (meta-models/Muse-Glimmer-1.5-30B or a tune of it; config.json names no quantization)
  becomes an 8-bit pack: every text matrix rounded to MXFP8 (type 46, scales computed as for Mistral 5), norms BF16.
  --vision-from DIR  with a BF16 checkpoint: the vision tower taken from the NVFP4 release in DIR, every byte as
                     released (a BF16 tower is not rounded); without it the pack has no tower. --verify takes the same
                     --vision-from DIR

From an EXL3 checkpoint (--sections-from with --exl3)
  --exl3 DIR         an ExLlamaV3 EXL3 checkpoint of the model (config.json and the model-NNNNN-of-NNNNN shards). The
                     routed experts keep their trellis words and fp16 scale vectors (tools/convert/exl3_checkpoint.py).
  --chat-template FILE  with --exl3: FILE becomes the pack's chat template (tokenizer/chat_template.jinja and the
                     tokenizer.chat_template metadata), instead of the one --sections-from carries. For a tuned template
                     of the same model; its tokenizer and vocabulary are unchanged.
                     Every other language-model tensor is computed from its EXL3 form in double and stored once in
                     the form the engine reads: projections and shared experts as Q6_K where the source matrix has at most
                     6 bits per weight and its rows are whole 256-value blocks, else Q8_0; output head and token
                     embedding as Q8_0, the rest BF16, F32 or F16 as in the NVFP4 conversion. The n-gram table is the
                     checkpoint's ngram_embedding.safetensors when DIR holds it (its rows byte for byte, with its head
                     biases), BASE's otherwise or with --ngram-from-base; the conversion prints which. The GGUF metadata, tokenizer, drafter and vision sections
                     are BASE's, so BASE must be a pack of the same model (its vocabulary must be DIR's tokenizer's,
                     its merges those of merges.txt or, with tiktoken.model in DIR, the ones a pack built from it has).
                     BASE's other forms of its own projections, head and hyper-connection matrices (dense_i8, head_i8,
                     hc_fp8) are left out; so is an MTP layer whose matrices only hc_fp8 held (a --one-copy BASE), as
                     with --sections-from.
  --dense-q8-0       Q8_0 projections and shared experts whatever the source bitrate
  --ngram-from-base  BASE's n-gram table even when DIR holds ngram_embedding.safetensors

Qwen4 routed experts as MXFP8 (a qwen4exp pack spliced)
    python3 tools/convert/convert.py --splice BASE.basalt --experts-mxfp8 LAYERS --checkpoint DIR --out MODEL.basalt [--workers N] [--force]
  BASE is a qwen4exp pack built from DIR, a BF16 checkpoint. The routed experts of LAYERS (0-39 for every layer of
  Qwen4-35B-A3B) are rounded once from DIR's BF16 weights to MXFP8 (type 46: per 32 values the UE8M0 scale that brings
  the largest magnitude within 448, E4M3 codes to nearest), gate, up and down alike; the other layers keep BASE's
  experts and every other section is copied byte for byte. A Q8_0 n-gram table is a separate --splice --ple-q q8_0 pass.

The 8-bit Qwen4 pack (MXFP8 experts, Q8_0 projections), straight from the BF16 checkpoint
    python3 tools/convert/convert.py --checkpoint DIR --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 --drafter DFLASH2_DIR --out MODEL.basalt [--workers N] [--force]
  DIR is the BF16 checkpoint (its mtp.* tensors become the draft layer; its vision tower the vision sections). Every
  layer's routed experts are rounded once to MXFP8 (as in the splice above, with no NVFP4 pack to start from), the
  projections and shared experts stay Q8_0 blocks, the n-gram table is Q8_0, the output head also gets the head_i8
  section (int8 rows, rounded once from the BF16 lm_head), and DFLASH2_DIR (model.safetensors and config.json of a
  DFlash 2 block drafter) becomes the dflash2 section. The hc8 section is written as for every pack. --head-i8,
  --drafter, --dense-q8-0 and --ple-q also work without --experts-mxfp8 (NVFP4 experts).

Dense requantization
    python3 tools/convert/convert.py --requant-dense-q6k PACK.basalt [--checkpoint DIR] --out MODEL.basalt [--workers N] [--force]
  Every Q8_0 dense projection whose rows are whole 256-value blocks (GDN qkv/z/out, attention q/k/v/o, the shared
  experts' gate and up) is written as Q6_K; everything else is copied byte for byte. --checkpoint DIR quantizes from the
  BF16 shards (each tensor is checked against the Q8_0 copy in PACK); without it the Q8_0 values are requantized.

Adding the drafter to a deepseek41 pack that exists
  --dspark FILE --into PACK.basalt --undo-dir DIR
                     writes dspark/gguf and a new meta past the file's end and replaces the header in one write: no other
                     section moves or changes. DIR (new) keeps the old header and meta;
  --roll-back --into PACK.basalt --undo-dir DIR
                     puts them back and cuts the file to its old size.

Options
  --name NAME        the model's name, reported by the server
  --compat-bf16      convert small projections stored in another form to BF16 (round-to-nearest-even, recorded in
                     meta.conversions)
  --no-vision        leave out the vision projector
  --force            overwrite --out

Every mode writes a version 2 file; its `hc8` section is computed from the file's own hyper-connection matrices
(tools/convert/hc8.py). Sections are listed in include/basalt/core/model_format.hpp. Everything is streamed.
"""
